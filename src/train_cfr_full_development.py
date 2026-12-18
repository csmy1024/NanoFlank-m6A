"""Full-development refit with frozen fold decisions. No evaluation is run."""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cfr_model import upstream as u, CFRSequenceSignalModel, UPSTREAM_SHA256

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def prepare(cli):
    with (ROOT / "results/cross_validation.tsv").open(encoding="utf-8-sig") as f:
        rows = sorted((int(r["fold"]), int(r["best_epoch"])) for r in
                      csv.DictReader(f, delimiter="\t") if r["model"] == "NanoFlank-m6A")
    check(rows == list(enumerate([4, 5, 3, 4, 6])), "Unexpected selection history")
    epochs = math.floor(sum(v for _, v in rows) / len(rows) + 0.5)
    args = u.parse_args([
        "--seq_encoder", "birna", "--model_dir", str(cli.birna_dir),
        "--code_parent", str(cli.birna_dir.parent), "--data_dir", str(cli.data_dir),
        "--out_dir", str(cli.out_dir), "--split_npz", str(cli.split_npz),
        "--mix_last_n", "1", "--unfreeze_last_n", "0", "--birna_train_mode", "eval",
        "--epochs", str(epochs), "--device", "cuda", "--skip_independent_test", "1"])
    args.cfr = 1
    args.patience = None
    check(epochs == 4, "Wrong refit length")
    n,snapshot=u.validate_inputs(args)
    split=Path(args.split_npz)
    check(u.sha256_file(split)==u.DEFAULT_SPLIT_SHA256, 'Fixed split SHA256 mismatch')
    with np.load(split,allow_pickle=False) as z:
        def idx(key):
            x=z[key]
            check(x.ndim==1 and x.dtype==np.int64 and len(x)>0 and x.min()>=0 and x.max()<n and len(np.unique(x))==len(x), f'Invalid indices: {key}')
            return x
        test=idx('independent_test_idx')  # indices only, no test features/labels accessed
        vals=[idx(f'fold{i}_val_idx') for i in range(5)]
        joined=np.concatenate(vals); dev=np.sort(joined)
        check(len(dev)==260919 and len(np.unique(dev))==len(dev) and len(test)==47694, 'Wrong development/test counts')
        check(np.array_equal(dev,np.setdiff1d(np.arange(n,dtype=np.int64),test)), 'Development != complement of independent test')
        for i,v in enumerate(vals):
            t=idx(f'fold{i}_train_idx')
            check(np.array_equal(np.sort(t),np.setdiff1d(dev,v)), f'Fold{i} train/val mismatch')
    return args, dev


def train(args, train_idx, out, device, stat_mean, stat_std, _test_backbone=None):
    u.seed_everything(args.seed)
    amp_dtype=torch.bfloat16
    # Match upstream loader RNG and settings; retain the final short batch so every row is used.
    dataset=u.OnlineBiRNADataset(Path(args.data_dir),train_idx,stat_mean,stat_std)
    train_loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,
        pin_memory=device.type=='cuda',persistent_workers=args.num_workers>0,drop_last=False,
        generator=torch.Generator().manual_seed(args.seed+5000))
    model=CFRSequenceSignalModel(seq_encoder=args.seq_encoder,model_dir=args.model_dir,
        code_parent=args.code_parent,fusion_dim=args.fusion_dim,hidden=args.hidden,dropout=args.dropout,
        max_len=args.max_len,mix_last_n=args.mix_last_n,unfreeze_last_n=args.unfreeze_last_n,
        token_ids=(args.cls_id,args.sep_id,args.a_id,args.c_id,args.g_id,args.t_id),
        birna_train_mode=args.birna_train_mode,init_seed=args.seed,_test_backbone=_test_backbone).to(device)
    counts=model.parameter_counts(); check(counts['backbone_trainable']==0, 'BiRNA not frozen')
    u.json_write(out/'parameter_counts.json',counts)
    print('[PARAMETERS]',counts,flush=True)
    guard_count=0
    def frozen_guard(module, inputs):
        nonlocal guard_count
        check(not module.training and not torch.is_grad_enabled(), 'Frozen BiRNA contract broken')
        guard_count+=1
    model.birna.register_forward_pre_hook(frozen_guard)
    head_train=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':head_train,'lr':args.head_lr}],weight_decay=args.weight_decay)
    scaler=torch.amp.GradScaler('cuda',enabled=False)  # BF16, as in upstream
    asl=u.AsymmetricLoss(args.gamma_neg,args.gamma_pos,args.asl_clip)
    masked_bce=u.masked_bce; localization_loss=u.localization_loss
    step_total=0; history=[]
    for epoch in range(1,args.epochs+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        totals=np.zeros(3); batches=0; steps=0; start=time.monotonic()
        seen=0
        for bi,(onehot,signal,y,candidate) in enumerate(train_loader,1):
            seen+=len(onehot)
            onehot,signal,y,candidate=[x.to(device,non_blocking=True) for x in (onehot,signal,y,candidate)]
            with torch.amp.autocast(device_type=device.type,dtype=amp_dtype,
                                    enabled=bool(args.amp and device.type=='cuda')):
                logits,_,_=model(onehot,signal,candidate)
                cls=asl(logits,y,candidate) if args.loss=='asl' else masked_bce(logits,y,candidate)
                loc=localization_loss(logits,y,candidate)
                total=cls+args.lambda_loc*loc
                scaled=total/args.grad_accum
            if not torch.isfinite(total):
                raise FloatingPointError(f'Nonfinite loss epoch={epoch}, batch={bi}.')
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            if bi%args.grad_accum==0 or bi==len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                gn=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                if not torch.isfinite(gn):
                    raise FloatingPointError('Nonfinite gradients; no checkpoint accepted.')
                if scaler.is_enabled():
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True); steps+=1; step_total+=1
            totals += [float(total.item()),float(cls.item()),float(loc.item())]; batches+=1
            if args.log_every and (bi==1 or bi%args.log_every==0 or bi==len(train_loader)):
                elapsed=time.monotonic()-start
                eta=elapsed/max(bi,1)*(len(train_loader)-bi)
                print(f'[TRAIN {epoch:02d}] {bi}/{len(train_loader)}; '
                      f'optimizer_steps={step_total}; loss={totals[0]/batches:.5f}; '
                      f'elapsed={elapsed/60:.1f}m; eta_epoch={eta/60:.1f}m',flush=True)
            if args.max_train_steps and step_total>=args.max_train_steps:
                break
        check(seen==len(train_idx), 'Incomplete epoch')
        history.append(dict(epoch=epoch,optimizer_steps=steps,optimizer_steps_total=step_total,n_train_windows=seen,
            train_loss=totals[0]/batches,train_token_loss=totals[1]/batches,train_localization_loss=totals[2]/batches))
        pd.DataFrame(history).to_csv(out/'train_history.csv',index=False)
        print(f'[EPOCH {epoch:02d}/{args.epochs}] train_loss={totals[0]/batches:.6f}; windows={seen}; no validation',flush=True)
    ck={'model_state_dict':model.state_dict(),'args':vars(args),'final_epoch':args.epochs,
        'stat_mean':torch.from_numpy(stat_mean),'stat_std':torch.from_numpy(stat_std),
        'split_sha256':u.DEFAULT_SPLIT_SHA256,'trainer_sha256':UPSTREAM_SHA256,'sequence_encoder':'birna',
        'parameter_counts':counts,'checkpoint_selection':'last_epoch','cfr':1}
    tmp=out/'final_model.pt.tmp'; torch.save(ck,tmp); os.replace(tmp,out/'final_model.pt')
    u.json_write(out/'training_complete.json',{'complete':True,'epochs':args.epochs,'optimizer_steps':step_total,'backbone_forward_calls':guard_count,'n_train':len(train_idx),'test_inference_calls':0})
    print('[TRAINING COMPLETE] final_model.pt saved',flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--birna-dir", type=Path, required=True)
    parser.add_argument("--split-npz", type=Path,
                        default=ROOT/"splits/strandfixed_strict_read_genomic_fixed_cv.npz")
    cli = parser.parse_args()
    check(cli.birna_dir.name == "birna_bert", "Expected a directory named birna_bert")
    args, dev = prepare(cli)
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    out = cli.out_dir
    out.mkdir(parents=True, exist_ok=False)
    mean, std = u.compute_stat_normalization(cli.data_dir, dev, args.seed, args.norm_max_rows)
    check(np.isfinite(mean).all() and np.isfinite(std).all(), "Invalid Stat channels")
    np.save(out/"stat_mean.npy", mean)
    np.save(out/"stat_std.npy", std)
    train(args, dev, out, torch.device("cuda"), mean, std)


if __name__ == "__main__":
    main()
