"""Independent entry; baseline/CFR share the EXACT pinned upstream training loop."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
import torch
from cfr_model import upstream, CFRSequenceSignalModel, UPSTREAM_SHA256


def bundle_hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--help' in argv or '-h' in argv:
        print('New argument: --cfr {0,1} (default 1). Fixed shared-window reference M1/K0; test disabled.\n')
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--cfr', type=int, choices=[0,1], default=1)
    extra, rest = p.parse_known_args(argv)
    for name, value in [('mix_last_n','1'),('unfreeze_last_n','0'),('birna_train_mode','eval')]:
        if not any(t == '--'+name or t.startswith('--'+name+'=') for t in rest):
            rest.extend(['--'+name,value])
    args = upstream.parse_args(rest)
    args.cfr = extra.cfr
    if (args.seq_encoder,args.mix_last_n,args.unfreeze_last_n,args.skip_independent_test,args.max_len) != ('birna',1,0,1,101):
        raise ValueError('This development runner requires BiRNA M1/K0, original L101, and skip_independent_test=1.')
    fixed = {'seed':42,'fusion_dim':192,'hidden':96,'dropout':.3,'head_lr':1e-4,
             'birna_lr':1e-5,'weight_decay':1e-4,'loss':'asl','gamma_neg':4.,
             'gamma_pos':1.,'asl_clip':.05,'lambda_loc':.1,'amp_dtype':'bfloat16'}
    if not args.smoke_test:
        fixed.update(batch_size=8,grad_accum=16,epochs=30,patience=5,amp=1)
    for key, expected in fixed.items():
        if getattr(args,key) != expected:
            raise ValueError(f'Fixed protocol: {key}={expected}; got {getattr(args,key)}')
    return args


def run_training(args, _test_backbone=None):
    history, models, handles = [], [], []
    original_model, original_eval = upstream.SequenceSignalModel, upstream.evaluate_to_metrics
    counts = {'backbone_forward_calls':0, 'frozen_eval_no_grad_violations':0}
    observations = []
    def factory(**kwargs):
        model = (CFRSequenceSignalModel if args.cfr else original_model)(**kwargs)
        models.append(model)
        def backbone_guard(module, inputs):
            counts['backbone_forward_calls'] += 1
            if module.training or torch.is_grad_enabled() or any(p.requires_grad for p in module.parameters()):
                counts['frozen_eval_no_grad_violations'] += 1
                raise RuntimeError('Frozen BiRNA contract broken.')
        handles.append(model.birna.register_forward_pre_hook(backbone_guard))
        def observe(module, inputs, output):
            if not module.training and args.cfr:
                observations.append(dict(module.cfr.last_diagnostics))
        handles.append(model.register_forward_hook(observe))
        return model
    def wrapped_eval(model, *values, **kwargs):
        observations.clear()
        if args.cfr:
            model.cfr.collect_diagnostics = True
        try:
            metrics, threshold = original_eval(model, *values, **kwargs)
        finally:
            if args.cfr:
                model.cfr.collect_diagnostics = False
        row = {'evaluation_number':len(history)+1, 'alpha':float(model.cfr.a.detach().tanh().cpu()) if args.cfr else 0.,
               'validation_batches':list(observations), 'validation_ap':metrics['candidate_token']['pr_auc']}
        history.append(row)
        upstream.json_write(Path(args.out_dir)/'cfr_validation_history.json',history)
        return metrics, threshold
    # Guard all NPZ member decoding, not merely the inference branch.
    original_getitem = np.lib.npyio.NpzFile.__getitem__
    def guarded_getitem(self, key):
        if 'test' in str(key).lower():
            raise RuntimeError('Independent Test NPZ decoding forbidden in CFR development.')
        return original_getitem(self,key)
    started = time.perf_counter()
    if torch.cuda.is_available() and args.device != 'cpu':
        torch.cuda.reset_peak_memory_stats()
    try:
        upstream.SequenceSignalModel, upstream.evaluate_to_metrics = factory, wrapped_eval
        np.lib.npyio.NpzFile.__getitem__ = guarded_getitem
        metrics = upstream.run_training(args,_test_backbone=_test_backbone)
        receipt = {'complete':True,'cfr':args.cfr,'upstream_sha256':UPSTREAM_SHA256,
                   'bundle_sha256':bundle_hashes(),'frozen_backbone_contract':counts,
                   'elapsed_seconds':time.perf_counter()-started,'best_validation_diagnostics':history[-1],
                   'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if models[0].base_to_token.is_cuda else None,
                   'independent_test_access':False}
        upstream.json_write(Path(args.out_dir)/'cfr_completion.json',receipt)
        return metrics
    finally:
        upstream.SequenceSignalModel, upstream.evaluate_to_metrics = original_model, original_eval
        np.lib.npyio.NpzFile.__getitem__ = original_getitem
        for handle in handles:
            handle.remove()


if __name__ == '__main__':
    run_training(parse_args())
