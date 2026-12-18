# NanoFlank-m6A

**Nanopore m⁶A site prediction using a pre-trained RNA language model and candidate-guided flank retrieval**

NanoFlank-m6A assigns a score to each candidate adenosine in a shared 101-nucleotide window. It combines frozen BiRNA-BERT representations with ionic current statistics and basecalling features. A candidate-specific query retrieves sequence context 5–50 nucleotides away. A gated residual update precedes the bidirectional LSTM and position-wise prediction head.

## Checking the reported results

From the repository root, run `python tools/check_results.py` with Python 3.10 or later. This check uses only the standard library. It calculates fold means and sample standard deviations, checks partition counts, and recomputes AP and ROC-AUC from both sets of grouped scores. It does not train a model.

| Evaluation | Unit and sample | Average precision | ROC-AUC |
| --- | --- | ---: | ---: |
| Five-fold validation | Mean across five validation folds | 0.9574 | 0.9827 |
| Independent test | 258,672 candidate observations | 0.9522 | 0.9795 |
| Five-method comparison | 465 shared DRACH sites | 0.9865 | 0.9276 |

All windows used for evaluation contain a reference-positive candidate. Background sites have no positive reference annotation, but their modification states are unknown. These scores concern reference-site identification in this cohort. They do not establish individual-molecule modification status.

### Files in results/

- `dataset.tsv` and `fold_sizes.tsv` give the counts in Table 1. Windows from the same read or overlapping on the same chromosome and strand remain together through connected components.
- `cross_validation.tsv` contains the 15 fold records behind Table 2 and Supplementary Table S1. Each fold contributes equally. The AP-selected epochs for NanoFlank-m6A were 4, 5, 3, 4 and 6. The final model used four epochs on all 260,919 development windows.
- `candidate_test.tsv` reports the single final model evaluated on the held-out windows.
- `retrieval.tsv` contains the six conditions in Table 3. The AP difference is expressed in thousandths relative to Full. Bypass turns off the update at inference in the trained model. CFR-off is trained separately.
- `cropping.tsv` describes the 4,800 validation sites with complete local neighborhoods used for the cropping analysis.
- `shared_sites.tsv` reports the five methods in Table 4. We averaged repeated window probabilities within a read and site and then averaged across reads. Of 47,854 distinct genomic sites, 4,978 matched DRACH and 465 received valid scores from all five methods. The common subset contained 397 reference-positive and 68 background sites.
- The two `*_score_counts.tsv.gz` files contain the positive and background counts at each distinct score per method, without genomic coordinates, read identifiers or window indices. They allow recalculation of AP and ROC-AUC. They cannot be used to reconstruct site pairings or the original data split.

## Score a small synthetic example

Use a clean Python environment. Run these commands from the repository root.
The default inference path uses CPU FP32. CUDA inference uses BF16 and requires
a compatible PyTorch installation and device. Scores can vary across precision
modes, devices and batch composition.

```bash
python -m pip install -r requirements.txt
python tools/fetch_encoder.py ../birna_bert
python tools/make_example.py ../example_windows
python src/predict.py --birna-dir ../birna_bert --input-dir ../example_windows --output ../scores.tsv
```

For GPU inference add `--device cuda`. Use fresh paths for the example and
scores. The four artificial windows have six candidate positions, including
both edges and one window with no candidates. The tab-separated output has
three columns, `window_idx` and `token_offset` (both zero-based) and `y_prob`.
Rows follow window order, then position. Empty masks yield only a header.
No label file or training history is needed. The scores refer to candidate
observations. Site aggregation requires additional read and coordinate metadata.

The download helper obtains the external encoder and its custom Python files at
the pinned revision, verifies their digests and adds an empty `__init__.py`.
Use a new folder named `birna_bert` outside this repository. Review external
source code before importing it. The model loads only the encoder, merges
136 frozen and 58 project state entries, and requires an exact state-key match.
The original project's local config differs from the published config only in
the repository prefix of two auto_map entries. Both hashes are accepted.
The public checkpoint contains no BiRNA tensors. The file `model_settings.json`
documents the released configuration. It is not a runtime override.

## Model inputs

The input boundary is a batch of strand-oriented windows in transcript order. N denotes the window count. The model expects the following arrays.

| Array | Shape | Meaning |
| --- | --- | --- |
| X_seq | N × 101 × 4 | One-hot A, C, G, T. T represents U. |
| X_stat | N × 101 × 8 | Per-base mean, population SD, sample count, minimum, first quartile, median, third quartile and maximum after read-level signal normalization, before model standardization |
| X_bse | N × 101 × 4 | Insertion, deletion, mismatch and read-standardized base quality |
| loss_mask | N × 101 | Boolean candidate mask. No reference labels are required for scoring. |

Save each array under the listed name with the `.npy` extension, using numeric
dtypes and no Python objects. `src/predict.py` applies the supplied development-set
Stat parameters once. Pass unstandardized Stat channels. Do not standardize BSE a second time. Selecting training windows that contain positive labels is separate from selecting candidate adenosines at inference. See Supplementary Methods S1–S3 for signal processing, selection and normalization.

### Candidate selection

`src/candidate_rules.py` provides the project's S1 routines. Call
`screen(seq, stat, level, bse)` on transcript-oriented windows if expected
current levels (N × 101) are available. Reference A is required. Either a
two-sided nine-position signed-rank P value below 0.01 or an insertion,
deletion or mismatch flag at that A is sufficient. Incomplete neighborhoods
can pass only via the error rule. Quality is not a binary error flag.
The implementation drops differences of magnitude at most 1e-12 and uses
stable ordinal ranks for ties.

For the original extraction format, `fix_negative_orientation` reverses Stat
and the three error channels for negative-strand windows. Reconstruct the
fourth channel from the alignment in transcript order using the mapping in
`reference_quality_from_alignment`. Do not reverse already aligned features.
These helpers do not load raw signal. For supervised construction only,
`label_token_windows` maps sorted, one-based annotation coordinates to
strand-specific offsets (use `0based_halfopen` for BED-style intervals).
`training_eligible` checks for a reference-positive candidate. The project
sampled up to 60 windows per anchor before screening and up to 30 eligible
windows afterwards. The prediction program never applies this label gate.

## Training reference

The original training used Python 3.12.3, torch 2.8.0+cu128, NumPy 2.0.2,
pandas 2.3.3, scikit-learn 1.6.1, Transformers 4.57.6, einops 0.8.2 and
safetensors 0.8.0. Use a BF16-capable CUDA system for training. The two
trainers below require the original row ordering, the four input arrays
above and `y_token.npy` (N × 101). These study arrays are not included.
Commands show the original input contract and require user-supplied data.
Use a new output path for every run.

```bash
python src/train_shared_window_cfr.py --data_dir ../windows --model_dir ../birna_bert --code_parent .. --split_npz splits/strandfixed_strict_read_genomic_fixed_cv.npz --out_dir ../fold0 --fold 0 --seq_encoder birna --cfr 1 --patience 5 --device cuda
python src/train_cfr_full_development.py --data-dir ../windows --birna-dir ../birna_bert --out-dir ../refit
```

Use folds 0–4 separately for validation, replacing both the fold and output
directory. Pass patience 5 explicitly. The shared upstream module retains a
legacy default of 2. Keep its bytes unchanged because `cfr_model.py` checks
its SHA-256. The full-development script uses the archived fold decisions
in `results/cross_validation.tsv` instead of requiring five training directories.
It verifies the partition, re-estimates Stat moments on the development pool,
retains the final short batch and saves the fourth epoch without early stopping
or test inference. Its local training output includes third-party weights.
The prediction program uses the published project parameters, not new training
outputs.

The Full row in `results/retrieval.tsv` is from local replay of the same
validation checkpoints. Its mean AP (0.957392) differs slightly from the
training-time value (0.957396). Intervention deltas use the paired replay;
both means round to 0.9574. Fold summaries do not provide raw fold predictions.
The grouped counts permit score-based checks, not independent reconstruction
of the original cohort, interventions or site correspondences.

## External resources

- [Direct RNA sequencing project PRJNA1273605](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1273605) and [RIP-seq series GSE286110](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE286110). These are project-level references. A one-to-one mapping of every local raw read to one public run has not been established.
- Reference sites were assembled from the hg38 high-resolution m6A-Atlas v2.0 table and RMBase, using the deduplicated union after same-strand overlap with peak regions.
- [BiRNA-BERT checkpoint and model code](https://huggingface.co/buetnlpbio/birna-bert/tree/35bceaf6bae841d407d27e74e1ce2afe11f0bda6). The expected SHA-256 of pytorch_model.bin is `4833ca3207d1908a86acffc84d6435379ab65c8da8f1790065c3c683bdacef3b`. Use the encoder from the matching custom architecture. The masked language modeling head is not part of NanoFlank-m6A.
- [DirectRM](https://github.com/yuxinPenny/DirectRM) provides upstream processing resources.

The repository excludes raw POD5 signals, the 250 processed batches, third-party weights and source databases. Fixed row indices apply only to the original ordering of the 308,613 windows. Summary tables cannot reconstruct that dataset or reproduce the entire training pipeline.

## Licensing

The MIT license applies to the original project source code. Third-party software, weights and database content retain their respective terms. The code license does not grant rights to third-party content or establish separate reuse terms for model weights or data.
