# Reproducibility

[Project README](../README.md)

The synthetic example tests the model on artificial windows. The results checker independently computes metrics from published counts and fold summaries. These checks require different inputs and neither requires the original reads.

## Environments

The training scripts read the archived indices directly. Generating the original partition and training the models used different versions of scikit-learn.

| Stage | Python | NumPy | pandas | scikit-learn | Evidence |
| --- | --- | --- | --- | --- | --- |
| Dataset partitioning | 3.11.5 | 1.24.3 | 2.0.3 | 1.3.0 | Split manifest, generator version checks and independent validation record |
| Five-fold training | 3.12.3 | 2.0.2 | 2.3.3 | 1.6.1 | Execution records and environment captures for folds 0–1 and 2–4 |
| Full-development fit | 3.12.3 | 2.0.2 | 2.3.3 (reference) | 1.6.1 (reference) | Run configuration for Python and NumPy, reference dependency list for pandas and scikit-learn |
| Synthetic inference check | 3.9.25 | 2.0.2 | 2.3.3 | 1.6.1 | [Release dependencies](../requirements.txt) and local inference environment |

The training environment included PyTorch 2.8.0+cu128, Transformers 4.57.6, einops 0.8.2 and safetensors 0.8.0. The full-development run recorded PyTorch 2.8.0+cu128 but did not independently log the installed scikit-learn version. The inference check used PyTorch 2.8.0+cu128, Transformers 4.57.6, einops 0.8.1, safetensors 0.7.0 and huggingface-hub 0.36.0.

Use a PyTorch build compatible with your device. CPU inference uses FP32. CUDA inference uses BF16 autocasting and computes sigmoid probabilities from FP32 logits. Device, precision and batch composition can affect numerical results.

## Encoder and model files

[The download helper](../tools/fetch_encoder.py) retrieves the [BiRNA-BERT revision used for this study](https://huggingface.co/buetnlpbio/birna-bert/tree/35bceaf6bae841d407d27e74e1ce2afe11f0bda6) and verifies each file before creating an empty `__init__.py`. Review the external Python modules before importing them. The new folder must be named `birna_bert` and reside outside the repository.

- Revision: `35bceaf6bae841d407d27e74e1ce2afe11f0bda6`
- SHA-256 of `pytorch_model.bin`: `4833ca3207d1908a86acffc84d6435379ab65c8da8f1790065c3c683bdacef3b`

The published and local `config.json` files differ only in the repository prefix of two `auto_map` entries. [The loader](../src/predict.py) accepts both verified hashes. It uses the custom encoder and excludes the masked language modeling head.

The loader maps the 136 frozen encoder entries from `bert.*` to `birna.*` and combines them with 58 entries from [the project checkpoint](../model/nanoflank_non_birna.safetensors). The latter includes the nucleotide mapping buffer and contains no encoder weights. The loader checks all 194 keys, shapes and dtypes before strict loading. [model_settings.json](../model_settings.json) documents the configuration and does not override runtime parameters.

The release check compared the reconstructed state with the original checkpoint byte for byte. Within each precision mode, the two models produced identical logits and candidate probabilities on four synthetic windows. The prediction program uses the released project parameters even if a new refit is present.

## Candidate selection

[DirectRM](https://github.com/yuxinPenny/DirectRM) provides upstream processing resources. Supplementary Methods S1–S3 describe feature extraction, screening and standardization.

In the original extraction format, `fix_negative_orientation` reverses Stat and the first three BSE channels for negative-strand windows. Reconstruct quality in transcript order from the alignment using `reference_quality_from_alignment`. Skip reversal for features already in transcript order.

Call `screen(seq, stat, level, bse)` in [candidate_rules.py](../src/candidate_rules.py) before Stat standardization. Expected current levels have shape N × 101 and use the same units as observed mean current. A reference adenosine passes if either condition holds.

1. A two-sided signed-rank test of observed minus expected current in the centered nine-nucleotide neighborhood gives *P* < 0.01.
2. The adenosine has an insertion, deletion or mismatch flag.

The test discards differences of magnitude at most 1e−12 and breaks ties in absolute differences by position using stable ordinal ranks. A nonfinite difference, fewer than two retained pairs or an incomplete neighborhood gives *P* = 1. At window edges, only the error rule can admit a candidate. Quality remains a continuous feature.

For supervised data construction, `label_token_windows` maps sorted, one-based annotation coordinates to strand-specific offsets. Use `0based_halfopen` for BED-style intervals. The study sampled up to 60 windows per anchor before screening and up to 30 eligible windows afterwards. `training_eligible` tests whether a window contains a reference-positive candidate. Inference uses the candidate mask without this label-based restriction.

## Partitioning and fitting

Windows from the same read or overlapping on the same chromosome and strand were grouped by transitive connectivity. Of 3,138 components, 471 were assigned to the independent test set and 2,667 to development. The [fixed NPZ](../splits/strandfixed_strict_read_genomic_fixed_cv.npz) contains test indices and five training–validation index pairs. These row numbers refer to the original 308,613 windows and cannot identify a read or genomic site on their own.

The [cross-validation entry point](../src/train_shared_window_cfr.py) enforces the study settings. Specify `--patience 5` explicitly because [the shared trainer](../src/upstream_train_two_branch.py) retains a default of 2. Keep that file byte-for-byte intact, including line endings. [cfr_model.py](../src/cfr_model.py) verifies its SHA-256 at import.

Validation AP peaked at epochs 4, 5, 3, 4 and 6 for folds 0–4, respectively. [The full-development trainer](../src/train_cfr_full_development.py) reads these decisions from [cross_validation.tsv](../results/cross_validation.tsv). It rounds their mean of 4.4 to four epochs, initializes the trainable layers afresh, retains the final short batch and saves the last checkpoint without early stopping or test inference. Locally generated training checkpoints include external encoder weights.

Each fold used up to 200,000 training windows sampled without replacement to estimate channel means and population standard deviations. The final model re-estimated these statistics on the development pool. [stat_mean.npy](../model/stat_mean.npy) and [stat_std.npy](../model/stat_std.npy) belong to that model. BSE channels are concatenated after Stat standardization.

## Results and evaluation units

| Files | Interpretation |
| --- | --- |
| [dataset.tsv](../results/dataset.tsv), [fold_sizes.tsv](../results/fold_sizes.tsv) | Table 1. Partition sizes and training and validation counts for each fold. |
| [cross_validation.tsv](../results/cross_validation.tsv) | Table 2 and Supplementary Table S6. The 15 rows cover three configurations and five folds. Means and sample SDs give each fold equal weight. |
| [candidate_test.tsv](../results/candidate_test.tsv) | The final model scored 258,672 candidate observations in 47,694 independent test windows. |
| [retrieval.tsv](../results/retrieval.tsv) | Table 3. Six inference conditions. AP differences are in thousandths relative to Full. Bypass disables the update in a trained model, whereas CFR-off is trained separately. |
| [cropping.tsv](../results/cropping.tsv) | The cropping analysis included 4,800 validation sites with complete local neighborhoods. |
| [shared_sites.tsv](../results/shared_sites.tsv) | Table 4. Five methods on 465 shared DRACH sites, comprising 397 reference-positive and 68 background sites. |

**Training evaluation and replay.** Mean validation AP was 0.957396 during training and 0.957392 when the same checkpoints were replayed locally on the same validation candidates. Both round to 0.9574. The exact numerical source of the difference remains unresolved. Intervention effects use the paired Full replay as their reference.

**Site aggregation.** Averaging overlapping observations within each read and site gave 213,003 read–site pairs. Equal weighting across reads yielded 47,854 genomic sites. Of these, 4,978 matched DRACH and 465 had valid scores from all five methods.

**Metric checks.** [Candidate counts](../results/candidate_score_counts.tsv.gz) and [site counts](../results/site_score_counts.tsv.gz) give the numbers of reference-positive and background observations at each distinct score for each method. [check_results.py](../tools/check_results.py) computes AP by summing precision values weighted by increments in recall and credits tied positive–background pairs with half a win for ROC-AUC. Grouped counts omit read identifiers, coordinates, window indices and cross-method pairings. Fold summaries support recalculation of the means and sample SDs but do not contain the predictions needed to regenerate validation curves.

## File integrity and data scope

[SHA256SUMS](../SHA256SUMS) lists all tracked files except the manifest itself. On systems with GNU Coreutils, verify the checkout from the repository root with `sha256sum -c SHA256SUMS`.

The public accessions in the [README](../README.md#data-availability) identify the source projects. A one-to-one mapping between every local read and a public run has not been established. Reference labels used the deduplicated union of hg38 high-resolution m6A-Atlas v2.0 and RMBase sites overlapping peak intervals on the same strand. The release excludes raw POD5 signals, the 250 processed batches, source databases and third-party weights. The available summaries cannot reconstruct the full cohort, paired interventions or the original preprocessing pipeline.
