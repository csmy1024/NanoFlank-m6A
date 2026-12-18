# NanoFlank-m6A

## Overview

NanoFlank-m6A predicts N⁶-methyladenosine (m⁶A) sites from nanopore direct RNA sequencing data. It scores multiple candidate adenosines in a shared 101-nucleotide window using RNA sequence, ionic current and basecalling features.

The repository provides the trained model parameters, training and inference code, fixed split indices and aggregate results. You can [score preprocessed windows](#quick-start) or [check the reported metrics](#results) without access to the original reads.

## Model architecture

A frozen [BiRNA-BERT encoder](https://huggingface.co/buetnlpbio/birna-bert/tree/35bceaf6bae841d407d27e74e1ce2afe11f0bda6) represents the RNA sequence. A second branch encodes eight current statistics and four basecalling features. The fusion layer uses nucleotide position and candidate status to query both branches and weight their contributions.

[Candidate-guided flank retrieval (CFR)](src/cfr_model.py) forms a query for each candidate by combining its sequencing features with the mean sequence representation over the available positions within ±4 nucleotides. Candidates share the sequence keys and values but attend separately to positions 5–50 nucleotides away on either side, within the available window. A gated residual updates the candidate representations before a bidirectional LSTM processes the full window. A position-wise prediction head assigns each candidate a probability.

## Installation

Run the commands from the repository root in a clean Python environment. The [pinned dependencies](requirements.txt) were tested with Python 3.9 for inference. The second command downloads the frozen encoder and its custom Python modules into a new directory outside the repository.

```bash
python -m pip install -r requirements.txt
python tools/fetch_encoder.py ../birna_bert
```

## Quick start

The example generates four synthetic windows. One contains candidates at both boundaries and another contains none. Use a new example directory and output file.

```bash
python tools/make_example.py ../example_windows
python src/predict.py --birna-dir ../birna_bert --input-dir ../example_windows --output ../scores.tsv
```

To score your own windows, replace `../example_windows` with the directory containing the four arrays below. Inference runs on the CPU in FP32 by default. Add `--device cuda` for BF16 inference on a compatible GPU.

The example returns six rows in `../scores.tsv`, ordered by window and nucleotide position. Each row contains the zero-based `window_idx` and `token_offset` and the predicted probability `y_prob`. If the entire mask is empty, the output contains only the header.

## Input format

Supply four numeric NumPy arrays in transcript order, with the same *N* windows in each file. Inference requires no labels.

| File | Shape | Channels in input order |
| --- | --- | --- |
| `X_seq.npy` | N × 101 × 4 | One-hot A, C, G, T (T represents U) |
| `X_stat.npy` | N × 101 × 8 | Mean, population SD, sample count, minimum, first quartile, median, third quartile, maximum |
| `X_bse.npy` | N × 101 × 4 | Insertion, deletion, mismatch, read-standardized base quality |
| `loss_mask.npy` | N × 101 | Boolean mask identifying candidate adenosines |

Compute Stat features from read-normalized current. Pass these features to [the prediction script](src/predict.py) before z-scoring. It standardizes each Stat channel using the development-set mean and standard deviation, then appends the BSE channels unchanged. For mask construction and strand handling, see [Candidate selection](docs/reproducibility.md#candidate-selection).

## Training

The training scripts require a BF16-capable CUDA GPU, the four input arrays and `y_token.npy` (N × 101). The [fixed indices](splits/strandfixed_strict_read_genomic_fixed_cv.npz) refer to the original ordering of 308,613 windows. These training arrays are not distributed.

For five-fold cross-validation, run the first command separately for folds 0–4, changing both `--fold` and `--out_dir`. The second command trains the final model on all 260,919 development windows.

```bash
python src/train_shared_window_cfr.py --data_dir ../windows --model_dir ../birna_bert --code_parent .. --split_npz splits/strandfixed_strict_read_genomic_fixed_cv.npz --out_dir ../fold0 --fold 0 --seq_encoder birna --cfr 1 --patience 5 --device cuda
python src/train_cfr_full_development.py --data-dir ../windows --birna-dir ../birna_bert --out-dir ../refit
```

We selected the checkpoint with the highest validation AP in each fold. The mean of the five selected epoch counts was 4.4, which we rounded to four epochs for the final fit.

The original partitioning and cross-validation environments used scikit-learn 1.3.0 and 1.6.1, respectively. See [Reproducibility](docs/reproducibility.md) for environment versions, checkpoint selection and file verification.

## Results

| Evaluation | Evaluation unit | Average precision (AP) | ROC-AUC |
| --- | --- | ---: | ---: |
| [Five-fold validation](results/cross_validation.tsv) | Mean across validation folds | 0.9574 | 0.9827 |
| [Independent test](results/candidate_test.tsv) | 258,672 candidate observations | 0.9522 | 0.9795 |
| [Five-method comparison](results/shared_sites.tsv) | 465 shared DRACH sites | 0.9865 | 0.9276 |

Cross-validation results correspond to Table 2 and Supplementary Table S6. Each fold contributes equally to the reported mean.

The independent test and the five-method comparison used the same final model. The former counted each candidate occurrence in a window separately. For the latter, we averaged predictions from overlapping windows within each read at a site, then averaged across reads with equal weight.

All evaluation windows contained at least one reference-positive candidate. Background candidates lacked a positive annotation. The labels describe genomic sites and do not establish the modification state of individual RNA molecules.

The following command checks partition counts and summarizes the five folds. It also recomputes AP and ROC-AUC from grouped scores for both test evaluations. It uses only the Python standard library (Python 3.10 or later).

```bash
python tools/check_results.py
```

## Data availability

The nanopore direct RNA sequencing project is available through [NCBI BioProject PRJNA1273605](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1273605). The m⁶A RIP-seq data are available through [GEO GSE286110](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE286110). Reference annotations came from m6A-Atlas v2.0 and RMBase.

The [released results](results/) include grouped score counts without read identifiers or genomic coordinates. The repository excludes raw signals, the full set of processed windows and source annotation tables. Reconstructing the study cohort and retraining the reported models therefore require additional data.

## Citation

The accompanying manuscript is unpublished.

> NanoFlank-m6A: Nanopore m⁶A site prediction using a pre-trained RNA language model and candidate-guided flank retrieval

To cite the software, use the [repository URL](https://github.com/csmy1024/NanoFlank-m6A) and the commit identifier for the version used in your analysis.

## License

The [MIT License](LICENSE) covers the original project code. It does not license model weights or data. Third-party resources retain their respective terms.
