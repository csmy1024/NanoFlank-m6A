"""S1 screening for aligned features. Only the training helpers use annotations."""
from collections import Counter
import itertools

import numpy as np


def exact_wilcoxon_lookup(max_n: int):
    """Two-sided signed-rank lookup using untied ordinal ranks."""
    lookup = {}
    for n in range(max_n + 1):
        if n == 0:
            lookup[n] = np.ones(1, dtype=np.float32)
            continue
        total = n * (n + 1) // 2
        counts = Counter()
        ranks = list(range(1, n + 1))
        for bits in itertools.product((0, 1), repeat=n):
            counts[sum(r for r, b in zip(ranks, bits) if b)] += 1
        denom = float(2**n)
        arr = np.ones(total + 1, dtype=np.float32)
        for wmin in range(total + 1):
            arr[wmin] = sum(
                c for s, c in counts.items() if min(s, total - s) <= wmin
            ) / denom
        lookup[n] = arr
    return lookup


def wilcoxon_exact_no_ties_pvalues(d: np.ndarray, lookup) -> np.ndarray:
    """
    Compute two-sided signed-rank probabilities for each row.
    Break ties in absolute difference by the original position.
    """
    d = np.asarray(d, dtype=np.float64)
    m, width = d.shape
    p = np.ones(m, dtype=np.float32)

    finite = np.all(np.isfinite(d), axis=1)
    nonzero = np.abs(d) > 1e-12
    n_eff = nonzero.sum(axis=1)

    abs_d = np.where(nonzero, np.abs(d), np.inf)
    order = np.argsort(abs_d, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int16)
    ranks[np.arange(m)[:, None], order] = np.arange(1, width + 1, dtype=np.int16)

    w_plus = np.sum(ranks * ((d > 0) & nonzero), axis=1)
    total = n_eff * (n_eff + 1) // 2
    w_min = np.minimum(w_plus, total - w_plus).astype(np.int64)

    for n in np.unique(n_eff[finite]):
        n = int(n)
        mask = finite & (n_eff == n)
        if n < 2:
            p[mask] = 1.0
            continue
        p[mask] = lookup[n][w_min[mask]]
    return p


def compute_candidate_masks(
    seq: np.ndarray,
    stat: np.ndarray,
    level: np.ndarray,
    bse: np.ndarray,
    *,
    local_width: int,
    p_cutoff: float,
    row_chunk: int,
):
    n, k, _ = seq.shape
    if local_width % 2 != 1 or local_width < 3:
        raise ValueError("local_width must be odd and >=3")
    radius = local_width // 2
    if local_width > k:
        raise ValueError("local_width must not exceed kmer")

    a_mask = seq[:, :, 0] > 0.5  # DirectRM one-hot order: A,C,G,T
    observed_mean = stat[:, :, 0].astype(np.float64, copy=False)
    expected_level = level.astype(np.float64, copy=False)
    diff = observed_mean - expected_level

    pvalues = np.ones((n, k), dtype=np.float32)
    lookup = exact_wilcoxon_lookup(local_width)

    for s in range(0, n, row_chunk):
        e = min(s + row_chunk, n)
        d = diff[s:e]
        # shape: (B, k-local_width+1, local_width)
        windows = np.lib.stride_tricks.sliding_window_view(
            d, window_shape=local_width, axis=1
        )
        center_a = a_mask[s:e, radius : k - radius]
        flat_local = windows[center_a]
        if len(flat_local) == 0:
            continue
        pv = wilcoxon_exact_no_ties_pvalues(flat_local, lookup)
        interior = pvalues[s:e, radius : k - radius]
        interior[center_a] = pv

    wilcoxon_pass = pvalues < p_cutoff

    # insertion, deletion, mismatch; quality is a continuous feature.
    bse_error = (bse[:, :, 0:3] > 0).any(axis=2)
    bse_pass = bse_error

    candidate_mask = a_mask & (wilcoxon_pass | bse_pass)
    return (
        a_mask.astype(np.uint8),
        pvalues,
        wilcoxon_pass.astype(np.uint8),
        bse_pass.astype(np.uint8),
        candidate_mask.astype(np.uint8),
    )


def fix_negative_orientation(stat, bse, strands):
    """Copy selected windows; align negative Stat/BSE[0:3] to seq/label tokens.

    Input/output shape is (N, K, 8)/(N, K, 4). Quality is deliberately
    untouched here and must be reconstructed before negative output is saved.
    This function never changes the input arrays, including positive rows.
    """
    stat = np.asarray(stat)
    bse = np.asarray(bse)
    strands = np.asarray(strands).astype(str)
    if stat.ndim != 3 or stat.shape[2] != 8:
        raise ValueError(f'Expected Stat (N,K,8), got {stat.shape}')
    if bse.shape != stat.shape[:2] + (4,):
        raise ValueError(f'Inconsistent BSE shape: {bse.shape}')
    if strands.shape != (len(stat),) or not np.all(np.isin(strands, ['+', '-'])):
        raise ValueError('Each window must have explicit + or - strand')
    corrected_stat = stat.copy()
    corrected_bse = bse.copy()
    negative = strands == '-'
    corrected_stat[negative] = stat[negative, ::-1, :]
    corrected_bse[negative, :, :3] = bse[negative, ::-1, :3]
    return corrected_stat, corrected_bse


def reference_quality_from_alignment(alignment):
    """Map BAM-oriented query Phred z-scores to reference positions.

    All present read qualities, including insertion/soft-clip bases, determine
    the population mean/std (float64, ddof=0). A zero standard deviation gives
    a zero z-score for every query base. D/N have no query base and default to
    zero; I/S have no reference base and never receive a reference assignment.
    No quality is guessed or copied from adjacent bases.
    """
    if alignment.is_unmapped or alignment.reference_start is None:
        raise ValueError('Cannot map quality from an unmapped alignment')
    qualities = alignment.query_qualities
    if qualities is None or len(qualities) == 0:
        raise ValueError(f'{alignment.query_name}: BAM query qualities are missing')
    phred = np.asarray(qualities, dtype=np.float64)
    if len(phred) != alignment.query_length or not np.isfinite(phred).all():
        raise ValueError(f'{alignment.query_name}: invalid BAM query qualities')
    if np.any(phred == 255):
        raise ValueError(f'{alignment.query_name}: BAM quality 255 denotes missing quality')
    mean = float(np.mean(phred))
    std = float(np.std(phred, ddof=0))
    z = np.zeros_like(phred) if std == 0 else (phred - mean) / std

    # This separate CIGAR walk classifies null-query reference positions and
    # cross-checks get_aligned_pairs; it does not infer qualities for them.
    ref = int(alignment.reference_start)
    query = 0
    cigar_query_by_ref = {}
    absent_query_reason = {}
    cigar_counts = Counter()
    for operation, length in alignment.cigartuples or ():
        operation, length = int(operation), int(length)
        cigar_counts[str(operation)] += length
        if operation in (0, 7, 8):  # M, =, X
            for shift in range(length):
                cigar_query_by_ref[ref + shift] = query + shift
            ref += length
            query += length
        elif operation in (2, 3):  # D, N: reference position without query base
            reason = 'deletion' if operation == 2 else 'reference_skip'
            for shift in range(length):
                cigar_query_by_ref[ref + shift] = None
                absent_query_reason[ref + shift] = reason
            ref += length
        elif operation in (1, 4):  # I, S: query base without reference position
            query += length
        elif operation == 5:       # H: absent from stored sequence and qualities
            continue
        else:
            raise ValueError(f'{alignment.query_name}: unsupported CIGAR operation {operation}')
    if ref != alignment.reference_end or query != len(phred):
        raise ValueError(f'{alignment.query_name}: CIGAR reference/query span mismatch')

    query_by_ref = {}
    for qpos, gpos in alignment.get_aligned_pairs():
        if gpos is None:
            continue  # insertion/soft clip has no reference position
        gpos = int(gpos)
        qpos = None if qpos is None else int(qpos)
        if gpos in query_by_ref:
            raise ValueError(f'{alignment.query_name}: duplicate/ambiguous reference position {gpos}')
        if qpos is not None and not 0 <= qpos < len(phred):
            raise ValueError(f'{alignment.query_name}: invalid query index {qpos}')
        query_by_ref[gpos] = qpos
    if query_by_ref != cigar_query_by_ref:
        raise ValueError(f'{alignment.query_name}: aligned-pairs and CIGAR mapping disagree')
    return {
        'zscore': z,
        'query_by_reference': query_by_ref,
        'default_reason_by_reference': absent_query_reason,
        'phred_mean': mean,
        'phred_std_ddof0': std,
        'zero_std': std == 0,
        'cigar_base_counts': dict(cigar_counts),
    }


def screen(seq, stat, level, bse):
    """Return a boolean candidate mask before Stat z-scoring.

    Inputs are transcript-oriented. level contains the expected current at
    each reference base, in the same units as the observed mean current.
    """
    shape = seq.shape[:2]
    if seq.shape != (len(seq), 101, 4) or stat.shape != shape + (8,) or bse.shape != shape + (4,) or level.shape != shape:
        raise ValueError("Expected aligned windows with 101 positions")
    if not np.isfinite(stat).all():
        raise ValueError("Exclude windows with invalid Stat values before screening")
    return compute_candidate_masks(seq, stat, level, bse, local_width=9,
                                   p_cutoff=0.01, row_chunk=4096)[-1].astype(bool)


def training_eligible(labels, candidate_mask):
    """Positive-window gate only, separate from anchor sampling and prediction."""
    if labels.shape != candidate_mask.shape:
        raise ValueError("Mismatched labels and mask")
    return ((labels > 0.5) & candidate_mask.astype(bool)).any(axis=1)


def label_token_windows(meta, site_arrays, kmer, feature_coord):
    n = len(meta)
    y_token = np.zeros((n, kmer), dtype=np.uint8)
    n_m6a = np.zeros(n, dtype=np.int16)
    offsets_str = [""] * n
    positions_str = [""] * n

    tmp = meta[["seqnames", "start", "end", "strand"]].copy()
    tmp["idx"] = np.arange(n)

    for (chrom, strand), sub in tmp.groupby(["seqnames", "strand"], sort=False):
        sites = site_arrays.get((chrom, strand))
        if sites is None or len(sites) == 0:
            continue
        starts = sub["start"].to_numpy(dtype=np.int64)
        ends = sub["end"].to_numpy(dtype=np.int64)
        idxs = sub["idx"].to_numpy(dtype=np.int64)

        if feature_coord == "0based_halfopen":
            lefts = starts + 1
            rights = ends
        else:
            lefts = starts
            rights = ends

        lo = np.searchsorted(sites, lefts, side="left")
        hi = np.searchsorted(sites, rights, side="right")

        for lidx, hidx, left, idx in zip(lo, hi, lefts, idxs):
            if hidx <= lidx:
                continue
            pos = sites[lidx:hidx]
            raw_offsets = pos - left
            offsets = (kmer - 1) - raw_offsets if strand == "-" else raw_offsets
            ok = (offsets >= 0) & (offsets < kmer)
            offsets = offsets[ok].astype(np.int64)
            pos = pos[ok].astype(np.int64)
            if len(offsets) == 0:
                continue
            y_token[idx, offsets] = 1
            uniq_offsets = np.unique(offsets)
            n_m6a[idx] = len(uniq_offsets)
            offsets_str[idx] = ";".join(map(str, uniq_offsets.tolist()))
            positions_str[idx] = ";".join(map(str, pos.tolist()))
    return y_token, n_m6a, offsets_str, positions_str
