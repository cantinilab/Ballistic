#!/usr/bin/env python
"""Consensus spatial domains via latent class analysis over base clusterings (SACCELERATOR-style).

Implements the SACCELERATOR consensus recipe (github.com/SpatialHackathon/
SACCELERATOR, `consensus/03_Consensus_lca`) in pure Python (no R/diceR):

1. load the base clusterings (BCs) — the per-timepoint domain CSVs produced by
   the pipeline (SACCELERATOR methods);
2. relabel each BC by descending cluster frequency (SACCELERATOR
   convention), then Hungarian-align every BC (except the first) to the first
   BC on the co-occurrence contingency table — this is diceR's
   `relabel_class` (min_fnorm + clue::solve_LSAP), which makes cluster ids
   mean the same thing across base clusterings before the consensus;
3. run latent class analysis per timepoint (diceR:::LCA -> poLCA::poLCA,
   ported to numpy — see lca_consensus) with R = number of cell types
   (default: derived from `obs['annotation']`, excluding 'Unknown'),
   n_rep random restarts, seed fixed;
4. offset the local labels by k per timepoint and write a CSV in the same
   format as the per-method per-timepoint files, so the dashboard consumes
   it as a new grouping.

The consensus is computed *within* each timepoint (cells are only compared to
cells of the same slice), which is what makes it much purer than a pooled
consensus.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[1]

# Named presets for --bcs. Each entry: (csv filename pattern, label column).
BC_PRESETS = {
    # SACCELERATOR BCs (LCA consensus over all SACCELERATOR methods, or
    # any single method's per-timepoint domains).
    'saccelerator': ('{prefix}_saccelerator_domains_per_timepoint{suffix}.csv', 'domain_local'),
    'saccelerator_sedr': ('{prefix}_saccelerator_sedr_per_timepoint{suffix}.csv', 'domain_local'),
    'saccelerator_spagcn': ('{prefix}_saccelerator_spagcn_per_timepoint{suffix}.csv', 'domain_local'),
    'saccelerator_graphst': ('{prefix}_saccelerator_graphst_per_timepoint{suffix}.csv', 'domain_local'),
}
DEFAULT_BCS = 'saccelerator_sedr,saccelerator_spagcn,saccelerator_graphst'


def log(msg: str) -> None:
    print(f'[consensus] {msg}', flush=True)


def relabel_by_frequency(labels: np.ndarray) -> np.ndarray:
    """Relabel clusters by descending frequency (SACCELERATOR convention)."""
    labels = labels.astype(int)
    freq = pd.Series(labels).value_counts()
    rank_map = {cluster: rank + 1 for rank, cluster in enumerate(freq.index)}
    return np.array([rank_map[v] for v in labels], dtype=int)


def hungarian_align(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Align `pred` cluster ids to `ref` cluster ids (diceR relabel_class).

    Builds the contingency table table(pred, ref), finds the assignment of
    predicted clusters to reference clusters that maximizes the total
    co-occurrence on the diagonal (equivalent to minimizing the Frobenius
    distance to the identity, as in diceR's min_fnorm + clue::solve_LSAP),
    and remaps the predicted labels accordingly.
    """
    pred = pred.astype(int)
    ref = ref.astype(int)
    pred_ids = np.unique(pred)
    ref_ids = np.unique(ref)
    contingency = np.zeros((len(pred_ids), len(ref_ids)), dtype=np.int64)
    pred_pos = {c: i for i, c in enumerate(pred_ids)}
    ref_pos = {c: i for i, c in enumerate(ref_ids)}
    for p, r in zip(pred, ref):
        contingency[pred_pos[p], ref_pos[r]] += 1
    rows, cols = linear_sum_assignment(contingency, maximize=True)
    # pred cluster pred_ids[i] -> ref cluster ref_ids[cols[i]]
    remap = {pred_ids[i]: ref_ids[cols[i]] for i in range(len(rows))}
    # rectangular case (more pred clusters than ref): diceR would emit NA and
    # impute later; here fall back to the best-overlap ref cluster instead.
    for i in range(len(pred_ids)):
        if int(pred_ids[i]) not in remap:
            remap[int(pred_ids[i])] = int(ref_ids[int(np.argmax(contingency[i]))])
    return np.array([remap[v] for v in pred], dtype=int)


def lca_consensus(
    bc_matrix: np.ndarray,
    n_clusters: int,
    seed: int = 2023,
    n_rep: int = 5,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Latent class analysis consensus — pure-Python port of diceR:::LCA.

    diceR:::LCA (v2.2.0) runs poLCA::poLCA(cbind(col1, col2, ...) ~ 1,
    nclass = max(flat_E), nrep = 5, na.rm = FALSE, verbose = FALSE) on the
    (n_cells, n_bcs) matrix of integer BC labels and returns predclass. The
    caller Hungarian-aligns every BC to the first one first (diceR
    flatten_E(is.relabelled = FALSE) semantics), which the consensus drivers
    in this module and reformat_snakemake_domains.py already do.

    EM latent-class model with R latent classes: each cell has a latent class
    r with prior pi_r; given the class, its BC labels are conditionally
    independent with per-item outcome probabilities probs[r, j, k]. poLCA's
    loop per restart: E-step posterior from the current parameters, M-step
    (responsibility-weighted outcome frequencies + colMeans prior), then the
    log-likelihood is evaluated with the UPDATED parameters; convergence when
    the llik gain drops to tol (1e-10) or after maxiter (1000) iterations;
    n_rep (5) random restarts, best llik kept; predclass = argmax of the last
    E-step posterior. poLCA's error trap (NaN llik from an empty latent
    class) restarts with a fresh random init. Standard errors (calc.se) are
    skipped — they don't affect predclass.

    Deviation from diceR: R is passed explicitly (the per-timepoint k)
    instead of max(flat_E), so the label space stays exactly 0..R-1 and the
    downstream domain offsets / dashboard counts are unchanged.

    Returns (labels, best_llik): labels in 0..R-1 (poLCA predclass - 1) and
    the best restart's final log-likelihood.
    """
    rng = np.random.default_rng(seed)
    n_cells = bc_matrix.shape[0]
    y = bc_matrix.astype(int)

    # poLCA drops manifest variables with a single outcome category (ALERT).
    keep = [j for j in range(y.shape[1]) if y[:, j].min() != y[:, j].max()]
    if not keep or n_clusters <= 1:
        return np.zeros(n_cells, dtype=int), 0.0
    y0 = y[:, keep].astype(int)
    # poLCA requires categories starting at 1; normalize each column to 0..K-1
    # (callers pass 1-based domain_local or 0-based labels).
    y0 = y0 - y0.min(axis=0)
    n_bcs = len(keep)
    K = [int(y0[:, j].max()) + 1 for j in range(n_bcs)]
    R = n_clusters
    tiny = np.finfo(float).tiny

    def e_step_joint(probs: list[np.ndarray], log_prior: np.ndarray) -> np.ndarray:
        joint = np.tile(log_prior, (n_cells, 1))
        for j in range(n_bcs):
            joint += np.log(np.clip(probs[j], tiny, None))[:, y0[:, j]].T
        return joint

    best_llik = -np.inf
    best_labels: np.ndarray | None = None
    for _rep in range(n_rep):
        for _attempt in range(20):
            # Random init: uniform-normalized outcome probabilities per item,
            # uniform prior (poLCA b=0 -> updatePrior gives 1/R).
            probs = [rng.random((R, K[j])) for j in range(n_bcs)]
            for j in range(n_bcs):
                probs[j] /= probs[j].sum(axis=1, keepdims=True)
            prior = np.full(R, 1.0 / R)
            prev_llik = -np.inf
            posterior: np.ndarray | None = None
            llik = -np.inf
            failed = False
            for _iter in range(1, max_iter + 1):
                joint = e_step_joint(probs, np.log(prior))
                posterior = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
                denom = posterior.sum(axis=0)
                if not np.isfinite(denom).all() or (denom <= 0).any():
                    failed = True  # empty latent class -> poLCA error trap
                    break
                new_probs = []
                for j in range(n_bcs):
                    counts = np.zeros((K[j], R))
                    for r in range(R):
                        counts[:, r] = np.bincount(
                            y0[:, j], weights=posterior[:, r], minlength=K[j]
                        )
                    new_probs.append((counts / denom[None, :]).T)
                new_prior = denom / n_cells
                # poLCA evaluates the llik with the UPDATED parameters.
                llik = float(
                    logsumexp(e_step_joint(new_probs, np.log(new_prior)), axis=1).sum()
                )
                dll = llik - prev_llik
                if np.isnan(dll):
                    failed = True  # poLCA errors on is.na(dll); +Inf on iter 1 is fine
                    break
                if dll <= tol:
                    break
                prev_llik = llik
                probs, prior = new_probs, new_prior
            if failed or posterior is None:
                continue  # fresh random init (poLCA error trap)
            if llik > best_llik:
                best_llik = llik
                best_labels = np.argmax(posterior, axis=1)
            break
    if best_labels is None:
        raise RuntimeError('LCA consensus failed: every restart errored (empty latent class)')
    return best_labels, best_llik


def load_bc_csv(path: Path, column: str) -> pd.Series:
    df = pd.read_csv(path, index_col='cell_id')
    if column not in df.columns:
        raise ValueError(f'{path}: column {column!r} not found (has {list(df.columns)})')
    return df[column].astype(int)


def resolve_bc_path(name: str, out_dir: Path, prefix: str, suffix: str, k: int | None = None) -> tuple[Path, str]:
    if name in BC_PRESETS:
        pattern, column = BC_PRESETS[name]
        return out_dir / pattern.format(prefix=prefix, suffix=suffix, k=k), column
    path = Path(name)
    if not path.is_absolute():
        path = out_dir / path
    return path, 'domain_local'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='oneslice h5ad (for obs annotation/time)')
    parser.add_argument('--out-dir', required=True, help='pipeline output directory')
    parser.add_argument('--prefix', required=True, help='filename prefix (e.g. mosta)')
    parser.add_argument('--suffix', default='_oneslice', help='data suffix (default _oneslice)')
    parser.add_argument(
        '--bcs', default=DEFAULT_BCS,
        help='comma-separated base clusterings: preset names ('
             + ','.join(BC_PRESETS) + ') or CSV paths (default ' + DEFAULT_BCS + ')',
    )
    parser.add_argument(
        '--n-clusters', type=int, default=None,
        help='number of latent classes R for the LCA consensus (default: number '
             "of cell types in obs annotation, excluding 'Unknown')",
    )
    parser.add_argument('--seed', type=int, default=2023, help='LCA seed (default 2023)')
    parser.add_argument(
        '--n-init', type=int, default=5,
        help='LCA random restarts (default 5, diceR nrep)',
    )
    parser.add_argument(
        '--output', default=None,
        help='output CSV (default {out_dir}/{prefix}_consensus_domains_per_timepoint{suffix}.csv)',
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_csv = Path(args.output) if args.output else (
        out_dir / f'{args.prefix}_consensus_domains_per_timepoint{args.suffix}.csv'
    )

    # ---- load the oneslice h5ad for annotation / time -----------------------
    import anndata as ad

    log(f'loading {args.input}')
    adata = ad.read_h5ad(args.input)
    obs = adata.obs.copy()
    adata.file.close()

    annotations = obs['annotation'].astype(str)
    cell_types = sorted(annotations.unique())
    cell_types_no_unknown = [c for c in cell_types if c != 'Unknown']
    n_clusters = args.n_clusters if args.n_clusters is not None else len(cell_types_no_unknown)
    log(f'cell types: {len(cell_types)} total, {len(cell_types_no_unknown)} excluding Unknown '
        f'-> k = {n_clusters}')

    # ---- load the base clusterings -----------------------------------------
    bc_names = [b.strip() for b in args.bcs.split(',') if b.strip()]
    bc_series: dict[str, pd.Series] = {}
    for name in bc_names:
        path, column = resolve_bc_path(name, out_dir, args.prefix, args.suffix, k=n_clusters)
        if not path.exists():
            log(f'WARNING: BC not found, skipping: {path}')
            continue
        bc_series[name] = load_bc_csv(path, column)
        log(f'  BC {name}: {len(bc_series[name])} cells, '
            f'{bc_series[name].nunique()} clusters ({path.name})')
    if not bc_series:
        raise SystemExit('no base clustering found — nothing to do')

    index = bc_series[next(iter(bc_series))].index
    for name, series in bc_series.items():
        if not series.index.equals(index):
            raise SystemExit(f'BC {name}: cell_id index differs from the first BC')

    # ---- per-timepoint k-modes consensus ------------------------------------
    times = obs.loc[index, 'time']
    batch = obs.loc[index, 'Batch'].astype(str)
    annotation = annotations.reindex(index)

    domain = pd.Series(index=index, dtype=float)
    domain_local = pd.Series(index=index, dtype=float)
    offset = 0
    for t in sorted(times.unique()):
        mask = (times == t).to_numpy()
        sub_index = index[mask]
        if len(sub_index) == 0:
            continue
        matrix = np.column_stack([
            bc_series[name].loc[sub_index].to_numpy() for name in bc_series
        ])
        matrix = np.column_stack([
            relabel_by_frequency(matrix[:, j]) for j in range(matrix.shape[1])
        ])
        # diceR flatten_E(is.relabelled = FALSE): Hungarian-align every BC
        # (except the first) to the first BC on the co-occurrence table, so
        # cluster ids mean the same thing across base clusterings.
        for j in range(1, matrix.shape[1]):
            matrix[:, j] = hungarian_align(matrix[:, j], matrix[:, 0])
        labels, llik = lca_consensus(matrix, n_clusters, seed=args.seed, n_rep=args.n_init)
        log(f'  timepoint {t}: {mask.sum()} cells, k={n_clusters}, llik={llik:.2f}')
        domain.loc[sub_index] = labels + offset
        domain_local.loc[sub_index] = labels + 1
        offset += n_clusters

    out = pd.DataFrame({
        'cell_id': index,
        'domain': domain.astype(int),
        'domain_local': domain_local.astype(int),
        'time': times.loc[index].to_numpy(),
        'Batch': batch.loc[index].to_numpy(),
        'annotation': annotation.to_numpy(),
    })
    out.to_csv(out_csv, index=False)
    log(f'wrote {out_csv} ({len(out)} cells, {offset} domains)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
