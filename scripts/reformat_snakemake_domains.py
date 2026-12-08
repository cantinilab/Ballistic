#!/usr/bin/env python
"""Re-format SACCELERATOR Snakemake outputs into the pipeline's CSV schema.

Run this AFTER `snakemake -s 03_methods.smk --use-conda` has produced
{work_dir}/sample_tN/{Method}/{config}/cluster_{k}/domains.tsv for each
timepoint. It reads the labels from the Snakemake tree and re-formats them
into the pipeline's CSV schema:

1. read every method's domains.tsv per timepoint (Snakemake layout:
   {sample}/{method}/{config_name}/cluster_{k_t}/domains.tsv, where k_t is
   the per-timepoint cluster count from samples.tsv — or a single k for all
   timepoints when --n-clusters is given);
2. write the per-method per-timepoint CSVs
   {prefix}_saccelerator_{method}_per_timepoint{suffix}.csv
   (cell_id, time, domain_local, Batch, annotation) — the same schema as the
   other per-method CSVs;
3. run the SACCELERATOR consensus recipe (relabel by frequency -> Hungarian
   align -> latent class analysis, as in scripts/run_consensus_domains.py)
   over the method outputs and write
   {prefix}_saccelerator_domains_per_timepoint{suffix}.csv
   — the file the dashboard consumes as the 'saccelerator' method;
4. compute the cross-method entropy (CME, port of SACCELERATOR's
   Cross_method_entropy.r) over the same base clusterings and write
   {prefix}_cme_per_timepoint{suffix}.csv (cell_id, entropy, time).

Cell metadata (Batch, annotation) is read from the exported
qc/observations.tsv in each sample dir, so the source h5ad is not needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

# Snakemake method dir names (path_config.yaml keys) -> runner keys used in
# the pipeline. Method dirs missing from this map are silently skipped by
# find_domains, so every wired method MUST have an entry here: the map drives
# the per-method CSV filenames and consensus base-clustering names.
SNAKEMAKE_TO_KEY = {
    'GraphST': 'graphst',
    'SEDR': 'sedr',
    'spaGCN': 'spagcn',
}


def log(msg: str) -> None:
    print(f'[saccelerator-reformat] {msg}', flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--work-dir', required=True,
        help='SACCELERATOR work dir containing sample_tN/ dirs (the same '
             '--work-dir the runner exported, now filled by snakemake)',
    )
    parser.add_argument('--output', required=True, help='output consensus CSV')
    parser.add_argument('--out-dir', required=True, help='pipeline output directory (for per-method CSVs)')
    parser.add_argument('--prefix', default='artista', help='filename prefix for per-method CSVs')
    parser.add_argument('--suffix', default='_oneslice', help='data suffix for per-method CSVs')
    parser.add_argument(
        '--methods', default=None,
        help='comma-separated Snakemake method dir names to collect '
             '(default: every method dir found in the sample dirs)',
    )
    parser.add_argument('--config-name', default='config_default',
                        help='config dir name under each method (default: config_default)')
    parser.add_argument(
        '--method-configs', default=None,
        help='comma-separated method=config-name pairs, overriding --config-name '
             'for selected methods',
    )
    parser.add_argument(
        '--n-clusters', type=int, default=None,
        help='override k for ALL timepoints (default: per-timepoint k read '
             'from samples.tsv in the work dir, as written by the export '
             'script / upstream get_ncluster())',
    )
    parser.add_argument(
        '--consensus-bcs', default=None,
        help='comma-separated method keys to use as consensus base clusterings '
             '(default: all successfully completed methods)',
    )
    parser.add_argument('--consensus-seed', type=int, default=2023)
    parser.add_argument('--consensus-n-init', type=int, default=5)
    return parser.parse_args()


def read_samples_tsv(work_dir: Path, n_clusters_override: int | None) -> dict[str, int]:
    """Return {timepoint: k} for every sample dir in the work dir.

    With an override, every timepoint gets the same k.  Otherwise k is read
    from samples.tsv exactly like the upstream workflow does (get_ncluster in
    shared/functions.py: sep='\\t', index_col=0, mean over the rows matching
    the sample directory).
    """
    import pandas as pd

    sample_dirs = sorted(
        (d for d in work_dir.iterdir() if d.is_dir() and d.name.startswith('sample_t')),
        key=lambda d: float(d.name[len('sample_t'):]),
    )
    if not sample_dirs:
        raise SystemExit(f'no sample_tN dirs under {work_dir}')

    if n_clusters_override is not None:
        return {d.name[len('sample_t'):]: n_clusters_override for d in sample_dirs}

    samples_path = work_dir / 'samples.tsv'
    if not samples_path.exists():
        raise SystemExit(
            f'{samples_path} not found — re-run scripts/export_saccelerator_samples.py '
            f'(or pass --n-clusters to force a single k for all timepoints)'
        )
    df = pd.read_csv(samples_path, sep='\t', index_col=0)
    ks: dict[str, int] = {}
    for sample_dir in sample_dirs:
        matched = df[df['directory'] == sample_dir.name]
        if matched.empty:
            raise SystemExit(f'{samples_path}: no row for sample {sample_dir.name}')
        ks[sample_dir.name[len('sample_t'):]] = int(matched['n_clusters'].mean())
    return ks


def find_domains(
    work_dir: Path,
    config_name: str,
    ks: dict[str, int],
    methods: list[str] | None,
    method_configs: dict[str, str] | None = None,
) -> dict[str, dict[str, Path]]:
    """Return {method_key: {timepoint: domains.tsv}} found in the Snakemake tree."""
    import pandas as pd

    sample_dirs = sorted(
        (d for d in work_dir.iterdir() if d.is_dir() and d.name.startswith('sample_t')),
        key=lambda d: float(d.name[len('sample_t'):]),
    )
    if not sample_dirs:
        raise SystemExit(f'no sample_tN dirs under {work_dir}')

    found: dict[str, dict[str, Path]] = {}
    for sample_dir in sample_dirs:
        timepoint = sample_dir.name[len('sample_t'):]
        k_t = ks[timepoint]
        for method_dir in sorted(p for p in sample_dir.iterdir() if p.is_dir()):
            key = SNAKEMAKE_TO_KEY.get(method_dir.name)
            if key is None:
                continue
            if methods and method_dir.name not in methods:
                continue
            selected_config = (method_configs or {}).get(method_dir.name, config_name)
            label_file = method_dir / selected_config / f'cluster_{k_t}' / 'domains.tsv'
            if not label_file.exists():
                log(f'  [{key} t={timepoint}] missing {label_file.relative_to(work_dir)} — skipped')
                continue
            df = pd.read_csv(label_file, sep='\t', index_col=0)
            log(f'  [{key} t={timepoint}] {df["label"].nunique()} clusters, {len(df)} cells')
            found.setdefault(key, {})[timepoint] = label_file
    return found


def write_method_csvs(
    method_domains: dict[str, dict[str, Path]],
    obs_info: dict[str, 'pd.DataFrame'],
    args: argparse.Namespace,
) -> dict[str, 'pd.Series']:
    """Write one per-timepoint CSV per method (same schema as the other per-method CSVs)."""
    import numpy as np
    import pandas as pd

    series: dict[str, pd.Series] = {}
    for method, domains in method_domains.items():
        frames = []
        for timepoint in sorted(domains, key=float):
            df = pd.read_csv(domains[timepoint], sep='\t', index_col=0)
            labels = df['label'].astype(int).to_numpy()
            # relabel to 1..n by descending frequency (pipeline convention)
            freq = pd.Series(labels).value_counts()
            rank_map = {c: i + 1 for i, c in enumerate(freq.index)}
            domain_local = np.array([rank_map[v] for v in labels], dtype=int)
            info = obs_info[timepoint].loc[df.index]
            frames.append(pd.DataFrame({
                'cell_id': df.index.astype(str),
                'time': float(timepoint),
                'domain_local': domain_local,
                'Batch': info['Batch'].astype(str).to_numpy(),
                'annotation': info['annotation'].astype(str).to_numpy(),
            }))
        if not frames:
            continue
        out = pd.concat(frames, ignore_index=True)
        out_csv = Path(args.out_dir) / f'{args.prefix}_saccelerator_{method}_per_timepoint{args.suffix}.csv'
        out.to_csv(out_csv, index=False)
        log(f'  {method}: wrote {out_csv.name} ({len(out)} cells)')
        s = pd.Series(out['domain_local'].to_numpy(), index=pd.Index(out['cell_id'].to_numpy(), name='cell_id'))
        series[method] = s
    return series


def cross_method_entropy(
    bc_matrix: np.ndarray,
    align_cumulative: bool = True,
) -> np.ndarray:
    """Cross-method entropy (CME) per cell — Python port of SACCELERATOR's
    Cross_method_entropy.r.

    For each base clustering (column) taken as reference, every other column is
    Hungarian-aligned to it (maximize co-occurrence, as in diceR's
    relabel_class / clue::solve_LSAP), then the per-cell frequency of the
    aligned labels is computed over the reference's levels and the Shannon
    entropy H = -sum p log p (natural log, nats) is taken over the positive
    entries. The CME of a cell is the mean entropy over all references.

    align_cumulative=True replicates the R script's quirk of re-assigning the
    working matrix inside the reference loop, so alignments accumulate across
    references (column c2 is aligned to a matrix already aligned to c1).
    Entropy is invariant to label permutation, but the accumulated
    re-alignment slightly changes the co-occurrence structure; keep the quirk
    for comparability with the R outputs.
    """
    from scipy.optimize import linear_sum_assignment

    import numpy as np

    matrix = np.asarray(bc_matrix, dtype=int)
    n_cells, n_bcs = matrix.shape
    if n_bcs < 2:
        raise ValueError('cross-method entropy needs at least two base clusterings')
    entropies = np.zeros(n_cells, dtype=np.float64)
    for ref in range(n_bcs):
        working = matrix.copy()
        ref_labels = working[:, ref]
        ref_ids = np.unique(ref_labels)
        for col in range(n_bcs):
            if col == ref:
                continue
            col_labels = working[:, col]
            col_ids = np.unique(col_labels)
            if len(col_ids) != len(ref_ids):
                # R: "not modifying" — columns with a different number of
                # levels are left untouched.
                continue
            contingency = np.zeros((len(col_ids), len(ref_ids)), dtype=np.int64)
            col_pos = {c: i for i, c in enumerate(col_ids)}
            ref_pos = {c: i for i, c in enumerate(ref_ids)}
            for c, r in zip(col_labels, ref_labels):
                contingency[col_pos[c], ref_pos[r]] += 1
            rows, cols = linear_sum_assignment(contingency, maximize=True)
            remap = {col_ids[i]: ref_ids[cols[i]] for i in range(len(rows))}
            aligned = np.array([remap.get(v, v) for v in col_labels], dtype=int)
            working[:, col] = aligned
            if align_cumulative:
                col_labels = aligned
        # per-cell frequency over the reference's levels
        counts = np.zeros((n_cells, len(ref_ids)), dtype=np.float64)
        ref_pos = {c: i for i, c in enumerate(ref_ids)}
        for col in range(n_bcs):
            if col == ref:
                continue
            for i, c in enumerate(working[:, col]):
                if c in ref_pos:
                    counts[i, ref_pos[c]] += 1
        totals = counts.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            p = np.where(totals[:, None] > 0, counts / np.maximum(totals, 1)[:, None], 0.0)
            cell_entropy = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
        entropies += np.where(totals > 0, cell_entropy, 0.0)
    n_refs = n_bcs  # R: rowMeans over all references (including itself)
    return entropies / n_refs


def write_cme_csv(
    method_series: dict[str, 'pd.Series'],
    obs_all: 'pd.DataFrame',
    ks: dict[str, int],
    args: argparse.Namespace,
) -> None:
    """Compute the cross-method entropy per cell and write
    {prefix}_cme_per_timepoint{suffix}.csv (cell_id, entropy, time)."""
    import numpy as np
    import pandas as pd

    from run_consensus_domains import relabel_by_frequency

    names = list(method_series)
    if len(names) < 3:
        log(f'  WARNING: CME computed from only {len(names)} method(s) '
            f'({", ".join(names)}); with fewer than 3 base clusterings the '
            f'cross-method entropy is identically 0 for every cell and the '
            f'entropy-aware transitions fall back to uniform sampling. '
            f'Check that every requested method produced its domains.tsv '
            f'(see the per-method logs above).')
    index = method_series[names[0]].index
    for name in names:
        if not method_series[name].index.equals(index):
            raise SystemExit(f'BC {name}: cell_id index differs from the first BC')
    entropies = pd.Series(np.nan, index=index, dtype=float)
    for t in sorted(ks, key=float):
        sub_index = obs_all.index[obs_all['time'] == float(t)]
        if len(sub_index) == 0:
            continue
        matrix = np.column_stack([
            method_series[name].loc[sub_index].to_numpy() for name in names
        ])
        matrix = np.column_stack([
            relabel_by_frequency(matrix[:, j]) for j in range(matrix.shape[1])
        ])
        entropies.loc[sub_index] = cross_method_entropy(matrix)
    out = pd.DataFrame({
        'cell_id': index,
        'entropy': entropies.to_numpy(),
        'time': obs_all.loc[index, 'time'].to_numpy(),
    })
    out_csv = Path(args.out_dir) / f'{args.prefix}_cme_per_timepoint{args.suffix}.csv'
    out.to_csv(out_csv, index=False)
    log(f'  cme: wrote {out_csv.name} ({len(out)} cells, mean entropy '
        f'{float(np.nanmean(entropies)):.3f} nats)')


def main() -> None:
    args = parse_args()
    import numpy as np
    import pandas as pd

    work_dir = Path(args.work_dir).resolve()
    methods_requested = (
        [m.strip() for m in args.methods.split(',') if m.strip()]
        if args.methods else None
    )
    method_configs: dict[str, str] = {}
    if args.method_configs:
        for item in args.method_configs.split(','):
            method, separator, config_name = item.partition('=')
            if not separator or not method or not config_name:
                raise SystemExit(
                    '--method-configs entries must have the form method=config-name'
                )
            method_configs[method] = config_name

    # ---- step 1: collect domains.tsv from the Snakemake tree ------------------
    ks = read_samples_tsv(work_dir, args.n_clusters)
    log('k per timepoint: ' + ', '.join(f't{t}=k{k}' for t, k in sorted(ks.items(), key=lambda kv: float(kv[0]))))
    method_domains = find_domains(
        work_dir, args.config_name, ks, methods_requested, method_configs,
    )
    if not method_domains:
        raise SystemExit(f'no domains.tsv found under {work_dir} '
                         f'(config={args.config_name}, k per timepoint: {ks})')

    # obs metadata per timepoint from the exported qc/observations.tsv
    obs_info: dict[str, pd.DataFrame] = {}
    for sample_dir in sorted(work_dir.glob('sample_t*'), key=lambda d: float(d.name[8:])):
        timepoint = sample_dir.name[len('sample_t'):]
        obs = pd.read_csv(sample_dir / 'qc' / 'observations.tsv', sep='\t', index_col=0)
        obs_info[timepoint] = obs[['Batch', 'annotation']]
    log(f'obs metadata: {len(obs_info)} timepoints')

    # ---- step 2: per-method CSVs ----------------------------------------------
    method_series = write_method_csvs(method_domains, obs_info, args)
    if not method_series:
        raise SystemExit('no method produced a complete set of timepoints')

    # ---- step 3: consensus over the method outputs -----------------------------
    from run_consensus_domains import lca_consensus, hungarian_align, relabel_by_frequency

    bc_names = (
        [b.strip() for b in args.consensus_bcs.split(',') if b.strip()]
        if args.consensus_bcs else list(method_series)
    )
    bc_names = [b for b in bc_names if b in method_series]
    if not bc_names:
        raise SystemExit('no base clustering available for the consensus')

    index = method_series[bc_names[0]].index
    for name in bc_names:
        if not method_series[name].index.equals(index):
            raise SystemExit(f'BC {name}: cell_id index differs from the first BC')

    obs_all = pd.concat(
        [obs_info[t].assign(time=float(t), cell_id=obs_info[t].index.astype(str)) for t in obs_info],
    ).set_index('cell_id')

    domain = pd.Series(index=index, dtype=float)
    domain_local = pd.Series(index=index, dtype=float)
    offset = 0
    for t in sorted(ks, key=float):
        sub_index = obs_all.index[obs_all['time'] == float(t)]
        if len(sub_index) == 0:
            continue
        k_t = ks[t]
        matrix = np.column_stack([
            method_series[name].loc[sub_index].to_numpy() for name in bc_names
        ])
        matrix = np.column_stack([
            relabel_by_frequency(matrix[:, j]) for j in range(matrix.shape[1])
        ])
        for j in range(1, matrix.shape[1]):
            matrix[:, j] = hungarian_align(matrix[:, j], matrix[:, 0])
        labels, llik = lca_consensus(
            matrix, k_t, seed=args.consensus_seed, n_rep=args.consensus_n_init,
        )
        log(f'  consensus t={t}: {len(sub_index)} cells, k={k_t}, llik={llik:.2f}')
        domain.loc[sub_index] = labels + offset
        domain_local.loc[sub_index] = labels + 1
        offset += k_t

    info = obs_all.loc[index]
    out = pd.DataFrame({
        'cell_id': index,
        'domain': domain.astype(int).to_numpy(),
        'domain_local': domain_local.astype(int).to_numpy(),
        'time': info['time'].to_numpy(),
        'Batch': info['Batch'].astype(str).to_numpy(),
        'annotation': info['annotation'].astype(str).to_numpy(),
    })
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    log(f'wrote {out_path} ({len(out)} cells, {offset} domains, methods={bc_names})')

    # ---- step 4: cross-method entropy (CME) over the same base clusterings ---
    write_cme_csv(method_series, obs_all, ks, args)


if __name__ == '__main__':
    main()
