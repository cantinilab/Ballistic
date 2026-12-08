#!/usr/bin/env python
"""Export a processed h5ad into SACCELERATOR Snakemake-format sample dirs.

Writes the layout expected by SACCELERATOR/workflows/03_methods.smk:

    {work_dir}/{dataset_name}/experiment.json          (dataset level)
    {work_dir}/{dataset_name}/samples.tsv             (per-sample n_clusters)
    {work_dir}/{dataset_name}/sample_t{t}/experiment.json
    {work_dir}/{dataset_name}/sample_t{t}/qc/observations.tsv
    {work_dir}/{dataset_name}/sample_t{t}/qc/features.tsv
    {work_dir}/{dataset_name}/sample_t{t}/qc/coordinates.tsv
    {work_dir}/{dataset_name}/sample_t{t}/qc/counts.mtx

The dataset-level experiment.json is required by get_technology() in
03_methods.smk; the per-sample one is written for completeness.  samples.tsv
holds the per-slice cluster count (number of cell types in that slice's
annotation, excluding 'Unknown'), which the workflow reads via get_ncluster()
when the dataset is not listed under n_clusters in excute_config.yaml.
If every sample dir already has qc/counts.mtx and the dataset experiment.json
exists, the export is skipped only when export_metadata.json matches the input
and export format. Legacy exports without metadata are regenerated once.
samples.tsv is still (re)written from the exported observations.

Usage
-----
    conda run -n ballistic_env python scripts/export_saccelerator_samples.py \
        --input out_dir/artista_processed_subsampled_oneslice.h5ad \
        --work-dir out_dir/saccelerator_work \
        --dataset-name artista
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


EXPORT_FORMAT_VERSION = 1


def log(msg: str) -> None:
    print(f'[export] {msg}', flush=True)


def die(msg: str) -> None:
    raise SystemExit(f'[export] ERROR: {msg}')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--input', required=True, help='processed h5ad (layers["count"], obsm["spatial"], obs["time"/"annotation"])')
    parser.add_argument('--work-dir', required=True, help='SACCELERATOR work dir; the dataset is created inside it')
    parser.add_argument('--dataset-name', required=True, help='dataset directory name (lowercase, e.g. artista)')
    parser.add_argument('--technology', default='Stereo-seq', help='technology string for experiment.json (default Stereo-seq)')
    parser.add_argument('--overwrite', action='store_true', help='re-export even if the sample dirs already exist')
    return parser.parse_args(argv)


def rescale_if_collapsed(coords: 'np.ndarray', timepoint: str) -> 'np.ndarray':
    """Rescale sub-unit coordinates that would collapse under integer casting.

    SACCELERATOR's MED() quantizes coordinates with `.astype('int64')` (truncation
    toward zero).  Coordinates spanning less than ~1 unit per axis therefore
    collapse onto a handful of integer grid points: every cell at the same
    grid point shares the same spatial neighbors, so the morphological
    diversity of expression becomes constant, all pairwise EMDs are zero,
    and the method crashes downstream on empty neighbor distances.  When the
    integer projection loses most unique positions, rescale uniformly so the
    largest axis span is >= 1000 units (a typical physical-unit scale), which
    preserves the geometry while keeping every cell on a distinct grid point.
    """
    import numpy as np

    coords = np.asarray(coords, dtype=np.float64)
    n_unique_float = len(np.unique(coords, axis=0))
    n_unique_int = len(np.unique(coords.astype('int64'), axis=0))
    if n_unique_int >= max(1, int(0.5 * n_unique_float)):
        # No meaningful collapse (e.g. physical-unit coordinates): keep as is.
        return coords

    span = coords.max(axis=0) - coords.min(axis=0)
    max_span = float(span.max())
    if max_span <= 0:
        return coords  # degenerate (all identical); nothing to rescale
    scale = 1000.0 / max_span
    rescaled = coords * scale
    log(
        f'  WARNING t={timepoint}: integer casting would collapse '
        f'{n_unique_float} unique positions onto {n_unique_int} integer '
        f'grid points (max axis span {max_span:.3g}). Rescaled x{scale:.3g} '
        f'so the max span is 1000 units.'
    )
    return rescaled


def export_timepoints(args: argparse.Namespace, dataset_dir: Path) -> dict[str, Path]:
    """Write SACCELERATOR-format sample dirs; returns {timepoint: sample_dir}."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy.io import mmwrite

    log(f'loading {args.input}')
    source = ad.read_h5ad(args.input, backed='r')
    if 'count' not in source.layers:
        source.file.close()
        raise KeyError('Input AnnData must contain raw counts in layers["count"].')
    if 'spatial' not in source.obsm:
        source.file.close()
        raise KeyError('Input AnnData must contain coordinates in obsm["spatial"].')
    for col in ('time', 'annotation'):
        if col not in source.obs:
            source.file.close()
            raise KeyError(f'Input AnnData is missing obs[{col!r}].')

    times = np.asarray(source.obs['time'])
    sample_dirs: dict[str, Path] = {}
    try:
        for timepoint in np.sort(np.unique(times)):
            mask = times == timepoint
            sample_dir = dataset_dir / f'sample_t{timepoint}'
            qc_dir = sample_dir / 'qc'
            qc_dir.mkdir(parents=True, exist_ok=True)

            obs = source.obs.iloc[np.flatnonzero(mask)].copy()
            obs.index.name = ''
            obs.to_csv(qc_dir / 'observations.tsv', sep='\t')

            var = source.var.copy()
            var.index.name = ''
            var.to_csv(qc_dir / 'features.tsv', sep='\t')

            coords = np.asarray(source.obsm['spatial'])[mask]
            coords = rescale_if_collapsed(coords, str(timepoint))
            coords = pd.DataFrame(coords, index=obs.index)
            coords.to_csv(qc_dir / 'coordinates.tsv', sep='\t')

            # SACCELERATOR's get_anndata() does adata.X = mmread(...) with no
            # transpose, so counts.mtx must be cells x genes.
            counts = source.layers['count'][mask].tocsr()
            mmwrite(qc_dir / 'counts.mtx', counts)

            (sample_dir / 'experiment.json').write_text(
                json.dumps({'technology': args.technology})
            )
            sample_dirs[str(timepoint)] = sample_dir
            log(f'  exported t={timepoint}: {mask.sum()} cells -> {sample_dir}')
    finally:
        source.file.close()
    return sample_dirs


def count_cell_types_per_slice(observations_path: Path) -> int:
    """Number of cell types in one slice's observations.tsv, excluding 'Unknown'."""
    import pandas as pd

    obs = pd.read_csv(observations_path, sep='\t', index_col=0)
    cell_types = set(obs['annotation'].astype(str)) - {'Unknown'}
    if not cell_types:
        die(f"no cell types other than 'Unknown' in {observations_path}")
    return len(cell_types)


def write_samples_tsv(dataset_dir: Path, sample_dirs: list[Path]) -> Path:
    """Write samples.tsv (directory, n_clusters) for the upstream workflow.

    Mirrors the upstream convention (SACCELERATOR/templates/data.py):
    get_ncluster() reads it with sep='\\t', index_col=0 and takes the mean of
    the n_clusters rows matching the sample directory.
    """
    import pandas as pd

    rows = []
    for sample_dir in sorted(sample_dirs, key=lambda d: float(d.name[len('sample_t'):])):
        n_clusters = count_cell_types_per_slice(sample_dir / 'qc' / 'observations.tsv')
        rows.append({'directory': sample_dir.name, 'n_clusters': n_clusters})
    samples_path = dataset_dir / 'samples.tsv'
    pd.DataFrame(rows).to_csv(samples_path, sep='\t', index_label='')
    log(f'wrote {samples_path}: ' + ', '.join(
        f'{r["directory"]}=k{r["n_clusters"]}' for r in rows
    ))
    return samples_path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    input_h5ad = Path(args.input).resolve()
    if not input_h5ad.exists():
        die(f'input h5ad not found: {input_h5ad}')
    work_dir = Path(args.work_dir).resolve()
    dataset_dir = work_dir / args.dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    sample_dirs = sorted(dataset_dir.glob('sample_t*'))
    complete = all((d / 'qc' / 'counts.mtx').exists() for d in sample_dirs)
    source_stat = input_h5ad.stat()
    export_metadata = {
        'format_version': EXPORT_FORMAT_VERSION,
        'input': str(input_h5ad),
        'input_size': source_stat.st_size,
        'input_mtime_ns': source_stat.st_mtime_ns,
        'technology': args.technology,
    }
    metadata_path = dataset_dir / 'export_metadata.json'
    metadata_is_current = (
        metadata_path.exists()
        and json.loads(metadata_path.read_text()) == export_metadata
    )
    if (
        complete
        and (dataset_dir / 'experiment.json').exists()
        and metadata_is_current
        and not args.overwrite
    ):
        log(f'already exported, skipping: {dataset_dir}')
    else:
        sample_dirs = sorted(export_timepoints(args, dataset_dir).values())
        metadata_path.write_text(json.dumps(export_metadata, indent=2) + '\n')

    if not sample_dirs:
        die(f'no sample_t* dirs found in {dataset_dir} — run the export first')

    write_samples_tsv(dataset_dir, sample_dirs)

    (dataset_dir / 'experiment.json').write_text(
        json.dumps({'technology': args.technology})
    )
    log(f'dataset dir: {dataset_dir} ({len(sample_dirs)} samples)')


if __name__ == '__main__':
    try:
        main()
    except KeyError as exc:
        die(str(exc))
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        die(f'{type(exc).__name__}: {exc}')
