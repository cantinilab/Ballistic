#!/usr/bin/env python
"""One-command pipeline: train STORIES + SACCELERATOR spatial domains, prepare
the dashboard data and launch the dashboards, all inside a single output
directory.

The pipeline implements the full workflow in one command:

* oneslice preprocessing (drop batches, subsample, spatial npz)
* STORIES training + predictions (one run per quad weight)
* SACCELERATOR domains (Snakemake)          -> SACCELERATOR/workflows/03_methods.smk
                                               + scripts/reformat_snakemake_domains.py
* dashboard data preparation                -> scripts/dashboard.py prepare
* dashboard                                 -> scripts/dashboard.py serve (8050)

Everything the dashboards need is written into --output-dir with the exact
filenames expected by scripts/dashboard.py, so the output directory plays the
role of the dashboard's DATA_DIR.  A `serve_dashboard.sh` script and a
`run_config.json` are written into the output directory so the dashboards can
be relaunched later without re-running the pipeline.

Usage
-----
    conda run --no-capture-output -n ballistic_env python scripts/run_pipeline.py \
        --input /path/to/mosta_processed_subsampled_oneslice.h5ad \
        --dataset-name MOSTA \
        --output-dir /path/to/pipeline_output \
        --quad-weights 1e-1 \
        --serve

    # later, relaunch the dashboards from the output directory:
    bash /path/to/pipeline_output/serve_dashboard.sh

Notes
-----
* The conda environment must contain the dependencies of
  ballistic_environment.yml (jax, anndata, dash, ...).
* If the STORIES training crashes with a cuDNN error, pass --cudnn-path
  pointing at a libcudnn.so.8 (e.g. from a separate conda env with cudnn 8.9).
* SACCELERATOR needs `layers['count']` (raw counts) in the input h5ad;
  STORIES needs `obsm['reduced_dimensions']` (or the legacy
  `obsm['X_pca_harmony']`).
* SACCELERATOR runs through the Snakemake workflow
  `SACCELERATOR/workflows/03_methods.smk` (the official path): it needs
  snakemake in a conda env (`--snakemake-env`, default `ballistic_env`) and
  creates the per-method conda envs on first run (do not interrupt while
  conda is solving).  The generated `excute_config.yaml` is written into
  `SACCELERATOR/workflows/` (the original is backed up to
  `excute_config.yaml.orig` and restored after the run).
* STORIES runs in the same conda environment as the rest of the pipeline
  (`--stories-env`, default `ballistic_env`); the vendored `stories_pkg/`
  source is added to `PYTHONPATH` for that subprocess; `--env` (default
  `ballistic_env`) is used for everything else.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(f'[pipeline] {msg}', flush=True)


def die(msg: str) -> None:
    raise SystemExit(f'[pipeline] ERROR: {msg}')


def run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    """Run a subprocess, echoing the command first."""
    log('$ ' + ' '.join(shlex.quote(c) for c in cmd))
    result = subprocess.run(cmd, env=env, cwd=str(cwd) if cwd else None)
    if result.returncode != 0:
        die(f'command failed with exit code {result.returncode}: {cmd[0]}')


def conda_python(env_name: str) -> list[str]:
    """Command prefix that runs python inside a conda env."""
    return ['conda', 'run', '--no-capture-output', '-n', env_name, 'python']


def parse_quad_weights(value: str) -> list[tuple[str, float]]:
    """Parse quadratic weights and assign unique, filesystem-safe version IDs."""
    parsed = []
    seen_versions = set()
    parts = value.split(',')
    if not parts or any(not part.strip() for part in parts):
        raise ValueError('provide one or more comma-separated weights')

    for part in parts:
        text = part.strip()
        try:
            weight = float(text)
        except ValueError as exc:
            raise ValueError(f'{text!r} is not a number') from exc
        if not math.isfinite(weight) or not 0 < weight < 1:
            raise ValueError(f'{text!r} must be finite and between 0 and 1')

        decimal_weight = Decimal(str(weight))
        decimal_parts = decimal_weight.as_tuple()
        digits = list(decimal_parts.digits)
        exponent = decimal_parts.exponent
        while digits[-1] == 0:
            digits.pop()
            exponent += 1
        if digits == [1]:
            version = f'quadE-{abs(exponent)}'
        else:
            scientific_exponent = len(digits) + exponent - 1
            mantissa = str(digits[0])
            if len(digits) > 1:
                mantissa += '.' + ''.join(str(digit) for digit in digits[1:])
            version = (
                f'quad{mantissa.replace(".", "p")}E{scientific_exponent}'
            )
        if version in seen_versions:
            raise ValueError(f'{text!r} duplicates another weight')
        seen_versions.add(version)
        parsed.append((version, weight))

    return parsed


def quadratic_weight_for_version(version: str) -> str | None:
    """Decode a version ID to the weight text used in dashboard labels."""
    if version.startswith('quadE-'):
        return f'1e-{version.removeprefix("quadE-")}'
    if version.startswith('quad') and 'E' in version:
        mantissa, exponent = version.removeprefix('quad').split('E', 1)
        if not mantissa or not exponent.lstrip('-').isdigit():
            return None
        return f'{mantissa.replace("p", ".")}e{exponent}'
    return None


def make_snakemake_compatible_workflow(workflows_dir: Path) -> Path:
    """Create a temporary copy fixing SACCELERATOR's callable passed to expand."""
    workflow_path = workflows_dir / '03_methods.smk'
    source = workflow_path.read_text()
    rule_marker = '# TODO move this into a new script\nrule get_combined_clusters:\n'
    invalid_expand = (
        '        expand(DATASET_DIR / "{{dataset}}/{{sample}}/{{method}}/'
        '{{config_file_name}}/cluster_{n_clusters}/domains.tsv",\n'
        '               n_clusters=lambda wildcards: '
        'config["n_clusters"][wildcards.dataset])'
    )
    if source.count(rule_marker) != 1 or source.count(invalid_expand) != 1:
        die(
            'unsupported SACCELERATOR workflows/03_methods.smk: expected the '
            'known get_combined_clusters expand expression; update the '
            'Ballistic compatibility patch for this SACCELERATOR version'
        )

    helper = '''def combined_cluster_inputs(wildcards):
    cluster_counts = config["n_clusters"].get(wildcards.dataset)
    if cluster_counts is None:
        cluster_counts = [
            get_ncluster(
                DATASET_DIR / wildcards.dataset / "samples.tsv",
                wildcards.sample,
            )
        ]
    pattern = DATASET_DIR / (
        "{{dataset}}/{{sample}}/{{method}}/{{config_file_name}}/"
        "cluster_{n_clusters}/domains.tsv"
    )
    return expand(pattern, n_clusters=cluster_counts)


'''
    source = source.replace(rule_marker, helper + rule_marker, 1)
    source = source.replace(invalid_expand, '        combined_cluster_inputs', 1)

    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        prefix='03_methods_ballistic_',
        suffix='.smk',
        dir=workflows_dir,
        delete=False,
    ) as patched_file:
        patched_file.write(source)
        return Path(patched_file.name)


def make_graphst_compatible_script(method_script: Path) -> Path:
    """Make a temporary GraphST copy that uses only a supported visible GPU."""
    source = method_script.read_text()
    device_line = (
        "device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')"
    )
    if source.count(device_line) != 1:
        die(
            'unsupported SACCELERATOR method/GraphST/method_GraphST.py: '
            'expected the known cuda:1 device selection; update the Ballistic '
            'GraphST compatibility patch for this SACCELERATOR version'
        )

    device_selection = '''def _ballistic_graphst_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")

    capability = torch.cuda.get_device_capability(0)
    native_arch = f"sm_{capability[0]}{capability[1]}"
    supported_arches = torch.cuda.get_arch_list()
    if not any(
        arch == native_arch or arch.startswith(native_arch)
        for arch in supported_arches
    ):
        print(
            f"GraphST: PyTorch has no native kernels for CUDA capability "
            f"sm_{capability[0]}{capability[1]}; using CPU.",
            flush=True,
        )
        return torch.device("cpu")
    return torch.device("cuda:0")


device = _ballistic_graphst_device()'''
    source = source.replace(device_line, device_selection, 1)

    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        prefix='method_GraphST_ballistic_',
        suffix='.py',
        dir=method_script.parent,
        delete=False,
    ) as patched_file:
        patched_file.write(source)
        patched_path = Path(patched_file.name)
    patched_path.chmod(0o755)
    return patched_path


def validate_input_h5ad(path: Path) -> None:
    """Fail early with a clear message if the input h5ad is missing keys."""
    import anndata as ad

    if not path.exists():
        die(f'input h5ad not found: {path}')
    log(f'validating input h5ad: {path}')
    adata = ad.read_h5ad(path, backed='r')
    problems = []
    if 'spatial' not in adata.obsm:
        problems.append("obsm['spatial'] (cell coordinates)")
    if 'reduced_dimensions' not in adata.obsm and 'X_pca_harmony' not in adata.obsm:
        problems.append("obsm['reduced_dimensions'] (STORIES omics features; "
                        "the legacy key obsm['X_pca_harmony'] is also accepted)")
    if 'time' not in adata.obs:
        problems.append("obs['time'] (numeric timepoint per cell)")
    if 'annotation' not in adata.obs:
        problems.append("obs['annotation'] (cell-type labels)")
    if 'Batch' not in adata.obs:
        problems.append("obs['Batch'] (batch labels)")
    if 'count' not in adata.layers:
        problems.append("layers['count'] (raw counts for SACCELERATOR)")
    if problems:
        die('input h5ad is missing required keys:\n  - ' + '\n  - '.join(problems))
    times = sorted(set(adata.obs['time'].to_numpy().tolist()))
    if len(times) < 2:
        die(f"obs['time'] must contain at least 2 distinct timepoints, got {times}")
    log(f'  ok: {adata.n_obs} cells, {adata.n_vars} genes, timepoints {times}')
    adata.file.close()


def count_cell_types_per_slice(path: Path) -> dict[str, int]:
    """Number of cell types per timepoint in obs annotation, excluding 'Unknown'.

    Returns {timepoint: k}; k is the SACCELERATOR consensus k for that slice
    (same rule as run_consensus_domains.py).
    """
    import anndata as ad

    adata = ad.read_h5ad(path, backed='r')
    obs = adata.obs
    counts: dict[str, int] = {}
    for timepoint, group in obs.groupby('time', observed=True):
        annotations = group['annotation'].astype(str)
        cell_types = set(annotations) - {'Unknown'}
        counts[str(timepoint)] = len(cell_types)
    adata.file.close()
    empty = [t for t, k in counts.items() if k == 0]
    if empty:
        die(f"no cell types other than 'Unknown' in obs['annotation'] for "
            f"timepoint(s): {', '.join(empty)}")
    return counts


def has_numeric_time_observations(path: Path) -> bool:
    """Return whether a prepared AnnData file has numeric time observations."""
    import anndata as ad

    adata = ad.read_h5ad(path, backed='r')
    try:
        return (
            'time' in adata.obs
            and adata.obs['time'].dtype.kind in 'biuf'
        )
    finally:
        adata.file.close()


def validate_spatial_npz(path: Path) -> None:
    import numpy as np

    orig = np.load(path, allow_pickle=True)
    for key in ('cell_ids', 'spatial', 'time'):
        if key not in orig:
            die(f"spatial npz {path} is missing key '{key}'")
    log(f'  ok: spatial npz has {len(orig["cell_ids"])} cells')


# ---------------------------------------------------------------------------
# stage 1 (optional): oneslice preprocessing
# ---------------------------------------------------------------------------

MAKE_ONESLICE_SCRIPT = r'''
"""Prepare the pipeline input dataset.

Optionally drops Batch values, then writes into the pipeline output directory:
  {prefix}_processed_subsampled{suffix}.h5ad
  {prefix}_spatial_original_subsampled{suffix}.npz  (cell_ids/spatial/time,
      aligned with the h5ad obs order — required by dashboard.build_master)
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

input_h5ad = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
SUFFIX = sys.argv[3]
drop = [b for b in sys.argv[4].split(',') if b]
spatial_npz = sys.argv[5] or None
PREFIX = sys.argv[6] if len(sys.argv) > 6 else 'mosta'

adata = ad.read_h5ad(input_h5ad)
try:
    time = pd.to_numeric(adata.obs['time'], errors='raise')
except (TypeError, ValueError) as exc:
    raise SystemExit("obs['time'] must contain numeric timepoints") from exc
if time.isna().any():
    raise SystemExit("obs['time'] must not contain missing timepoints")
adata.obs['time'] = time

if drop:
    mask = ~adata.obs['Batch'].astype(str).isin(drop).to_numpy()
    adata = adata[mask].copy()
    if isinstance(adata.obs['Batch'].dtype, pd.CategoricalDtype):
        adata.obs['Batch'] = adata.obs['Batch'].cat.remove_unused_categories()
    print(f'kept {adata.n_obs} cells after dropping batches {drop}')

dst = out_dir / f'{PREFIX}_processed_subsampled{SUFFIX}.h5ad'
adata.write_h5ad(dst)
print(f'wrote {dst}')

cell_ids = adata.obs_names.astype(str).to_numpy(dtype=str)
if spatial_npz:
    orig = np.load(spatial_npz, allow_pickle=True)
    npz_ids = pd.Index(orig['cell_ids'].astype(str))
    spatial = np.asarray(orig['spatial'], dtype=np.float64)
    time_npz = np.asarray(orig['time'])
    if not npz_ids.equals(pd.Index(cell_ids)):
        pos = npz_ids.get_indexer(cell_ids)
        if (pos < 0).any():
            raise SystemExit('spatial npz is missing some cells of the prepared h5ad')
        spatial = spatial[pos]
        time_npz = time_npz[pos]
else:
    spatial = np.asarray(adata.obsm['spatial'], dtype=np.float64)
    time_npz = adata.obs['time'].to_numpy()

np.savez_compressed(
    out_dir / f'{PREFIX}_spatial_original_subsampled{SUFFIX}.npz',
    cell_ids=cell_ids,
    spatial=spatial,
    time=time_npz,
)
print('wrote h5ad + spatial npz')
'''

# ---------------------------------------------------------------------------
# stage 2: STORIES training + predictions
# ---------------------------------------------------------------------------

STORIES_SCRIPT = r'''
"""STORIES training + predictions.

Writes (into --out-dir):
  {prefix}_processed_subsampled_stories_{version}{suffix}.h5ad
  {prefix}_stories_predictions_{version}{suffix}.npz
  ckpt_{prefix}_oneslice/{version}/checkpoints/...
"""
import os
import sys
from pathlib import Path

# Load the CUDA runtime before other native dependencies can select system libstdc++.
import jax
import anndata as ad
import numpy as np

OUT_DIR = Path(sys.argv[1])
SUFFIX = sys.argv[2]
VERSION = sys.argv[3]
QUAD_WEIGHT = float(sys.argv[4])
DEVICE = sys.argv[5]
PREFIX = sys.argv[6]
SEED = 2023

if DEVICE == 'cuda':
    import ctypes
    cudnn = os.environ.get('BALLISTIC_CUDNN_PATH')
    if cudnn:
        ctypes.CDLL(cudnn, mode=ctypes.RTLD_GLOBAL)
        print(f'preloaded cuDNN: {cudnn}')

import stories  # noqa: E402
import optax  # noqa: E402

np.random.seed(SEED)

adata = ad.read_h5ad(OUT_DIR / f'{PREFIX}_processed_subsampled{SUFFIX}.h5ad')
if 'reduced_dimensions' in adata.obsm:
    OMICS_KEY = 'reduced_dimensions'
else:
    OMICS_KEY = 'X_pca_harmony'
    print('using legacy obsm key X_pca_harmony (rename it to reduced_dimensions)')
adata.obsm[OMICS_KEY] = np.asarray(adata.obsm[OMICS_KEY], dtype=np.float32)
print(f'loaded {adata.n_obs} cells')

# normalize omics features
adata.obsm[OMICS_KEY] /= adata.obsm[OMICS_KEY].max()

# per-timepoint center/scale of spatial coords
spatial = np.asarray(adata.obsm['spatial'], dtype=np.float64)
spatial_scaled = np.zeros_like(spatial)
for t in np.unique(adata.obs['time'].to_numpy()):
    idx = np.where(adata.obs['time'].to_numpy() == t)[0]
    sub = spatial[idx]
    spatial_scaled[idx] = (sub - sub.mean(axis=0)) / sub.std(axis=0)
adata.obsm['spatial'] = spatial_scaled

# ---- train -----------------------------------------------------------------
version_tag = VERSION
ckpt_dir = OUT_DIR / f'ckpt_{PREFIX}_oneslice' / version_tag
ckpt_dir.mkdir(parents=True, exist_ok=True)

model = stories.SpaceTime(quadratic_weight=QUAD_WEIGHT)
model.fit(
    adata=adata,
    time_key='time',
    omics_key=OMICS_KEY,
    space_key='spatial',
    optimizer=optax.adamw(optax.cosine_decay_schedule(1e-2, 10_000)),
    checkpoint_manager=str(ckpt_dir),
)
print('training done')

# ---- potential --------------------------------------------------------------
stories.tools.compute_potential(adata, model, OMICS_KEY)

# ---- save the stories h5ad (potential in obs['potential']) ------------------
# One h5ad per stories version: the potential differs per quad weight, so it
# cannot be written into the shared base h5ad. The dashboard reads the
# potential from obs['potential'] (no flax/jax needed to load it).
adata.obs['potential'] = np.asarray(adata.obs['potential'], dtype=np.float64)
adata.write_h5ad(OUT_DIR / f'{PREFIX}_processed_subsampled_stories_{VERSION}{SUFFIX}.h5ad')

# ---- predictions -----------------------------------------------------------
# Per-gap tau: training uses the actual time differences between consecutive
# slices (np.diff(timepoints)), so predictions must too.  Using a single fixed
# tau for every gap mislabels predictions (e.g. timepoints [0, 7, 28] with
# tau=1 produce predictions at [1, 8], which the dashboard cannot match to any
# real slice) and integrates each cell for the wrong duration.
time = adata.obs['time'].to_numpy()
times = sorted(set(time.tolist()))
preds = {}
for t, t_next in zip(times[:-1], times[1:]):
    tau = float(t_next) - float(t)
    idx = np.where(time == t)[0]
    preds[t_next] = model.transform(adata[idx], omics_key=OMICS_KEY, tau=tau)

X_pred_all, time_all, src_ids_all = [], [], []
ann_all, sp_all = [], []
for t, t_next in zip(times[:-1], times[1:]):
    idx = np.where(time == t)[0]
    cell_ids = adata.obs_names[idx].astype(str)
    X_pred_all.append(preds[t_next])
    time_all.append(np.full(len(idx), t_next))
    src_ids_all.append(cell_ids.to_numpy())
    ann_all.append(adata.obs['annotation'].to_numpy()[idx])
    sp_all.append(adata.obsm['spatial'][idx, :])

np.savez(
    OUT_DIR / f'{PREFIX}_stories_predictions_{VERSION}{SUFFIX}.npz',
    X_pred=np.concatenate(X_pred_all).astype(np.float32),
    time=np.concatenate(time_all),
    source_cell_id=np.concatenate(src_ids_all).astype(str),
    annotation=np.concatenate(ann_all).astype(str),
    spatial=np.concatenate(sp_all),
)
print('STORIES stage done')
'''

# ---------------------------------------------------------------------------
# stage 3: SACCELERATOR (Snakemake workflow + LCA consensus reformat)
# ---------------------------------------------------------------------------

# runner keys (CLI) -> Snakemake method dir names (SACCELERATOR/method/)
SACCELERATOR_SNAKEMAKE_NAMES = {
    'sedr': 'SEDR',
    'spagcn': 'spaGCN',
    'graphst': 'GraphST',
}


def stage_saccelerator(args, out_dir: Path, env: dict[str, str]) -> None:
    log('stage: SACCELERATOR spatial domains (Snakemake workflow + consensus)')
    prefix = env.get('BALLISTIC_PREFIX', args.dataset_name.lower())
    out_csv = out_dir / f'{prefix}_saccelerator_domains_per_timepoint{args.suffix}.csv'
    if out_csv.exists() and not args.overwrite and not args.saccelerator_only:
        log(f'  already exists, skipping: {out_csv}')
        return

    methods = [m.strip() for m in args.saccelerator_methods.split(',') if m.strip()]
    unknown = [m for m in methods if m not in SACCELERATOR_SNAKEMAKE_NAMES]
    if unknown:
        die(f'unknown SACCELERATOR method(s): {", ".join(unknown)} '
            f'(expected: {", ".join(SACCELERATOR_SNAKEMAKE_NAMES)})')
    smk_methods = [SACCELERATOR_SNAKEMAKE_NAMES[m] for m in methods]

    # SACCELERATOR protocol: k = number of cell types per slice (excluding
    # 'Unknown'), read by the workflow from samples.tsv (written by the export
    # script).  An explicit --saccelerator-n-clusters overrides k for ALL
    # slices via the generated config (config takes precedence upstream).
    n_clusters = args.saccelerator_n_clusters

    workflows_dir = REPO_ROOT / 'SACCELERATOR' / 'workflows'
    if not workflows_dir.exists():
        die(f'SACCELERATOR not found at {REPO_ROOT / "SACCELERATOR"}; clone it '
            f'into the repository root first: git clone '
            f'https://github.com/SpatialHackathon/SACCELERATOR.git SACCELERATOR')
    work_dir = out_dir / 'saccelerator_work'
    dataset_name = prefix

    # ---- 4c.1: export the h5ad into SACCELERATOR sample dirs ----------------
    export_cmd = conda_python(args.env) + [
        str(REPO_ROOT / 'scripts' / 'export_saccelerator_samples.py'),
        '--input', str(out_dir / f'{prefix}_processed_subsampled{args.suffix}.h5ad'),
        '--work-dir', str(work_dir),
        '--dataset-name', dataset_name,
        '--technology', args.saccelerator_technology,
    ]
    if args.overwrite:
        export_cmd.append('--overwrite')
    run(export_cmd, env=env, cwd=REPO_ROOT)

    # ---- 4c.2: generate the excute config -----------------------------------
    # 03_methods.smk loads path_config.yaml then excute_config.yaml (in-file
    # directives override CLI --configfile), so the generated config must be
    # written as workflows/excute_config.yaml.  The original is backed up once
    # and restored after the run.
    config_path = workflows_dir / 'excute_config.yaml'
    backup_path = workflows_dir / 'excute_config.yaml.orig'
    if backup_path.exists():
        log(f'  keeping existing backup: {backup_path.name}')
    else:
        shutil.copyfile(config_path, backup_path)
        log(f'  backed up original config -> {backup_path.name}')
    if n_clusters is not None:
        n_clusters_block = f'n_clusters:\n  {dataset_name}: [{n_clusters}]\n'
    else:
        # empty mapping -> the workflow reads per-sample k from samples.tsv
        n_clusters_block = 'n_clusters: {}\n'

    configs_selected: dict[str, str] = {}
    config_file_overrides: dict[str, dict[str, str]] = {}
    configs_selected_block = ''
    if args.saccelerator_technology == 'Stereo-seq':
        stereoseq_configs = {
            'SEDR': 'config_stereoseq_leiden',
            'spaGCN': 'config_default',
            'GraphST': 'config_default',
        }
        unmapped_methods = set(smk_methods) - stereoseq_configs.keys()
        if unmapped_methods:
            die(
                'no Stereo-seq config selection is defined for: '
                + ', '.join(sorted(unmapped_methods))
            )
        selected_configs = {
            method: stereoseq_configs[method]
            for method in smk_methods
        }
        configs_selected.update(selected_configs)
        configs_selected_block = 'configs_selected:\n' + ''.join(
            f'  {method}: [{config_name}]\n'
            for method, config_name in selected_configs.items()
        )
        for method, config_name in selected_configs.items():
            log(f'  {method} config: {config_name}')

        # Keep Leiden results in a distinct output tree from the upstream
        # Mclust config so previously produced labels cannot be reused.
        if 'SEDR' in smk_methods:
            sedr_config_path = (
                REPO_ROOT / 'SACCELERATOR' / 'method' / 'SEDR' / 'config'
                / 'config_stereoseq.json'
            )
            sedr_config = json.loads(sedr_config_path.read_text())
            sedr_config['cluster_method'] = 'leiden'
            sedr_config_out = work_dir / 'sedr_config_stereoseq_leiden.json'
            sedr_config_out.write_text(json.dumps(sedr_config, indent=2) + '\n')
            # Snakemake deep-merges configfiles, so the three upstream SEDR
            # entries from path_config.yaml (config_default, config_dlpfc,
            # config_stereoseq) cannot be removed here. Pin them all to the
            # generated Leiden config: otherwise the DAG still enumerates the
            # Mclust config_stereoseq variant, which OOMs on large Stereo-seq
            # slices (~65k cells). Same pattern as the GraphST pin below.
            config_file_overrides['SEDR'] = {
                'config_default': str(sedr_config_out),
                'config_dlpfc': str(sedr_config_out),
                'config_stereoseq': str(sedr_config_out),
                'config_stereoseq_leiden': str(sedr_config_out),
            }
            log(
                '  SEDR Stereo-seq clustering: Leiden '
                f'(config: {sedr_config_out})'
            )

        # GraphST's config_dlpfc enables refine_label, which builds an
        # n x n distance matrix (~68 GB at 65k cells) and OOMs on large
        # Stereo-seq slices. Snakemake deep-merges configfiles, so the
        # config_dlpfc entry from path_config.yaml cannot be removed here;
        # instead pin it to the same config_default file (refine: false).
        # The job still runs, but without the refine step, and the
        # reformat step only reads config_default (configs_selected).
        if 'GraphST' in smk_methods:
            graphst_config_path = (
                REPO_ROOT / 'SACCELERATOR' / 'method' / 'GraphST' / 'config'
                / 'config_default.json'
            )
            config_file_overrides['GraphST'] = {
                'config_default': str(graphst_config_path),
                'config_dlpfc': str(graphst_config_path),
            }
            log(
                '  GraphST config_dlpfc: pinned to config_default '
                '(refine_label OOMs on large Stereo-seq slices)'
            )

    config_files_block = ''
    if config_file_overrides:
        config_file_lines = ['config_files:']
        for method, overrides in config_file_overrides.items():
            config_file_lines.append(f'  {method}:')
            config_file_lines.extend(
                f'    {config_name}: "{config_path}"'
                for config_name, config_path in overrides.items()
            )
        config_files_block = '\n'.join(config_file_lines) + '\n'

    # Overrides point Snakemake at our fixed method environments and, for
    # GraphST, the temporary device-compatible script. Deep-merging preserves
    # each method's other settings from path_config.yaml.
    #   SEDR: use a platform-specific environment: CPU-only on macOS and an
    #     explicit CUDA runtime on Linux.
    #   GraphST: upstream's GraphST.yml pins louvain=0.8.1, which has no
    #     osx-arm64 build on conda-forge (0.8.2 is the first release with
    #     one), so the environment fails with PackagesNotFoundError. Our
    #     copy bumps louvain to 0.8.2.
    env_overrides = {
        'SEDR': 'SEDR.yml',
        'spaGCN': 'spaGCN.yml',
        'GraphST': 'GraphST.yml',
    }
    if sys.platform.startswith('linux'):
        env_overrides['SEDR'] = 'SEDR-linux.yml'
    patched_graphst_script: Path | None = None
    if 'GraphST' in smk_methods:
        patched_graphst_script = make_graphst_compatible_script(
            REPO_ROOT / 'SACCELERATOR' / 'method' / 'GraphST'
            / 'method_GraphST.py',
        )
        log(
            '  using temporary GraphST device compatibility patch '
            '(cuda:0 when supported, otherwise CPU)'
        )
    env_override_lines = []
    for method_name, env_file in env_overrides.items():
        if method_name not in smk_methods:
            continue
        env_path = REPO_ROOT / 'envs' / env_file
        if not env_path.exists():
            die(f'{method_name} env override file not found: {env_path}')
        method_override = f'  {method_name}:\n    env: "{env_path}"'
        if method_name == 'GraphST' and patched_graphst_script is not None:
            method_override += f'\n    script: "{patched_graphst_script}"'
        env_override_lines.append(method_override)
        log(f'  {method_name} env override: {env_path}')
    methods_block = ''
    if env_override_lines:
        methods_block = 'methods:\n' + '\n'.join(env_override_lines) + '\n'
    generated = (
        f'GIT_DIR: {REPO_ROOT / "SACCELERATOR"}\n'
        f'DATASET_DIR: {work_dir}\n'
        f'SEED: {args.saccelerator_seed}\n'
        f'datasets_selected: [{dataset_name}]\n'
        f'methods_selected: [{", ".join(smk_methods)}]\n'
        f'{n_clusters_block}'
        f'{config_files_block}'
        f'{configs_selected_block}'
        f'{methods_block}'
    )
    config_path.write_text(generated)
    (work_dir / 'excute_config.yaml').write_text(generated)
    log(f'  generated config: {config_path}')

    # ---- 4c.3: run the Snakemake workflow -----------------------------------
    patched_workflow: Path | None = None
    try:
        patched_workflow = make_snakemake_compatible_workflow(workflows_dir)
        log('  using temporary compatibility-patched Snakemake workflow')
        run([
            'conda', 'run', '--no-capture-output', '-n', args.snakemake_env,
            'snakemake', '-s', patched_workflow.name,
            '--cores', str(args.saccelerator_cores),
            '--use-conda', '--conda-frontend', 'conda',
            '--ri', '--printshellcmds',
        ], env=env, cwd=workflows_dir)
    finally:
        shutil.copyfile(backup_path, config_path)
        log('  restored original excute_config.yaml')
        if patched_workflow is not None:
            patched_workflow.unlink(missing_ok=True)
        if patched_graphst_script is not None:
            patched_graphst_script.unlink(missing_ok=True)

    # ---- 4c.4: reformat the Snakemake tree into the dashboard CSVs ----------
    reformat_cmd = conda_python(args.env) + [
        str(REPO_ROOT / 'scripts' / 'reformat_snakemake_domains.py'),
        '--work-dir', str(work_dir / dataset_name),
        '--output', str(out_csv),
        '--out-dir', str(out_dir),
        '--prefix', prefix,
        '--suffix', args.suffix,
        '--methods', ','.join(smk_methods),
        '--consensus-seed', str(args.consensus_seed),
    ]
    if n_clusters is not None:
        reformat_cmd += ['--n-clusters', str(n_clusters)]
    if configs_selected:
        reformat_cmd += [
            '--method-configs',
            ','.join(
                f'{method}={config_name}'
                for method, config_name in configs_selected.items()
            ),
        ]
    run(reformat_cmd, env=env, cwd=REPO_ROOT)


# ---------------------------------------------------------------------------
# stage 4: dashboard prepare (invokes scripts/dashboard.py prepare)
# ---------------------------------------------------------------------------


def stage_dashboard_prepare(args, out_dir: Path, env: dict[str, str]) -> None:
    log('stage: dashboard prepare')
    dash_env = dict(env)
    dash_env['BALLISTIC_DATA_DIR'] = str(out_dir)
    dash_env['BALLISTIC_OUT_DIR'] = str(out_dir / 'dashboard')
    dash_env['BALLISTIC_DATA_SUFFIX'] = args.suffix
    dash_env['BALLISTIC_STORIES_VERSIONS'] = args.versions
    dash_env['BALLISTIC_DATASET_NAME'] = args.dataset_name
    dash_env['BALLISTIC_PREFIX'] = env.get('BALLISTIC_PREFIX', args.dataset_name.lower())
    cmd = conda_python(args.env) + [
        str(REPO_ROOT / 'scripts' / 'dashboard.py'),
        'prepare',
    ]
    if args.transition_methods:
        cmd += ['--only'] + [m.strip() for m in args.transition_methods.split(',')]
    run(cmd, env=dash_env, cwd=REPO_ROOT)
    cmd = conda_python(args.env) + [
        str(REPO_ROOT / 'scripts' / 'dashboard.py'),
        'export',
    ]
    run(cmd, env=dash_env, cwd=REPO_ROOT)


# ---------------------------------------------------------------------------
# stage 5: relaunch helpers
# ---------------------------------------------------------------------------


def write_relaunch_scripts(args, out_dir: Path, target_k: dict[str, int] | None = None) -> None:
    log('writing relaunch scripts + run_config.json')
    repo = str(REPO_ROOT)
    out = str(out_dir)
    dash_out = str(out_dir / 'dashboard')
    suffix = args.suffix
    versions = args.versions
    prefix = args.prefix or args.dataset_name.lower()

    config = {
        'repo_root': repo,
        'output_dir': out,
        'dashboard_out_dir': dash_out,
        'data_suffix': suffix,
        'stories_versions': versions.split(','),
        'conda_env': args.env,
        'dataset_name': args.dataset_name,
        'prefix': args.prefix or args.dataset_name.lower(),
        'cudnn_path': args.cudnn_path,
        'device': args.device,
        'saccelerator_params': {
            'methods': args.saccelerator_methods.split(','),
            'n_clusters': args.saccelerator_n_clusters,
            'n_clusters_per_slice': target_k,
            'seed': args.saccelerator_seed,
            'consensus_seed': args.consensus_seed,
            'technology': args.saccelerator_technology,
            'cores': args.saccelerator_cores,
            'snakemake_env': args.snakemake_env,
            'workflow': 'SACCELERATOR/workflows/03_methods.smk',
        },
        'input_h5ad': args.input,
        'spatial_npz': args.spatial_original,
    }
    (out_dir / 'run_config.json').write_text(json.dumps(config, indent=2))

    serve_sh = f'''#!/usr/bin/env bash
# Relaunch the dashboard from this directory.
# Usage: bash serve_dashboard.sh [port]  (default 8050)
set -e
PORT="${{1:-8050}}"
export BALLISTIC_DATA_DIR="{out}"
export BALLISTIC_OUT_DIR="{dash_out}"
export BALLISTIC_DATA_SUFFIX="{suffix}"
export BALLISTIC_STORIES_VERSIONS="{versions}"
export BALLISTIC_DATASET_NAME="{args.dataset_name}"
export BALLISTIC_PREFIX="{args.prefix or args.dataset_name.lower()}"
cd "{repo}"
conda run --no-capture-output -n {args.env} python scripts/dashboard.py serve --port "$PORT"
'''
    (out_dir / 'serve_dashboard.sh').write_text(serve_sh)
    (out_dir / 'serve_dashboard.sh').chmod(0o755)

    export_sh = f'''#!/usr/bin/env bash
# Re-run the dashboard exports from this directory.
# Usage: bash export_dashboard.sh
set -e
export BALLISTIC_DATA_DIR="{out}"
export BALLISTIC_OUT_DIR="{dash_out}"
export BALLISTIC_DATA_SUFFIX="{suffix}"
export BALLISTIC_STORIES_VERSIONS="{versions}"
export BALLISTIC_DATASET_NAME="{args.dataset_name}"
export BALLISTIC_PREFIX="{args.prefix or args.dataset_name.lower()}"
cd "{repo}"
conda run --no-capture-output -n {args.env} python scripts/dashboard.py export
'''
    (out_dir / 'export_dashboard.sh').write_text(export_sh)
    (out_dir / 'export_dashboard.sh').chmod(0o755)

    readme = f'''# Pipeline output

Generated by `scripts/run_pipeline.py`.

## Relaunch the dashboards

```bash
bash serve_dashboard.sh          # dashboard on http://127.0.0.1:8050
bash serve_dashboard.sh 8051     # custom port (run several datasets side by side)
```

## Contents

- `{prefix}_processed_subsampled{suffix}.h5ad` — input dataset (after optional batch dropping)
- `{prefix}_processed_subsampled_stories_{versions}{suffix}.h5ad` — per-version
  stories h5ad (the base h5ad plus `obs['potential']`, one file per version)
- `{prefix}_stories_predictions_{versions}{suffix}.npz` — STORIES predictions
- `{prefix}_saccelerator_domains_per_timepoint{suffix}.csv` — SACCELERATOR consensus domains (LCA over all SACCELERATOR methods)
- `{prefix}_saccelerator_{{method}}_per_timepoint{suffix}.csv` — SACCELERATOR per-method domains (default methods: sedr, spagcn, graphst)
- `{prefix}_cme_per_timepoint{suffix}.csv` — cross-method entropy per cell (CME, port of SACCELERATOR's Cross_method_entropy.r over the SACCELERATOR methods)
- `saccelerator_work/` — SACCELERATOR Snakemake work dir (sample_tN/qc inputs, per-method domains.tsv, excute_config.yaml copy)
- `{prefix}_spatial_original_subsampled{suffix}.npz` — original spatial coordinates
- `ckpt_{prefix}_oneslice/<version>/checkpoints/` — STORIES checkpoints
- `dashboard/` — dashboard outputs (master h5ad, plans, null models)
- `dashboard/{prefix}_spatial_domains{suffix}.csv` — one row per (timepoint, spatial domain): cell count + cell-type composition (counts and fractions)
- `dashboard/{prefix}_domain_composition{suffix}.json` — cell-type composition per (timepoint, spatial domain); identical across stories versions, so no version level
- `dashboard/{prefix}_transitions{suffix}.json` — every transition matrix: 'general_structure_of_the_matrix' (per-pair source/target domains and cell counts, shared by all versions and methods) then 'matrices' per (transition method, stories version, pair)
- `dashboard/{prefix}_significant_transitions{suffix}.json` — for every (stories version, pair), the transitions with share >= 0.2 AND Jensen-Shannon distance >= 0.5 (the coherence table's strong / JS-distant quadrant), computed with the default transition method (domain_uot), with cell counts, compositions, spatial centroids and the target residual
- `run_config.json` — pipeline configuration
- `serve_dashboard.sh` — relaunch script
- `export_dashboard.sh` — re-run the dashboard exports (writes the four export files into `dashboard/`)
'''
    (out_dir / 'README.md').write_text(readme)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--input', required=True,
        help='input h5ad (must contain layers["count"], obsm["spatial"], '
             'obsm["reduced_dimensions"] (or legacy obsm["X_pca_harmony"]), '
             'obs["time"/"annotation"/"Batch"])',
    )
    parser.add_argument('--output-dir', required=True, help='directory where all artifacts are written')
    parser.add_argument(
        '--spatial-original', default=None,
        help='optional npz with cell_ids/spatial/time (original coordinates); '
             'if omitted, obsm["spatial"] is used',
    )
    parser.add_argument(
        '--quad-weights', default='1e-1',
        help='comma-separated STORIES quadratic weights in (0, 1); '
             'powers of ten use quadE-N versions (e.g. 2e-3 -> quad2E-3)',
    )
    parser.add_argument('--suffix', default='_oneslice', help='data suffix used in all filenames (default _oneslice)')
    parser.add_argument(
        '--drop-batches', default=None,
        help='optional: comma-separated Batch values to drop before training (oneslice preprocessing)',
    )
    parser.add_argument('--env', default='ballistic_env', help='conda environment (default ballistic_env)')
    parser.add_argument(
        '--stories-env', default='ballistic_env',
        help='conda environment for the STORIES stage (default ballistic_env; '
             'must provide the STORIES runtime dependencies)',
    )
    parser.add_argument(
        '--dataset-name', default='MOSTA',
        help='display name for the dashboards (BALLISTIC_DATASET_NAME, default MOSTA)',
    )
    parser.add_argument(
        '--prefix', default=None,
        help='filename prefix for all artifacts (default: dataset name in lower case, '
             'e.g. MOSTA -> mosta_)',
    )
    parser.add_argument(
        '--device', default='cuda', choices=['cuda', 'cpu'],
        help='STORIES device: prefer GPU with CPU fallback, or force CPU (default cuda)',
    )
    parser.add_argument(
        '--cudnn-path', default=None,
        help='optional path to libcudnn.so.8 to preload for STORIES (cuDNN 8.9 preload hack)',
    )
    parser.add_argument(
        '--transition-methods', default='null',
        help='comma-separated dashboard transition methods to prepare '
             '(only `null` is meaningful: it builds the shuffled-input null '
             'model; the unbalanced-OT transition is computed at dashboard '
             'runtime, so passing it is a no-op)',
    )
    parser.add_argument(
        '--saccelerator-methods',
        default='sedr,spagcn,graphst',
        help='comma-separated SACCELERATOR methods to run '
             '(default: sedr,spagcn,graphst)',
    )
    parser.add_argument(
        '--saccelerator-n-clusters', type=int, default=None,
        help='override k for ALL slices (default: per-slice k = number of '
             "cell types in that slice's obs annotation, excluding 'Unknown', "
             'read from samples.tsv)',
    )
    parser.add_argument('--saccelerator-seed', type=int, default=2023, help='SACCELERATOR seed (default 2023)')
    parser.add_argument(
        '--consensus-seed', type=int, default=2023,
        help='seed for the LCA consensus over the SACCELERATOR methods (default 2023)',
    )
    parser.add_argument(
        '--saccelerator-technology', default='Stereo-seq',
        help='technology string passed to SACCELERATOR methods (Visium, ST, '
             'Stereo-seq, ...; default Stereo-seq)',
    )
    parser.add_argument(
        '--saccelerator-cores', type=int, default=1,
        help='Snakemake --cores for the SACCELERATOR workflow (default 1)',
    )
    parser.add_argument(
        '--snakemake-env', default='ballistic_env',
        help='conda env containing snakemake (default ballistic_env)',
    )
    parser.add_argument('--overwrite', action='store_true', help='re-run stages even if outputs already exist')
    parser.add_argument(
        '--saccelerator-only',
        action='store_true',
        help='run selected SACCELERATOR methods from the existing processed '
             'h5ad; skip STORIES and dashboard stages',
    )
    parser.add_argument('--dry-run', action='store_true', help='print the plan and exit')
    parser.add_argument('--serve', action='store_true', help='launch the dashboards at the end')
    args = parser.parse_args()
    try:
        quad_weights = parse_quad_weights(args.quad_weights)
    except ValueError as exc:
        die(f'invalid --quad-weights: {exc}')
    versions = [version for version, _ in quad_weights]

    out_dir = Path(args.output_dir).resolve()
    input_h5ad = Path(args.input).resolve()

    if args.dry_run:
        print('DRY RUN — pipeline plan:')
        print(f'  input h5ad:         {input_h5ad}')
        print(f'  output dir:         {out_dir}')
        print(f'  conda env:          {args.env}')
        print(f'  stories env:        {args.stories_env}')
        print(f'  device:             {args.device}')
        print(f'  quad weights:       {args.quad_weights} -> versions '
              f'{versions}')
        print(f'  SACCELERATOR:       methods={args.saccelerator_methods}, '
              f"n_clusters={args.saccelerator_n_clusters or '#cell types per slice'}, "
              f'seed={args.saccelerator_seed}, technology={args.saccelerator_technology}, '
              f'workflow=SACCELERATOR/workflows/03_methods.smk, '
              f'snakemake_env={args.snakemake_env}, cores={args.saccelerator_cores}')
        print(f'  transition methods: {args.transition_methods.split(",")}')
        print(f'  suffix:             {args.suffix}')
        print(f'  prefix:             {args.prefix or args.dataset_name.lower()}')
        print(f'  drop batches:       {args.drop_batches}')
        print(f'  serve at end:       {args.serve}')
        return
    methods = [m.strip() for m in args.transition_methods.split(',')]
    prefix = args.prefix or args.dataset_name.lower()

    # Export every stories version already present in out_dir, not only the
    # ones derived from --quad-weights: relaunching with the default weight
    # must not shrink the dashboard exports to a single version. The stage-2
    # training loop below still uses `versions` (requested weights only).
    detected = sorted({
        path.name.split('_processed_subsampled_stories_')[-1].split(f'{args.suffix}.h5ad')[0]
        for path in out_dir.glob(
            f'{prefix}_processed_subsampled_stories_*{args.suffix}.h5ad')
    })
    all_versions = sorted(set(versions) | set(detected))
    if set(detected) - set(versions):
        log(f'exporting stories versions {",".join(all_versions)} '
            f'(detected in {out_dir}: {",".join(detected)})')
    args.versions = ','.join(all_versions)

    for m in methods:
        if m not in ('null', 'domain_uot'):
            die(f'unknown transition method: {m}')

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- validate inputs ----------------------------------------------------
    validate_input_h5ad(input_h5ad)
    if args.spatial_original:
        validate_spatial_npz(Path(args.spatial_original))

    # ---- subprocess environment --------------------------------------------
    env = dict(os.environ)
    env['BALLISTIC_PREFIX'] = prefix
    if args.cudnn_path:
        env['BALLISTIC_CUDNN_PATH'] = args.cudnn_path

    if args.saccelerator_only:
        oneslice_h5ad = out_dir / f'{prefix}_processed_subsampled{args.suffix}.h5ad'
        if not oneslice_h5ad.exists():
            die(
                f'--saccelerator-only requires the existing processed file: '
                f'{oneslice_h5ad}; run the full pipeline once first'
            )
        log(f'using existing processed input: {oneslice_h5ad}')
        stage_saccelerator(args, out_dir, env)
        # The masters depend on the SACCELERATOR csvs: refresh the
        # dashboard data (masters + export files) after the reformat.
        stage_dashboard_prepare(args, out_dir, env)
        return

    # ---- stage 1: oneslice preprocessing ------------------------------------
    log('stage: oneslice preprocessing')
    oneslice_h5ad = out_dir / f'{prefix}_processed_subsampled{args.suffix}.h5ad'
    if oneslice_h5ad.exists() and not args.overwrite:
        if has_numeric_time_observations(oneslice_h5ad):
            log(f'  already exists, skipping: {oneslice_h5ad}')
            preprocess_oneslice = False
        else:
            log('  existing file has non-numeric obs[time]; rebuilding')
            preprocess_oneslice = True
    else:
        preprocess_oneslice = True

    if preprocess_oneslice:
        script = Path(tempfile.gettempdir()) / f'_make_oneslice_{prefix}.py'
        script.write_text(MAKE_ONESLICE_SCRIPT)
        run(
            conda_python(args.env) + [
                str(script), str(input_h5ad), str(out_dir), args.suffix,
                args.drop_batches or '', args.spatial_original or '', prefix,
            ],
            env=env,
        )

    # ---- per-slice consensus k: number of cell types (SACCELERATOR protocol)
    target_k = count_cell_types_per_slice(oneslice_h5ad)
    log('consensus k per slice (cell types excluding Unknown):')
    for timepoint, k in sorted(target_k.items(), key=lambda kv: float(kv[0])):
        log(f'  {timepoint}: k={k}')

    # ---- stage 2: STORIES per quad weight -----------------------------------
    for version, quad_weight in quad_weights:
        stories_done = all([
            (out_dir / f'{prefix}_stories_predictions_{version}{args.suffix}.npz').exists(),
            (out_dir / f'{prefix}_processed_subsampled_stories_{version}{args.suffix}.h5ad').exists(),
        ])
        if stories_done and not args.overwrite:
            log(f'stage: STORIES {version} (already done, skipping)')
            continue
        log(f'stage: STORIES {version}')
        script = Path(tempfile.gettempdir()) / f'_stories_stage_{prefix}_{version}.py'
        script.write_text(STORIES_SCRIPT)
        stories_env = dict(env)
        stories_path = str(REPO_ROOT / 'stories_pkg')
        stories_env['PYTHONPATH'] = os.pathsep.join(filter(
            None, [stories_path, stories_env.get('PYTHONPATH', '')],
        ))
        # Let JAX auto-select for CUDA so CPU-only installs can fall back.
        if args.device == 'cpu':
            stories_env['JAX_PLATFORMS'] = 'cpu'
        else:
            stories_env.pop('JAX_PLATFORMS', None)
        run(
            conda_python(args.stories_env) + [
                str(script), str(out_dir), args.suffix, version,
                str(quad_weight), args.device,
                prefix,
            ],
            env=stories_env,
        )

    # ---- stage 3: SACCELERATOR ----------------------------------------------
    stage_saccelerator(args, out_dir, env)

    # ---- stage 4: dashboard prepare -----------------------------------------
    stage_dashboard_prepare(args, out_dir, env)

    # ---- stage 5: relaunch helpers ------------------------------------------
    write_relaunch_scripts(args, out_dir, target_k=target_k)

    # ---- stage 6: serve -----------------------------------------------------
    if args.serve:
        log('launching dashboards (Ctrl-C to stop)')
        serve_env = dict(env)
        serve_env['BALLISTIC_DATA_DIR'] = str(out_dir)
        serve_env['BALLISTIC_OUT_DIR'] = str(out_dir / 'dashboard')
        serve_env['BALLISTIC_DATA_SUFFIX'] = args.suffix
        serve_env['BALLISTIC_STORIES_VERSIONS'] = args.versions
        serve_env['BALLISTIC_DATASET_NAME'] = args.dataset_name
        serve_env['BALLISTIC_PREFIX'] = prefix
        cmd = conda_python(args.env) + [
            str(REPO_ROOT / 'scripts' / 'dashboard.py'),
            'serve',
        ]
        run(cmd, env=serve_env, cwd=REPO_ROOT)


if __name__ == '__main__':
    main()
