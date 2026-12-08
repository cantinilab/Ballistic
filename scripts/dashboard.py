#!/usr/bin/env python
"""Ballistic dashboard and shared transition backend.

One script, three commands:

    python scripts/dashboard.py prepare [--version quadE-3] [--only null]
        [--domains saccelerator]
        Builds, per stories version:
          1. a small "master" AnnData (obs + coordinates + predicted
             expression + the SACCELERATOR domain column) — the single object
             the dashboard reads;
          2. the transition matrix is calculated on demand from sampled
             predicted/observed cell distributions and current domain labels
             (no per-method files to prepare);
          3. a shuffled-input null model per (version, domain method): for
             each of N_NULL draws, the prediction of one real source cell is
             attached to another random source cell of the same timepoint, so
             the transition is computed from a "wrong input" while everything
             else stays real — the threshold curve plots it as the
             "shuffled-input" reference.

    python scripts/dashboard.py serve
        Serves the dashboard (transition explorer + conserved chains) on
        http://localhost:8050.

    python scripts/dashboard.py export
        Writes four export files into OUT_DIR (the pipeline output's
        dashboard/ directory):
          1. {prefix}_spatial_domains{suffix}.csv — one row per (timepoint,
             spatial domain): cell count + cell-type composition;
          2. {prefix}_domain_composition{suffix}.json — cell-type composition
             per (timepoint, spatial domain); identical across stories
             versions, so no version level;
          3. {prefix}_transitions{suffix}.json — every transition matrix:
             'general_structure_of_the_matrix' holds the per-pair info shared
             by all versions (source/target domains, per-domain cell counts),
             'matrices' holds only the matrix values per (stories version,
             pair);
          4. {prefix}_significant_transitions{suffix}.json — for every
             (stories version, pair), the transitions with share >= 0.2 AND
             Jensen-Shannon distance >= 0.5 (the coherence table's strong /
             JS-distant quadrant), with cell counts, compositions, spatial
             centroids and the target residual.

Resources are declared in the block below. To add a stories version: add one
dict entry, ensure its input files exist, then restart. Missing domain columns
are loaded from their CSV when serving.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ============================================================================
# RESOURCES — edit here to add stories versions / domain methods / transitions
# ============================================================================

DATA_DIR = Path(os.environ.get(
    'BALLISTIC_DATA_DIR', '/home/lchabrie/Workspace/data/mosta',
))
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_NAME = os.environ.get('BALLISTIC_DATASET_NAME', 'MOSTA')
PREFIX = os.environ.get('BALLISTIC_PREFIX', DATASET_NAME.lower())
DATA_SUFFIX = os.environ.get('BALLISTIC_DATA_SUFFIX', '_oneslice')
OUT_DIR = Path(os.environ.get(
    'BALLISTIC_OUT_DIR', str(DATA_DIR / f'dashboard{DATA_SUFFIX}'),
))

STORIES_VERSIONS = {
    'quadE-3': {
        'label': 'stories quadE-3 (quadratic_weight=1e-3)',
        'h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled{DATA_SUFFIX}.h5ad',
        'stories_h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled_stories_quadE-3{DATA_SUFFIX}.h5ad',
        'predictions': DATA_DIR / f'{PREFIX}_stories_predictions_quadE-3{DATA_SUFFIX}.npz',
    },
    'quadE-1': {
        'label': 'stories quadE-1 (quadratic_weight=1e-1)',
        'h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled{DATA_SUFFIX}.h5ad',
        'stories_h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled_stories_quadE-1{DATA_SUFFIX}.h5ad',
        'predictions': DATA_DIR / f'{PREFIX}_stories_predictions_quadE-1{DATA_SUFFIX}.npz',
    },
    'quadE-2': {
        'label': 'stories quadE-2 (quadratic_weight=1e-2)',
        'h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled{DATA_SUFFIX}.h5ad',
        'stories_h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled_stories_quadE-2{DATA_SUFFIX}.h5ad',
        'predictions': DATA_DIR / f'{PREFIX}_stories_predictions_quadE-2{DATA_SUFFIX}.npz',
    },
}
# Auto-discover stories versions present in DATA_DIR: every
# {PREFIX}_processed_subsampled_stories_{version}{DATA_SUFFIX}.h5ad adds an
# entry, so exports cover all versions the pipeline produced (not only the
# three hardcoded ones). Each version has its own h5ad (the base h5ad plus
# obs['potential']).
for _path in sorted(DATA_DIR.glob(
        f'{PREFIX}_processed_subsampled_stories_*{DATA_SUFFIX}.h5ad')):
    _version = _path.name.split('_processed_subsampled_stories_')[-1].split(
        f'{DATA_SUFFIX}.h5ad')[0]
    if _version and _version not in STORIES_VERSIONS:
        if _version.startswith('quadE-'):
            _label = (f'stories {_version} '
                      f'(quadratic_weight=1e-{_version.removeprefix("quadE-")})')
        else:
            _label = f'stories {_version}'
        STORIES_VERSIONS[_version] = {
            'label': _label,
            'h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled{DATA_SUFFIX}.h5ad',
            'stories_h5ad': DATA_DIR / f'{PREFIX}_processed_subsampled_stories_{_version}{DATA_SUFFIX}.h5ad',
            'predictions': DATA_DIR / f'{PREFIX}_stories_predictions_{_version}{DATA_SUFFIX}.npz',
        }

configured_versions = os.environ.get('BALLISTIC_STORIES_VERSIONS')
if configured_versions:
    selected_versions = [value.strip() for value in configured_versions.split(',')]
    unknown_versions = set(selected_versions) - set(STORIES_VERSIONS)
    if unknown_versions:
        raise ValueError(f'Unknown STORIES version(s): {sorted(unknown_versions)}')
    STORIES_VERSIONS = {
        version: STORIES_VERSIONS[version] for version in selected_versions
    }

DOMAIN_METHODS = {
    'saccelerator': {
        'label': 'SACCELERATOR (LCA over all methods, k=#cell types per slice)',
        'csv': DATA_DIR / f'{PREFIX}_saccelerator_domains_per_timepoint{DATA_SUFFIX}.csv',
        'column': 'domain_local',
    },
}

# SACCELERATOR is the only spatial-domain method — the dashboard offers no
# method dropdown anymore; callbacks use this key directly.
DOMAIN_METHOD = next(iter(DOMAIN_METHODS))

# Display names for the SACCELERATOR method keys (pipeline CLI keys).
SACCELERATOR_METHOD_LABELS = {
    'sedr': 'SEDR',
    'spagcn': 'spaGCN',
    'graphst': 'GraphST',
}


def saccelerator_methods_used() -> list[str] | None:
    """SACCELERATOR methods that produced the consensus domains, or None.

    Primary source: run_config.json written by run_pipeline.py into DATA_DIR.
    Fallback: the per-method CSVs reformat_snakemake_domains.py leaves in
    DATA_DIR (the consensus file itself is excluded).
    """
    config_path = DATA_DIR / 'run_config.json'
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text())
            methods = config.get('saccelerator_params', {}).get('methods')
            if methods:
                return [m for m in methods if m]
        except (json.JSONDecodeError, OSError):
            pass
    pattern = f'{PREFIX}_saccelerator_*_per_timepoint{DATA_SUFFIX}.csv'
    tokens = {
        path.name.split('_saccelerator_')[-1].split('_per_timepoint')[0]
        for path in DATA_DIR.glob(pattern)
    }
    tokens.discard('domains')  # the consensus file, not a single method
    return sorted(tokens) or None

TRANSITION_METHODS = {
    'domain_uot': {
        'label': 'Population-level unbalanced OT',
        'kind': 'domain_uot',
        'epsilon': 0.05,
        'mass_penalty': 0.5,
        'max_domain_cells': 128,
    },
}
LOST_LABEL = 'lost'
NEW_LABEL = 'new'
OTHER_LABEL = 'not shown / unexplained'
DIST_MAX = 0.5  # coherence threshold on the Jensen-Shannon composition distance
DOT_DMAX = 20   # max coherence-dot diameter (px); dot area ∝ cells moved

# ---- style -----------------------------------------------------------------
# STATIC colour system: spatial domains always take HOT colours (reds, oranges,
# yellows, purples, pinks), cell types always take COLD colours (blues, greens,
# greys). A given domain id or cell type keeps the same colour whatever the
# timepoint, the selection or the transition being viewed — colours are keyed
# by id, never by position in a filtered list.
HOT_PALETTE = [
    '#D62728', '#E4572E', '#F28E2B', '#F1CE63', '#B07AA1',
    '#9D4EDD', '#C1121F', '#FF9DA7', '#E76F51', '#F4A261',
    '#E9C46A', '#BC4B51', '#8E3B66', '#F28CB1', '#FF6F61',
    '#D4A017', '#A4243B', '#F2C57C', '#C97B63', '#EDC948',
]
COLD_PALETTE = [
    '#1F77B4', '#2CA02C', '#17BECF', '#3283FE', '#1C8356',
    '#1CBE4F', '#325A9B', '#2ED9FF', '#1B9E77', '#7570B3',
    '#8DD3C7', '#80B1D3', '#B3DE69', '#CCEBC5', '#D9D9D9',
    '#AEC7E8', '#98DF8A', '#9EDAE5', '#4C78A8', '#2E7EBC',
    '#499894', '#86BCB6', '#5B8E7D', '#3A8D5D', '#237F8E',
    '#76B7B2', '#59A14F', '#54A24B', '#6B7B9E', '#88B6C9',
    '#A0CBE8', '#79706E', '#9C9FA3', '#536878', '#6E6E6E',
    '#264653', '#457B9D', '#57A0AF', '#8CD17D', '#565656',
    '#E2E2E2', '#7F7F7F', '#C7C7C7', '#BEBADA',
]  # 44 entries = one per cell type, no wrap-around
SEQ_SCALE = [[0.0, '#97c49a'], [0.5, '#56985c'], [1.0, '#1d341f']]
GREY = '#B8B8B8'
X_LIM = (-2.5, 2.5)
Y_LIM = (-2.5, 2.5)
FONT = dict(family='Montserrat, sans-serif')  # figure text (loaded via Google Fonts)
FIG_H = 420  # height of every plot row (kept compact so more rows fit on screen)

# Pedagogical texts shown next to the plots they explain.
EXPLANATION_STYLE = {
    'font-size': '12px', 'line-height': '1.5', 'color': '#444',
    'padding': '8px 12px', 'min-width': '0',
}
EXPLANATION_NULL_MODEL = ()# not used, I don't like the placement. 
EXPLANATION_NULL_MODEL_SHORT = (
    'To test whether the inferred transitions could arise by chance, we built '
    'a null model in which, for each transition, source domain cells are '
    'sampled from the whole slice rather than from within the domain, and '
    'the transition matrix is then computed exactly as normally. For both the '
    'real and null models, we plotted the proportion of source domains having '
    'at least one transition above a given threshold (varying along the '
    'x-axis), as a function of that threshold, with the null curve averaged '
    'over 100 replicates. Comparing the areas under these curves tests '
    'whether spatial domains evolve into specific domains more consistently '
    'than random groups of cells. ')
EXPLANATION_JS = (# not used, I don't like the placement. 
    )
EXPLANATION_SLIDERS = (
    'To assess the biological consistency of Ballistic-inferred domain '
    'transitions, we compared the cell type composition distance between paired'
    'domains with the percentage of source domain cells mapped to the target '
    'domain. We define the composition distance as the Jensen–Shannon (JS) '
    'distance between domains, and describe domains as JS-close or JS-distant '
    'for pairs of clusters with distances under or above the "JS distance '
    'threshold". Ballistic transports domains without using cell type annotation, '
    'thus this analysis acts as an independent validation of the results based on '
    'cell type annotations.'
    'The "minimum transition share" slider hides transitions whose predicted '
    'mass is below the given fraction of the total mass of their source '
    'domain, and removes them from the counts in the table. Both sliders update '
    'the table and the coherence plot above.')
CME_EXPLANATION = (
    'The cross-method entropy (CME) measures, for each cell, how much the '
    'different domain-inference methods disagree on its domain assignment. '
    'A low entropy means all methods agree; a high entropy means they '
    'disagree, marking cells whose domain is ambiguous. The plots show the '
    'CME of the cells selected in the "Single transition" panel, on the '
    'source timepoint (left) and the target timepoint (right); all cells of '
    'the slice are shown in grey underneath. ')
# Download options for the "Download plot" button. SVG is vector (infinite
# resolution, no scale needed); the transparent background only affects the
# downloaded file, the dashboard display keeps its white background.
EXPORT_FORMAT = 'svg'
EXPORT_SCALE = 4
EXPORT_CONFIG = {
    'toImageButtonOptions': {
        'format': EXPORT_FORMAT,
        'scale': EXPORT_SCALE,
        'background': 'transparent',
    }
}

# Static cell-type colour map, filled once at startup (in serve()).
CT_COLORS: dict[str, str] = {}


def domain_color(d) -> str:
    """Static colour for a spatial domain id: same id → same colour everywhere
    (any timepoint, any selection, source or target side)."""
    if d in (LOST_LABEL, NEW_LABEL, OTHER_LABEL):
        return GREY
    return HOT_PALETTE[(int(d) - 1) % len(HOT_PALETTE)]

# ============================================================================
# Paths
# ============================================================================


def master_path(version: str) -> Path:
    return OUT_DIR / f'master_{version}.h5ad'


MASTER_FORMAT_VERSION = 1


def master_metadata_path(version: str) -> Path:
    return Path(f'{master_path(version)}.metadata.json')


def master_source_paths(version: str) -> list[Path]:
    cfg = STORIES_VERSIONS[version]
    paths = [
        Path(cfg['h5ad']),
        Path(cfg['predictions']),
        Path(cfg['stories_h5ad']),
        DATA_DIR / f'{PREFIX}_spatial_original_subsampled{DATA_SUFFIX}.npz',
        DATA_DIR / f'{PREFIX}_cme_per_timepoint{DATA_SUFFIX}.csv',
        *(Path(config['csv']) for config in DOMAIN_METHODS.values()),
    ]
    # The CME file is optional: only include it in the signature when it
    # exists, so a missing file does not break master_is_current().
    return [p for p in paths if p.exists()]


def master_source_signature(version: str) -> dict:
    return {
        'format_version': MASTER_FORMAT_VERSION,
        'sources': {
            str(path.resolve()): {
                'size': path.stat().st_size,
                'mtime_ns': path.stat().st_mtime_ns,
            }
            for path in master_source_paths(version)
        },
    }


def master_is_current(version: str) -> bool:
    path = master_path(version)
    metadata = master_metadata_path(version)
    if not path.exists() or not metadata.exists():
        return False
    return json.loads(metadata.read_text()) == master_source_signature(version)


def consecutive_pairs(times) -> list[tuple[float, float]]:
    times = sorted(np.unique(np.asarray(times, dtype=float)).tolist())
    return list(zip(times[:-1], times[1:]))


def validate_prediction_coverage(
    time: np.ndarray,
    pred_time: np.ndarray,
    version: str,
) -> None:
    missing = []
    for t_src, t_tgt in consecutive_pairs(time):
        source_rows = np.where(time == t_src)[0]
        prediction_rows = np.where(pred_time == t_tgt)[0]
        if not np.array_equal(source_rows, prediction_rows):
            missing.append(
                f'{t_src} -> {t_tgt} '
                f'({len(prediction_rows)} predictions for {len(source_rows)} source cells)'
            )
    if missing:
        raise ValueError(
            f'{version}: STORIES predictions are missing or misaligned for '
            f'{"; ".join(missing)}. Rerun the pipeline with --overwrite to '
            'regenerate predictions and the dashboard master.'
        )


# ============================================================================
# Preparation
# ============================================================================


def build_master(version: str) -> None:
    """Master AnnData: one row per real cell, predictions attached to sources.

    All stories versions have their own h5ad (the base h5ad plus
    obs['potential']); the per-timepoint spatial z-scaling applied by STORIES
    is replicated here so the dashboard plots use the same coordinates the
    model was trained on.
    """
    cfg = STORIES_VERSIONS[version]
    source_signature = master_source_signature(version)
    print(f'[{version}] building master AnnData ...')
    adata = ad.read_h5ad(cfg['h5ad'], backed='r')

    obs = pd.DataFrame(index=adata.obs_names.astype(str))
    obs.index.name = 'cell_id'
    obs['time'] = np.asarray(adata.obs['time'], dtype=float)
    obs['annotation'] = adata.obs['annotation'].astype(str).to_numpy()
    obs['Batch'] = adata.obs['Batch'].astype(str).to_numpy()

    if 'reduced_dimensions' in adata.obsm:
        X = np.asarray(adata.obsm['reduced_dimensions'], dtype=np.float32)
    else:
        X = np.asarray(adata.obsm['X_pca_harmony'], dtype=np.float32)
        print('using legacy obsm key X_pca_harmony (rename it to reduced_dimensions)')
    # Normalize omics features, as applied by the STORIES stage before
    # training (the base h5ad keeps the raw values).
    X /= X.max()
    spatial = np.asarray(adata.obsm['spatial'], dtype=np.float32)

    orig = np.load(DATA_DIR / f'{PREFIX}_spatial_original_subsampled{DATA_SUFFIX}.npz')
    assert (orig['cell_ids'] == obs.index.to_numpy()).all(), 'original spatial ids mismatch'
    spatial_orig = orig['spatial'].astype(np.float32)

    # Predicted expression, attached to the source cell (virtual cell):
    # X_pred[i] = x_i - tau * grad(u)(x_i), pred_time[i] = the target timepoint.
    pred = np.load(cfg['predictions'])
    pos = obs.index.get_indexer(pred['source_cell_id'].astype(str))
    assert (pos >= 0).all(), 'prediction source ids missing from the h5ad'
    pred_time = np.full(len(obs), np.nan)
    pred_time[pos] = pred['time']
    X_pred = np.full(X.shape, np.nan, dtype=np.float32)
    X_pred[pos] = pred['X_pred']

    obs['potential'] = np.asarray(
        ad.read_h5ad(cfg['stories_h5ad'], backed='r').obs['potential'], dtype=float)

    for key, m in DOMAIN_METHODS.items():
        df = pd.read_csv(m['csv'], index_col='cell_id')
        vals = df[m['column']].reindex(obs.index)
        assert vals.notna().all(), f'{key}: missing domains for some cells'
        obs[f'domain_{key}'] = vals.astype(int).astype(str).to_numpy()

    adata.file.close()
    validate_prediction_coverage(obs['time'].to_numpy(), pred_time, version)

    # Per-timepoint z-score of the spatial coordinates, as applied by the
    # STORIES stage before training (the base h5ad keeps the raw coordinates).
    # Mean/std are computed in float64, then cast back to float32.
    for t in np.unique(obs['time'].to_numpy()):
        mask = obs['time'].to_numpy() == t
        coords = spatial[mask].astype(np.float64)
        spatial[mask] = ((coords - coords.mean(axis=0))
                         / coords.std(axis=0)).astype(np.float32)

    master = ad.AnnData(
        X,
        obs=obs,
        obsm={'spatial': spatial, 'spatial_original': spatial_orig, 'X_pred': X_pred},
    )
    master.obs['pred_time'] = pred_time
    # Cross-method entropy (CME) from SACCELERATOR: high values mark cells
    # that are the least representative of their spatial domain. Optional —
    # a missing file (or missing cells) leaves obs['cme'] as NaN and the CME
    # panels show an explanatory empty figure.
    cme_file = DATA_DIR / f'{PREFIX}_cme_per_timepoint{DATA_SUFFIX}.csv'
    if cme_file.exists():
        cme = pd.read_csv(cme_file, index_col='cell_id')['entropy']
        master.obs['cme'] = cme.reindex(obs.index).to_numpy(dtype=float)
        n_missing = int(master.obs['cme'].isna().sum())
        print(f'  loaded CME from {cme_file.name}'
              + (f' ({n_missing} cells without a value)' if n_missing else ''))
    else:
        print(f'  WARNING: no CME file ({cme_file.name}) — the CME panels will '
              f'be empty; rerun the SACCELERATOR reformatting step to produce it')
    # pandas >= 3.0 builds Arrow-backed string arrays, which anndata (<=0.11)
    # cannot serialize; coerce index and string columns to object dtype.
    master.obs.index = master.obs.index.astype(object)
    master.var.index = master.var.index.astype(object)
    for col in master.obs.columns:
        s = master.obs[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            if s.cat.categories.dtype == 'str':
                master.obs[col] = s.cat.set_categories(
                    pd.Index(np.asarray(s.cat.categories, dtype=object),
                             dtype=object)
                )
        elif s.dtype == 'str':
            master.obs[col] = s.astype(object)
    # anndata's write_h5ad() calls strings_to_categoricals(), which rebuilds
    # object string columns with pd.Categorical(...) — under pandas >= 3.0 that
    # produces Arrow-backed categories anndata cannot serialize. Pre-convert
    # them here with object-dtype categories so the anndata pass is a no-op.
    for col in master.obs.columns:
        s = master.obs[col]
        if s.dtype == object:
            vals = s.to_numpy()
            mask = pd.notna(vals)
            if not mask.any():
                continue
            cats = pd.Index(np.unique(vals[mask]), dtype=object)
            if len(cats) < len(vals):
                master.obs[col] = pd.Categorical(vals, categories=cats)
    master_path(version).parent.mkdir(parents=True, exist_ok=True)
    master.write_h5ad(master_path(version))
    master_metadata_path(version).write_text(
        json.dumps(source_signature, indent=2) + '\n'
    )
    print(f'  wrote {master_path(version)} ({master.n_obs} cells)')


def unbalanced_domain_coupling(
    cost: np.ndarray,
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    epsilon: float = 0.05,
    mass_penalty: float = 0.5,
    max_iterations: int = 500,
    tolerance: float = 1e-9,
) -> np.ndarray:
    """Solve entropic unbalanced OT with KL penalties on both marginals."""
    from scipy.special import logsumexp

    if cost.ndim != 2 or cost.shape != (len(source_mass), len(target_mass)):
        raise ValueError('Cost matrix and domain marginals have incompatible shapes.')
    if not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError('Domain transport costs must be finite and non-negative.')
    if (source_mass <= 0).any() or (target_mass <= 0).any():
        raise ValueError('Domain masses must be strictly positive.')
    if epsilon <= 0 or mass_penalty <= 0:
        raise ValueError('epsilon and mass_penalty must be strictly positive.')

    a = source_mass.astype(np.float64)
    b = target_mass.astype(np.float64)
    scale = float(np.median(cost[cost > 0])) if (cost > 0).any() else 1.0
    normalized_cost = cost / max(scale, 1e-12)
    log_kernel = -normalized_cost / epsilon
    tau = mass_penalty / (mass_penalty + epsilon)
    log_a, log_b = np.log(a), np.log(b)
    log_u = np.zeros_like(a)
    log_v = np.zeros_like(b)
    for _ in range(max_iterations):
        next_log_u = tau * (log_a - logsumexp(
            log_kernel + log_v[None, :], axis=1,
        ))
        next_log_v = tau * (log_b - logsumexp(
            log_kernel + next_log_u[:, None], axis=0,
        ))
        error = max(
            float(np.max(np.abs(next_log_u - log_u))),
            float(np.max(np.abs(next_log_v - log_v))),
        )
        log_u, log_v = next_log_u, next_log_v
        if error < tolerance:
            break
    return np.exp(log_u[:, None] + log_kernel + log_v[None, :])


_DOMAIN_UOT_CACHE: dict[tuple, tuple] = {}


def _sample_domain(
    values: np.ndarray,
    indices: np.ndarray,
    limit: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample at most `limit` cells of one domain, without replacement."""
    if not len(indices):
        raise ValueError('Cannot compare an empty spatial-domain population.')
    if len(indices) > limit:
        indices = rng.choice(indices, size=limit, replace=False)
    return values[indices]


def domain_distribution_cost(
    source_samples: list[np.ndarray],
    target_samples: list[np.ndarray],
) -> np.ndarray:
    """Biased squared-RBF-MMD costs between predicted and observed domains."""
    from scipy.spatial.distance import cdist

    pooled = np.concatenate(source_samples + target_samples, axis=0)
    rng = np.random.default_rng(0)
    if len(pooled) > 512:
        pooled = pooled[rng.choice(len(pooled), size=512, replace=False)]
    pair_distances = cdist(pooled, pooled)
    upper = pair_distances[np.triu_indices(len(pooled), k=1)]
    positive = upper[upper > 0]
    bandwidth = float(np.median(positive)) if len(positive) else 1.0
    denominator = 2.0 * bandwidth**2
    cost = np.empty((len(source_samples), len(target_samples)), dtype=np.float64)
    for i, source in enumerate(source_samples):
        source_kernel = np.exp(-cdist(source, source, 'sqeuclidean') / denominator)
        source_mean = float(source_kernel.mean())
        for j, target in enumerate(target_samples):
            target_kernel = np.exp(-cdist(target, target, 'sqeuclidean') / denominator)
            cross_kernel = np.exp(-cdist(source, target, 'sqeuclidean') / denominator)
            cost[i, j] = max(
                source_mean + float(target_kernel.mean())
                - 2.0 * float(cross_kernel.mean()),
                0.0,
            )
    return cost


def domain_transition(
    master: ad.AnnData,
    pair: tuple[float, float],
    dom_col: str,
    x_pred: np.ndarray | None = None,
    use_cache: bool = True,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Compare sampled domain distributions and return shares plus source loss.

    Pairwise costs use biased squared-RBF-MMD on at most 128 cells per domain.
    The unbalanced coupling caps the transition by both observed domain
    populations and reports the lost mass per source domain.

    x_pred: optional override of master.obsm['X_pred'] (the shuffled-input
    null passes a permuted copy); use_cache=False skips the runtime cache.
    """
    cfg = TRANSITION_METHODS['domain_uot']
    key = (id(master), pair, dom_col, 'domain_uot')
    if use_cache and key in _DOMAIN_UOT_CACHE:
        return _DOMAIN_UOT_CACHE[key]

    t_src, t_tgt = pair
    obs = master.obs
    time = obs['time'].to_numpy()
    pred_time = obs['pred_time'].to_numpy()
    source_rows = np.where(pred_time == t_tgt)[0]
    target_rows = np.where(time == t_tgt)[0]
    if not len(source_rows) or not len(target_rows):
        raise ValueError(f'{t_src} -> {t_tgt}: domain populations must be non-empty.')
    if not np.array_equal(source_rows, np.where(time == t_src)[0]):
        raise ValueError(
            f'{t_src} -> {t_tgt}: STORIES must provide one prediction per source cell.'
        )

    source_domains = sorted(np.unique(obs[dom_col].to_numpy()[source_rows]), key=int)
    target_domains = sorted(np.unique(obs[dom_col].to_numpy()[target_rows]), key=int)
    domain_values = obs[dom_col].to_numpy()
    source_values = np.asarray(master.obsm['X_pred'], dtype=np.float32) if x_pred is None else x_pred
    target_values = np.asarray(master.X, dtype=np.float32)
    rng = np.random.default_rng(0)
    limit = cfg['max_domain_cells']
    source_indices = [
        source_rows[domain_values[source_rows] == domain]
        for domain in source_domains
    ]
    target_indices = [
        target_rows[domain_values[target_rows] == domain]
        for domain in target_domains
    ]
    source_counts = [len(indices) for indices in source_indices]
    target_counts = [len(indices) for indices in target_indices]
    source_samples = [
        _sample_domain(source_values, indices, limit, rng)
        for indices in source_indices
    ]
    target_samples = [
        _sample_domain(target_values, indices, limit, rng)
        for indices in target_indices
    ]
    cost = domain_distribution_cost(source_samples, target_samples)
    source_mass = np.asarray(source_counts, dtype=np.float64)
    source_total = source_mass.sum()
    source_mass /= source_total
    target_mass = np.asarray(target_counts, dtype=np.float64) / source_total
    coupling = unbalanced_domain_coupling(
        cost,
        source_mass,
        target_mass,
        epsilon=cfg['epsilon'],
        mass_penalty=cfg['mass_penalty'],
    )
    row_totals = coupling.sum(axis=1)
    row_scale = np.minimum(
        1.0,
        np.divide(
            source_mass,
            row_totals,
            out=np.ones_like(source_mass),
            where=row_totals > 0,
        ),
    )
    coupling *= row_scale[:, None]
    column_totals = coupling.sum(axis=0)
    column_scale = np.minimum(
        1.0,
        np.divide(
            target_mass,
            column_totals,
            out=np.ones_like(target_mass),
            where=column_totals > 0,
        ),
    )
    coupling *= column_scale[None, :]
    row_shares = coupling / source_mass[:, None]
    lost = np.maximum(1.0 - row_shares.sum(axis=1), 0.0)
    matrix = np.column_stack([row_shares, lost])
    result = (matrix, source_domains, target_domains + [LOST_LABEL])
    if use_cache:
        _DOMAIN_UOT_CACHE[key] = result
    return result


def domain_uot_transition(
    master: ad.AnnData,
    pair: tuple[float, float],
    dom_col: str,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Population-level unbalanced OT transition for one time pair."""
    return domain_transition(master, pair, dom_col, 'domain_uot')


N_NULL = 100  # shuffled-input draws per pair for the null model


def null_path(version: str, domain_key: str, method: str) -> Path:
    return OUT_DIR / f'null_{version}_{domain_key}_{method}.npz'


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random permutation of range(n) with no fixed points (cyclic shift)."""
    if n <= 1:
        return np.arange(n)
    return (np.arange(n) + int(rng.integers(1, n))) % n


def prepare_null(version: str, domain_keys: list[str] | None = None) -> None:
    """Shuffled-input null model, precomputed per (version, domain_key, method).

    For every consecutive pair and each of N_NULL draws, the prediction of one
    real source cell is attached to another random source cell of the SAME
    timepoint (derangement, no fixed points), so the transition is computed
    from a "wrong input" while everything else — the source/target populations,
    their domain labels and the model itself — stays real. Saved: one stack
    (R, G_src, G_tgt) per pair; the threshold curve plots the mean ± sd of
    these draws as the reference.

    Requires the master h5ad (X, X_pred, obs); pairs without predictions are
    skipped with a warning.
    """
    master = ad.read_h5ad(master_path(version))
    time = master.obs['time'].to_numpy()
    pred_time = master.obs['pred_time'].to_numpy()
    X_pred = np.asarray(master.obsm['X_pred'], dtype=np.float32)
    domain_keys = domain_keys or list(DOMAIN_METHODS)
    dom_all = {
        domain_key: master.obs[f'domain_{domain_key}'].to_numpy()
        for domain_key in domain_keys
    }

    for domain_key in domain_keys:
        dom = dom_all[domain_key]
        method = 'domain_uot'
        arrays: dict[str, np.ndarray] = {}
        pairs: list[list[float]] = []
        for t_src, t_tgt in consecutive_pairs(time):
            rows = np.where(pred_time == t_tgt)[0]  # source cells (virtual)
            idx_src = np.where(time == t_src)[0]
            idx_tgt = np.where(time == t_tgt)[0]
            if len(rows) == 0:
                print(f'  null {domain_key}/{method} {t_src} -> {t_tgt}: skipped (no predictions)')
                continue
            assert np.array_equal(rows, idx_src), \
                f'{t_src} -> {t_tgt}: predictions must cover all source cells'
            src_domains = sorted(np.unique(dom[idx_src]), key=int)
            tgt_domains = sorted(np.unique(dom[idx_tgt]), key=int)
            k_src, k_tgt = len(src_domains), len(tgt_domains)
            rng = np.random.default_rng(0)  # fixed seed: reproducible null
            stack = np.empty((N_NULL, k_src, k_tgt), dtype=np.float32)
            for r in range(N_NULL):
                Xp = X_pred.copy()
                Xp[rows] = X_pred[rows][_derangement(len(rows), rng)]
                matrix, _, _ = domain_transition(
                    master, (t_src, t_tgt), f'domain_{domain_key}',
                    x_pred=Xp, use_cache=False,
                )
                stack[r] = matrix[:, :k_tgt]
            tag = f'{t_src}-{t_tgt}'
            arrays[f'T_{tag}'] = stack
            pairs.append([t_src, t_tgt])
            print(f'  null {domain_key}/{method} {t_src} -> {t_tgt}: {N_NULL} draws, '
                  f'T {k_src}x{k_tgt}')
        if not pairs:
            print(f'  null {domain_key}/{method}: no pairs prepared (missing predictions?)')
            continue
        np.savez(null_path(version, domain_key, method),
                 meta=json.dumps({'R': N_NULL, 'pairs': pairs}), **arrays)
        print(f'  wrote {null_path(version, domain_key, method)}')


def prepare(
    version: str | None = None,
    only: list[str] | None = None,
    domain_keys: list[str] | None = None,
) -> None:
    versions = [version] if version else list(STORIES_VERSIONS)
    methods = only or (['null'])
    if domain_keys and 'null' not in methods:
        raise ValueError('--domains can only be used when preparing the null model.')
    unknown_domain_key = set(domain_keys or ()) - set(DOMAIN_METHODS)
    if unknown_domain_key:
        raise ValueError(f'Unknown spatial-domain method(s): {sorted(unknown_domain_key)}')
    for v in versions:
        cfg = STORIES_VERSIONS[v]
        missing = [name for name in ('h5ad', 'predictions', 'stories_h5ad')
                   if not Path(cfg[name]).exists()]
        if missing:
            print(f'WARNING: skipping stories version {v}: missing '
                  f'{", ".join(missing)} in {DATA_DIR}')
            continue
        if not master_is_current(v):
            build_master(v)
        if 'null' in methods:
            print(f'[{v}] preparing shuffled-input null model ...')
            prepare_null(v, domain_keys)


# ============================================================================
# Dashboard state (loaded once at startup)
# ============================================================================

MASTERS: dict[str, ad.AnnData] = {}
PLANS: dict[tuple[str, str], dict] = {}
NULLS: dict[tuple[str, str, str], dict | None] = {}


def load_plans(version: str) -> dict:
    times = MASTERS[version].obs['time'].to_numpy()
    return {
        'kind': 'domain_uot',
        'pairs': consecutive_pairs(times),
        'arrays': {},
    }


def load_null(version: str, domain_key: str, method: str) -> dict | None:
    p = null_path(version, domain_key, method)
    if not p.exists():
        print(f'WARNING: no null model for {version}/{domain_key}/{method} — run '
              f'`prepare --only null`; the threshold curve will show the '
              f'observed curve only')
        return None
    z = np.load(p)
    meta = json.loads(str(z['meta']))
    return {'R': meta['R'],
            'T': {tuple(pp): z[f'T_{pp[0]}-{pp[1]}'] for pp in meta['pairs']}}


def load_everything() -> None:
    _DOMAIN_UOT_CACHE.clear()
    _SANKEY_CACHE.clear()
    _COMPOSITION_CACHE.clear()
    _JS_CACHE.clear()
    _GENE_CACHE.clear()
    _close_gene_h5()
    for v in STORIES_VERSIONS:
        cfg = STORIES_VERSIONS[v]
        missing = [name for name in ('h5ad', 'predictions', 'stories_h5ad')
                   if not Path(cfg[name]).exists()]
        if missing:
            print(f'WARNING: skipping stories version {v}: missing '
                  f'{", ".join(missing)} in {DATA_DIR}')
            continue
        if not master_is_current(v):
            build_master(v)
        MASTERS[v] = ad.read_h5ad(master_path(v))
        print(f'loaded master {v}: {MASTERS[v].n_obs} cells')
        master = MASTERS[v]
        cell_ids = master.obs_names.astype(str)
        for domain_key, config in DOMAIN_METHODS.items():
            column = f'domain_{domain_key}'
            if column in master.obs:
                continue
            domains = pd.read_csv(config['csv'], index_col='cell_id')
            values = domains[config['column']].reindex(cell_ids)
            if values.isna().any():
                missing = values.index[values.isna()].tolist()
                raise ValueError(
                    f'{domain_key}: missing domains for {len(missing)} cells in {v}; '
                    f'first missing ids: {missing[:5]}'
                )
            master.obs[column] = values.astype(int).astype(str).to_numpy()
            print(f'loaded {domain_key} domain labels into master {v}')
    for v in MASTERS:
        PLANS[(v, 'domain_uot')] = load_plans(v)
        print(f'loaded plans {v}/domain_uot: '
              f'{len(PLANS[(v, "domain_uot")]["pairs"])} pairs')
    for v in MASTERS:
        for sk in DOMAIN_METHODS:
            NULLS[(v, sk, 'domain_uot')] = load_null(v, sk, 'domain_uot')
            if NULLS[(v, sk, 'domain_uot')] is not None:
                print(f'loaded null {v}/{sk}/domain_uot: '
                      f'{len(NULLS[(v, sk, "domain_uot")]["T"])} pairs')


# ============================================================================
# Gene expression (option A: read on demand from the base h5ad)
# ============================================================================
# Gene expression access: single-column reads from the base h5ad. The file's
# X is a dense, UNCHUNKED 75870 x 10000 float64 matrix (~6 GB), so anndata's
# backed slicing (adata[:, gene]) would load the whole matrix into RAM. h5py
# reads only the requested column from disk instead.
# ============================================================================

_GENE_CACHE: dict[str, np.ndarray] = {}
_GENE_H5: h5py.File | None = None
_GENE_NAMES: list[str] | None = None


def _gene_h5() -> h5py.File | None:
    """Lazily open the base h5ad with h5py for single-column reads."""
    global _GENE_H5
    if _GENE_H5 is None:
        version = next(iter(STORIES_VERSIONS))
        path = Path(STORIES_VERSIONS[version]['h5ad'])
        if not path.exists():
            return None
        _GENE_H5 = h5py.File(path, 'r')
    return _GENE_H5


def _close_gene_h5() -> None:
    global _GENE_H5, _GENE_NAMES
    if _GENE_H5 is not None:
        _GENE_H5.close()
        _GENE_H5 = None
    _GENE_NAMES = None


def _gene_index(f: h5py.File) -> list[str]:
    """Gene names from the var index (categorical or plain)."""
    var_idx = f['var'].attrs.get('_index')
    if '__categories' in f['var'] and var_idx in f['var/__categories']:
        cats = [c.decode() if isinstance(c, bytes) else c
                for c in f['var/__categories'][var_idx][:]]
        codes = f[f'var/{var_idx}'][:]
        return [cats[c] for c in codes]
    raw = f[f'var/{var_idx}'][:]
    return [x.decode() if isinstance(x, bytes) else x for x in raw]


def gene_names() -> list[str]:
    """Gene names available in the base h5ad (empty when unavailable)."""
    global _GENE_NAMES
    if _GENE_NAMES is None:
        f = _gene_h5()
        _GENE_NAMES = _gene_index(f) if f is not None else []
    return _GENE_NAMES


def gene_values(version: str, gene: str) -> np.ndarray | None:
    """Expression of one gene, aligned to the master's cells (NaN when the
    gene or the base h5ad is unavailable). Values are cached per gene — the
    base h5ad is shared by every stories version, so the cache is version-
    independent."""
    if gene not in _GENE_CACHE:
        f = _gene_h5()
        if f is None:
            return None
        genes = gene_names()
        if gene not in genes:
            return None
        column = f['X'][:, genes.index(gene)]
        values = np.asarray(column, dtype=np.float32).ravel()
        master = MASTERS[version]
        _GENE_CACHE[gene] = pd.Series(values, index=master.obs_names.astype(str)) \
            .to_numpy(dtype=float)
    return _GENE_CACHE[gene]


# ============================================================================
# Aggregation: cell-level plan -> transition matrix + per-target mass
# ============================================================================


def domains_at(master: ad.AnnData, key: str, t: float) -> list[str]:
    s = master.obs.loc[master.obs['time'] == t, f'domain_{key}']
    return sorted(s.unique(), key=int)


def transition(plan: dict, master: ad.AnnData, pair: tuple[float, float],
               sel_src: np.ndarray, sel_tgt: np.ndarray, dom_col: str):
    """Aggregate the cell-level plan for the current selection.

    sel_src / sel_tgt: boolean masks over ALL master cells (False = not selected).
    Returns (T, src_domains, tgt_domains, w):
      T  (k_src x k_tgt) row-normalized, conditioned on both selections;
      w  (n_tgt,) fraction of the selected source mass received by each target
         cell of the pair (full population, masked to sel_tgt for display).
    """
    t_src, t_tgt = pair
    time = master.obs['time'].to_numpy()
    dom_all = master.obs[dom_col].to_numpy()
    src_domains = domains_at(master, dom_col.removeprefix('domain_'), t_src)
    tgt_domains = domains_at(master, dom_col.removeprefix('domain_'), t_tgt)
    tgt_pos = {d: j for j, d in enumerate(tgt_domains)}
    k_tgt = len(tgt_domains)

    full_matrix, src_domains, tgt_domains = domain_transition(
        master, pair, dom_col,
    )
    idx_src = np.where(time == t_src)[0]
    idx_tgt = np.where(time == t_tgt)[0]
    src_selected = sel_src[idx_src]
    tgt_selected = sel_tgt[idx_tgt]
    target_domain_values = dom_all[idx_tgt]
    source_domain_values = dom_all[idx_src]
    tgt_domain_positions = np.array([
        tgt_pos[domain] for domain in target_domain_values
    ])
    selected_fraction = np.zeros(k_tgt, dtype=np.float64)
    for j in range(k_tgt):
        members = tgt_domain_positions == j
        if members.any():
            selected_fraction[j] = float(tgt_selected[members].mean())
    T = full_matrix.copy()
    T[:, :k_tgt] *= selected_fraction[None, :]
    row_totals = T.sum(axis=1, keepdims=True)
    T = np.divide(T, row_totals, out=np.zeros_like(T), where=row_totals > 0)
    T[row_totals[:, 0] == 0, -1] = 1.0

    selected_counts = np.array([
        np.count_nonzero(src_selected & (source_domain_values == domain))
        for domain in src_domains
    ], dtype=np.float64)
    received_by_domain = selected_counts @ T[:, :k_tgt]
    w = np.zeros(len(idx_tgt), dtype=np.float64)
    for j in range(k_tgt):
        selected_members = (tgt_domain_positions == j) & tgt_selected
        if selected_members.any():
            w[selected_members] = (
                received_by_domain[j] / selected_members.sum()
            )

    w = w / max(w.sum(), 1e-12)
    return T, src_domains, tgt_domains, w


# Full-population transition for the sankey, cached per (version, domain_key, method,
# pair); the sankey is rebuilt from the cache on every callback.
_SANKEY_CACHE: dict[tuple, tuple] = {}
# Coherence-plot caches: composition fractions per (version, dom_col) and
# Jensen-Shannon distances per (version, dom_col) — both method-independent.
_COMPOSITION_CACHE: dict[tuple, dict] = {}
_JS_CACHE: dict[tuple, dict] = {}


def full_transition(version: str, domain_key: str, method: str, pair: tuple[float, float],
                    dom_col: str):
    """Transition matrix over the FULL populations of the pair (no selection
    conditioning) + full-population per-domain cell counts. The sankey shows
    this regardless of the current selections."""
    key = (version, domain_key, method, pair)
    if key not in _SANKEY_CACHE:
        master = MASTERS[version]
        obs = master.obs
        t_src, t_tgt = pair
        sel_src = (obs['time'] == t_src).to_numpy()
        sel_tgt = (obs['time'] == t_tgt).to_numpy()
        plan = PLANS.get((version, method))
        if plan is None:
            raise KeyError(
                f'{method} plans not prepared — run `prepare`')
        T, src_domains, tgt_domains, _ = transition(
            plan, master, pair, sel_src, sel_tgt, dom_col)
        dom_all = obs[dom_col].to_numpy()
        n_src = [int((sel_src & (dom_all == d)).sum()) for d in src_domains]
        real_target_domains = [
            d for d in tgt_domains if d != LOST_LABEL
        ]
        n_tgt = [
            int((sel_tgt & (dom_all == d)).sum())
            for d in real_target_domains
        ]
        if tgt_domains and tgt_domains[-1] == LOST_LABEL:
            lost_count = int(round(
                sum(T[i, -1] * n_src[i] for i in range(len(src_domains)))
            ))
            n_tgt.append(lost_count)
        _SANKEY_CACHE[key] = (T, src_domains, tgt_domains, n_src, n_tgt)
    return _SANKEY_CACHE[key]


# ============================================================================
# Export: domains CSV, composition JSON, transitions JSON
# ============================================================================

def export_domains_csv(dom_col: str, path: Path) -> None:
    """One row per (stories version, timepoint, spatial domain): cell count +
    cell-type composition (counts and fractions)."""
    rows = []
    for version in MASTERS:
        obs = MASTERS[version].obs
        times = sorted(np.unique(obs['time'].to_numpy()).tolist())
        for t in times:
            m_t = (obs['time'] == t).to_numpy()
            dom = obs[dom_col].to_numpy()[m_t]
            ann = obs['annotation'].astype(str).to_numpy()[m_t]
            for d in sorted(set(dom.tolist()), key=int):
                sel = dom == d
                counts = pd.Series(ann[sel]).value_counts()
                n = int(sel.sum())
                row = {'version': version, 'timepoint': t, 'domain': d,
                       'n_cells': n}
                for ct, c in counts.items():
                    row[f'n_{ct}'] = int(c)
                    row[f'frac_{ct}'] = float(c) / n
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f'  wrote {path}')


def export_composition_json(dom_col: str, path: Path) -> None:
    """Cell-type composition per (timepoint, spatial domain). Domains and cell
    counts are identical across stories versions, so the composition is
    written once, without a version level."""
    version = next(iter(MASTERS))
    obs = MASTERS[version].obs
    out: dict = {}
    for t in sorted(np.unique(obs['time'].to_numpy()).tolist()):
        m_t = (obs['time'] == t).to_numpy()
        dom = obs[dom_col].to_numpy()[m_t]
        ann = obs['annotation'].astype(str).to_numpy()[m_t]
        per_time = out.setdefault(f'{t}', {})
        for d in sorted(set(dom.tolist()), key=int):
            sel = dom == d
            counts = pd.Series(ann[sel]).value_counts()
            n = int(sel.sum())
            per_time[d] = {
                'n_cells': n,
                'composition': {
                    ct: {'count': int(c), 'fraction': float(c) / n}
                    for ct, c in counts.items()
                },
            }
    path.write_text(json.dumps(out, indent=2))
    print(f'  wrote {path}')


def export_transitions_json(path: Path) -> None:
    """Every transition matrix: transition method x stories version x pair.

    'general_structure_of_the_matrix' holds the per-pair information shared by
    every version and method (source/target domains and per-domain cell
    counts); 'matrices' holds only the matrix values per (method, version,
    pair). For unbalanced methods the matrix carries one extra last column,
    'lost': the lost source mass per source domain,
    lost_i = (1 - row_sum_i) * n_source_cells[i].
    """
    structure: dict = {}
    matrices: dict = {}
    for version in MASTERS:
        master = MASTERS[version]
        dom_col = f'domain_{DOMAIN_METHOD}'
        times = sorted(np.unique(master.obs['time'].to_numpy()).tolist())
        pairs = consecutive_pairs(times)
        for mk, cfg in TRANSITION_METHODS.items():
            try:
                per_pair = {}
                for pair in pairs:
                    T, src_domains, tgt_domains, n_src, n_tgt = full_transition(
                        version, DOMAIN_METHOD, mk, pair, dom_col)
                    t_src, t_tgt = pair
                    key = f'{t_src}->{t_tgt}'
                    if key not in structure:
                        has_lost = bool(tgt_domains) and tgt_domains[-1] == LOST_LABEL
                        structure[key] = {
                            'source_timepoint': t_src,
                            'target_timepoint': t_tgt,
                            'source_domains': list(src_domains),
                            'target_domains': list(
                                tgt_domains[:-1] if has_lost else tgt_domains),
                            'n_source_cells': [int(n) for n in n_src],
                            'n_target_cells': [int(n) for n in (
                                n_tgt[:-1] if has_lost else n_tgt)],
                        }
                    per_pair[key] = [[float(x) for x in row] for row in T]
                matrices.setdefault(mk, {})[version] = per_pair
            except (KeyError, ValueError) as exc:
                print(f'  WARNING: skipping {version}/{mk}: {exc}')
    out = {
        'notes': (
            'Rows are source domains (order: '
            'general_structure_of_the_matrix.<pair>.source_domains), '
            'row-normalized shares. Columns are target domains (order: '
            'general_structure_of_the_matrix.<pair>.target_domains); the '
            'unbalanced OT adds one extra last column "lost" holding the '
            'lost source mass per source domain: '
            'lost_i = (1 - row_sum_i) * n_source_cells[i].'
        ),
        'general_structure_of_the_matrix': structure,
        'matrices': {
            mk: {
                'label': cfg['label'],
                'versions': matrices.get(mk, {}),
            }
            for mk, cfg in TRANSITION_METHODS.items()
        },
    }
    path.write_text(json.dumps(out, indent=2))
    print(f'  wrote {path}')


def export_significant_transitions_json(dom_col: str, path: Path) -> None:
    """For every (stories version, pair), the transitions that are both strong
    (share >= 0.2) and JS-distant (distance >= 0.5) — the coherence table's
    strong / JS-distant quadrant — with everything needed to explore them.

    Uses only the default transition method (domain_uot). Structure:
    {version: {pair_key: {rank: entry}}} where pair_key is '{t_src}->{t_tgt}'
    and rank orders entries by decreasing share. Each entry carries the
    share and cells moved, the source/target domain cell counts and
    compositions, the mean spatial coordinates of both domains, and the
    target residual (how many target cells the transition matrix cannot
    explain — the sankey's 'new' pseudo-source).
    """
    method = next(iter(TRANSITION_METHODS))
    out: dict = {}
    for version in MASTERS:
        master = MASTERS[version]
        obs = master.obs
        times = sorted(np.unique(obs['time'].to_numpy()).tolist())
        pairs = consecutive_pairs(times)
        js = _js_distances(version, dom_col, pairs)
        comp = _composition_fractions(version, dom_col)
        cts = sorted(set(obs['annotation'].astype(str).unique().tolist()))
        spatial = master.obsm['spatial']
        time_arr = obs['time'].to_numpy()
        dom_arr = obs[dom_col].to_numpy()
        ann_arr = obs['annotation'].astype(str).to_numpy()
        centroids: dict[tuple[float, str], list[float]] = {}
        for t in times:
            m_t = time_arr == t
            for d in sorted(set(dom_arr[m_t].tolist()), key=int):
                sel = m_t & (dom_arr == d)
                centroids[(t, d)] = [
                    float(v) for v in spatial[sel].mean(axis=0)]
        per_version: dict = {}
        for pair in pairs:
            t_src, t_tgt = pair
            key = f'{t_src}->{t_tgt}'
            try:
                T, src_domains, tgt_domains, n_src, n_tgt = full_transition(
                    version, DOMAIN_METHOD, method, pair, dom_col)
            except (KeyError, ValueError) as exc:
                print(f'  WARNING: skipping {version}/{method}: {exc}')
                continue
            real_target_count = sum(d != LOST_LABEL for d in tgt_domains)
            shares = {
                (s, b): (float(T[i, j]), int(n_src[i]))
                for i, s in enumerate(src_domains)
                for j, b in enumerate(tgt_domains[:real_target_count])
            }
            entries: list[dict] = []
            for (s, b), (share, n_src_cells) in shares.items():
                if share < 0.2:
                    continue
                distance = js.get((t_src, s, b))
                if distance is None or not np.isfinite(distance) \
                        or distance < 0.5:
                    continue
                n_tgt_cells = int(((time_arr == t_tgt)
                                   & (dom_arr == b)).sum())
                src_counts = pd.Series(
                    ann_arr[(time_arr == t_src) & (dom_arr == s)]
                ).value_counts()
                tgt_counts = pd.Series(
                    ann_arr[(time_arr == t_tgt) & (dom_arr == b)]
                ).value_counts()
                target_residual = max(
                    n_tgt_cells - sum(
                        sh * n_src_k
                        for (s2, b2), (sh, n_src_k) in shares.items()
                        if b2 == b),
                    0.0)
                entries.append({
                    'source': s,
                    'target': b,
                    'js_distance': round(float(distance), 4),
                    'share': round(share, 4),
                    'cells_moved': int(round(share * n_src_cells)),
                    'n_cells_source': n_src_cells,
                    'n_cells_target': n_tgt_cells,
                    'comp_source': {
                        ct: {'count': int(src_counts.get(ct, 0)),
                             'fraction': round(
                                 float(comp[(t_src, s)][k]), 4)}
                        for k, ct in enumerate(cts)
                        if src_counts.get(ct, 0) > 0
                    },
                    'comp_target': {
                        ct: {'count': int(tgt_counts.get(ct, 0)),
                             'fraction': round(
                                 float(comp[(t_tgt, b)][k]), 4)}
                        for k, ct in enumerate(cts)
                        if tgt_counts.get(ct, 0) > 0
                    },
                    'centroid_source': centroids[(t_src, s)],
                    'centroid_target': centroids[(t_tgt, b)],
                    'target_residual': int(round(target_residual)),
                })
            if not entries:
                continue
            entries.sort(key=lambda e: (-e['share'], -e['js_distance']))
            per_version[key] = {
                f'#{rank + 1}': entry
                for rank, entry in enumerate(entries)
            }
        out[version] = per_version
    path.write_text(json.dumps(out, indent=2))
    print(f'  wrote {path}')


def export_data() -> None:
    """Write the four export files into OUT_DIR (always-on pipeline step)."""
    load_everything()
    if not MASTERS:
        raise RuntimeError(
            f'no stories version could be loaded from {DATA_DIR}: check that '
            f'{PREFIX}_processed_subsampled_stories_*{DATA_SUFFIX}.h5ad exist')
    dom_col = f'domain_{DOMAIN_METHOD}'
    export_domains_csv(dom_col,
                       OUT_DIR / f'{PREFIX}_spatial_domains{DATA_SUFFIX}.csv')
    export_composition_json(dom_col,
                            OUT_DIR / f'{PREFIX}_domain_composition{DATA_SUFFIX}.json')
    export_transitions_json(
        OUT_DIR / f'{PREFIX}_transitions{DATA_SUFFIX}.json')
    export_significant_transitions_json(
        dom_col,
        OUT_DIR / f'{PREFIX}_significant_transitions{DATA_SUFFIX}.json')


# ============================================================================
# Figures
# ============================================================================


def spatial_fig(master: ad.AnnData, t: float, dom_col: str, sel: np.ndarray,
                color_mode: str, w: np.ndarray | None, is_target: bool,
                point_size: int, color_all: bool = False) -> go.Figure:
    """Grey background (unselected) + colored overlay (selected).

    color_all=True skips the grey background and colors every cell of the
    timepoint instead (used by the duplicated all-cells panels).
    """
    obs = master.obs
    m_t = (obs['time'] == t).to_numpy()
    xy = np.asarray(master.obsm['spatial'])[m_t]
    sel_t = np.ones(int(m_t.sum()), bool) if color_all else sel[m_t]
    dom = obs[dom_col].to_numpy()[m_t]
    ann = obs['annotation'].to_numpy()[m_t]
    cid = obs.index.to_numpy()[m_t]

    fig = go.Figure()
    if not color_all:
        fig.add_trace(go.Scattergl(
            x=xy[~sel_t, 0], y=xy[~sel_t, 1], mode='markers',
            marker=dict(color=GREY, size=point_size), hoverinfo='skip', showlegend=False))

    if color_mode == 'received mass' and is_target and w is not None:
        wv = w[sel_t]
        pos = xy[sel_t]
        cmax = float(np.percentile(wv[wv > 0], 98)) if (wv > 0).any() else 1.0
        wv_str = np.array([f'{v:.2e}' for v in wv])
        fig.add_trace(go.Scattergl(
            x=pos[:, 0], y=pos[:, 1], mode='markers',
            marker=dict(color=wv, size=point_size, colorscale=SEQ_SCALE,
                        cmin=0, cmax=cmax, showscale=True,
                        colorbar=dict(title='mass frac', thickness=12)),
            customdata=np.stack([cid[sel_t], dom[sel_t], ann[sel_t], wv_str], axis=1),
            hovertemplate='%{customdata[0]}<br>domain %{customdata[1]}'
                          '<br>%{customdata[2]}<br>mass %{customdata[3]}'
                          '<extra></extra>',
            showlegend=False))
    elif color_mode == 'potential':
        pot = obs['potential'].to_numpy()[m_t]
        vmin, vmax = float(np.nanmin(pot)), float(np.nanmax(pot))
        fig.add_trace(go.Scattergl(
            x=xy[sel_t, 0], y=xy[sel_t, 1], mode='markers',
            marker=dict(color=pot[sel_t], size=point_size, colorscale=SEQ_SCALE,
                        cmin=vmin, cmax=vmax, showscale=True,
                        colorbar=dict(title='potential', thickness=12)),
            customdata=np.stack([cid[sel_t], dom[sel_t], ann[sel_t]], axis=1),
            hovertemplate='%{customdata[0]}<br>domain %{customdata[1]}'
                          '<br>%{customdata[2]}<extra></extra>',
            showlegend=False))
    else:
        col = dom if color_mode in ('domain', 'received mass') else ann
        groups = sorted(np.unique(col[sel_t]), key=lambda g: (int(g) if col is dom else g))
        # STATIC colours: domains by id (hot palette), cell types by name (cold
        # palette) — never dependent on the current selection.
        colors = {g: (domain_color(g) if col is dom else CT_COLORS.get(g, GREY))
                  for g in groups}
        for g in groups:
            mask = sel_t & (col == g)
            fig.add_trace(go.Scattergl(
                x=xy[mask, 0], y=xy[mask, 1], mode='markers',
                marker=dict(color=colors[g], size=point_size),
                name=f'{g} ({int(mask.sum())})', legendgroup=str(g),
                customdata=np.stack([cid[mask], dom[mask], ann[mask]], axis=1),
                hovertemplate='%{customdata[0]}<br>domain %{customdata[1]}'
                              '<br>%{customdata[2]}<extra></extra>'))

    kind = 'target' if is_target else 'source'
    title = f'{kind} t = {t} — {color_mode}' + (' — all cells' if color_all else '')
    fig.update_layout(title=title, height=FIG_H,
                      margin=dict(l=10, r=10, t=40, b=10), font=FONT,
                      template='plotly_white',
                      legend=dict(font=dict(size=9), itemsizing='constant'))
    fig.update_xaxes(range=X_LIM, showgrid=False, zeroline=False,
                     showline=False, showticklabels=False)
    fig.update_yaxes(range=Y_LIM, scaleanchor='x', scaleratio=1,
                     showgrid=False, zeroline=False, showline=False,
                     showticklabels=False)
    return fig


def sankey_fig(T, src_domains, tgt_domains, n_src, n_tgt, t_src, t_tgt,
               min_transition: float,
               unexplained_label: str = NEW_LABEL,
               mode: str = 'share') -> go.Figure:
    """Keep all flow values, hide links below the threshold.

    mode='share' thresholds each link by its share of the source row;
    mode='cells' thresholds by the expected number of cells the link carries."""
    def node_label(timepoint, domain, count):
        name = (
            domain if domain in (LOST_LABEL, NEW_LABEL, OTHER_LABEL)
            else f'd{domain}'
        )
        return f'{timepoint} · {name} ({count})'

    real_target_count = sum(domain != LOST_LABEL for domain in tgt_domains)
    incoming = np.asarray(n_src, dtype=np.float64) @ T[:, :real_target_count]
    target_residual = (
        np.maximum(np.asarray(n_tgt[:real_target_count]) - incoming, 0.0)
        if tgt_domains and tgt_domains[-1] == LOST_LABEL
        else np.zeros(real_target_count)
    )
    has_new = bool(target_residual.sum() > 0)
    source_labels = [node_label(t_src, d, n) for d, n in zip(src_domains, n_src)]
    source_colors = [domain_color(d) for d in src_domains]
    if has_new:
        source_labels.append(node_label(
            t_src, unexplained_label, int(round(target_residual.sum()))
        ))
        source_colors.append(domain_color(unexplained_label))
    labels = source_labels + \
             [node_label(t_tgt, d, n) for d, n in zip(tgt_domains, n_tgt)]
    # Same domain id → same colour on both sides (static hot palette).
    node_colors = source_colors + \
                  [domain_color(d) for d in tgt_domains]

    src_idx, tgt_idx, values, link_labels, link_colors = [], [], [], [], []
    for i, d in enumerate(src_domains):
        if n_src[i] == 0:
            continue
        row = T[i]
        for dp in range(len(row)):
            if row[dp] <= 0:
                continue
            v = n_src[i] * row[dp]
            src_idx.append(i)
            tgt_idx.append(len(source_labels) + int(dp))
            values.append(float(v))
            target_name = (
                tgt_domains[dp] if tgt_domains[dp] == LOST_LABEL
                else f'd{tgt_domains[dp]}'
            )
            link_labels.append(
                f'{target_name}: {row[dp]:.1%} ({v:.0f} cells)'
            )
            visible = (
                v >= min_transition if mode == 'cells'
                else row[dp] >= min_transition
            )
            link_colors.append(
                'rgba(0, 0, 0, 0.25)'
                if visible else 'rgba(0, 0, 0, 0)'
            )

    if has_new:
        new_source = len(src_domains)
        for j, residual in enumerate(target_residual):
            if residual <= 0:
                continue
            src_idx.append(new_source)
            tgt_idx.append(len(source_labels) + j)
            values.append(float(residual))
            link_labels.append(
                f'{unexplained_label}: {residual:.0f} cells'
            )
            residual_share = residual / max(n_tgt[j], 1)
            visible = (
                residual >= min_transition if mode == 'cells'
                else residual_share >= min_transition
            )
            link_colors.append(
                'rgba(0, 0, 0, 0.25)'
                if visible else 'rgba(0, 0, 0, 0)'
            )

    fig = go.Figure(go.Sankey(
        arrangement='snap',
        node=dict(label=labels, color=node_colors, pad=10, thickness=14),
        link=dict(source=src_idx, target=tgt_idx, value=values, label=link_labels,
                  color=link_colors)))
    sankey_height = max(
        FIG_H, 42 * max(len(source_labels), len(tgt_domains), 1) + 120,
    )
    threshold_text = (
        f'{min_transition:.0f} cells' if mode == 'cells'
        else f'{min_transition:.0%}'
    )
    fig.update_layout(title=f'{t_src} → {t_tgt} (links ≥ {threshold_text})',
                      height=sankey_height,
                      margin=dict(l=10, r=10, t=40, b=10), font=FONT,
                      template='plotly_white')
    return fig


def transition_heatmap_fig(T, src_domains, tgt_domains, n_src, t_src, t_tgt,
                           min_transition: float, mode: str = 'share') -> go.Figure:
    """Heatmap of the full-population transition matrix: source domains as
    rows, target domains as columns. Colour follows the display mode (share or
    expected cells); cells below the threshold are dimmed, hover always shows
    both quantities."""
    def dom_name(d):
        return d if d in (LOST_LABEL, NEW_LABEL, OTHER_LABEL) else f'd{d}'

    z = np.asarray(T, dtype=float)
    expected = np.asarray(n_src, dtype=float)[:, None] * z
    values = expected if mode == 'cells' else z
    visible = values >= min_transition
    zmax = max(float(values.max()), 1e-12) if values.size else 1.0
    x_labels = [dom_name(d) for d in tgt_domains]
    y_labels = [dom_name(d) for d in src_domains]
    hover = [
        [
            f'{y_labels[i]} → {x_labels[j]}<br>'
            f'share: {z[i, j]:.1%} · expected: {expected[i, j]:.0f} cells'
            + ('' if visible[i, j] else '<br>(below threshold)')
            for j in range(z.shape[1])
        ]
        for i in range(z.shape[0])
    ]

    fig = go.Figure()
    # dim layer for below-threshold cells, bright layer for the rest
    fig.add_trace(go.Heatmap(
        z=np.where(visible, np.nan, values), x=x_labels, y=y_labels,
        zmin=0, zmax=zmax, colorscale=[[0, '#f1f1f1'], [1, '#d4d4d4']],
        showscale=False, opacity=0.7,
        text=hover, hovertemplate='%{text}<extra></extra>'))
    fig.add_trace(go.Heatmap(
        z=np.where(visible, values, np.nan), x=x_labels, y=y_labels,
        zmin=0, zmax=zmax, colorscale='Viridis',
        colorbar=dict(title='cells' if mode == 'cells' else 'share', thickness=12),
        text=hover, hovertemplate='%{text}<extra></extra>'))
    threshold_text = (
        f'{min_transition:.0f} cells' if mode == 'cells' else f'{min_transition:.0%}'
    )
    fig.update_layout(
        title=f'{t_src} → {t_tgt} transition matrix (≥ {threshold_text})',
        height=FIG_H, margin=dict(l=10, r=10, t=40, b=40), font=FONT,
        template='plotly_white')
    fig.update_xaxes(title_text=f'target (t = {t_tgt})', side='bottom')
    fig.update_yaxes(title_text=f'source (t = {t_src})', autorange='reversed')
    return fig


def threshold_curve_fig(version: str, domain_key: str, method: str, dom_col: str,
                        pair: tuple[float, float]) -> go.Figure:
    """ONE curve for the whole version/domain_key/method: the mean over all
    consecutive pairs of f(t) = #(domains with best transition > t) / #domains,
    compared with the precomputed shuffled-input null (the prediction of one
    real source cell is attached to another random source cell of the same
    timepoint, N_NULL repeats — mean ± sd across draws, averaged over pairs).
    Per-pair AUCs (observed and null) are kept in the hover; the title shows
    both mean AUCs."""
    master = MASTERS[version]
    times = sorted(master.obs['time'].unique().tolist())
    grid = np.linspace(0.0, 1.0, 201)
    null = NULLS.get((version, domain_key, method))
    fs, aucs, labels = [], [], []
    f_null, s_null, auc_null = [], [], []
    for t_src, t_tgt in consecutive_pairs(times):
        T, src_domains, target_domains, _, _ = full_transition(
            version, domain_key, method, (t_src, t_tgt), dom_col)
        if len(src_domains) == 0 or T.size == 0:
            continue
        real_target_count = sum(d != LOST_LABEL for d in target_domains)
        best = T[:, :real_target_count].max(axis=1)
        f = np.array([(best > t).mean() for t in grid])
        fs.append(f)
        aucs.append(float(np.trapz(f, grid)))
        lab = f'{t_src} → {t_tgt}: AUC {aucs[-1]:.2f}'
        if null is not None and (t_src, t_tgt) in null['T']:
            Tr = null['T'][(t_src, t_tgt)]              # (R, k_src, k_tgt)
            best_r = Tr.max(axis=2)                     # (R, k_src)
            fr = (best_r[:, :, None] > grid[None, None, :]).mean(axis=1)
            f_null.append(fr.mean(axis=0))
            s_null.append(fr.std(axis=0))
            auc_null.append(float(np.trapz(f_null[-1], grid)))
            lab += f' (null {auc_null[-1]:.2f})'
        labels.append(lab)
    if not fs:
        return go.Figure().update_layout(
            title='no transition data', font=FONT, template='plotly_white')
    f_mean = np.mean(fs, axis=0)
    mean_auc = float(np.mean(aucs))
    title = f'P(best transition > t), mean over {len(fs)} pairs — AUC {mean_auc:.2f}'
    fig = go.Figure()
    if f_null:
        f_n = np.mean(f_null, axis=0)
        s_n = np.mean(s_null, axis=0)
        title += f' vs shuffled-input null {float(np.mean(auc_null)):.2f}'
        fig.add_trace(go.Scatter(
            x=np.concatenate([grid, grid[::-1]]),
            y=np.concatenate([f_n + s_n, (f_n - s_n)[::-1]]),
            fill='toself', fillcolor='rgba(127,127,127,0.15)',
            line=dict(width=0), hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(
            x=grid, y=f_n, mode='lines',
            name=f'shuffled-input null (mean of {null["R"]} draws)',
            line=dict(width=2, color='#7F7F7F', dash='dash'),
            hovertemplate='threshold %{x:.2f} → null %{y:.1%}<extra></extra>'))
    hover = ['<br>'.join(labels)] * len(grid)
    fig.add_trace(go.Scatter(
        x=grid, y=f_mean, mode='lines', name=f'observed ({method})',
        line=dict(width=3, color='#D62728'),
        customdata=hover,
        hovertemplate='threshold %{x:.2f} → %{y:.1%} of domains'
                      '<extra>%{customdata}</extra>'))
    fig.update_layout(
        title=title,
        xaxis=dict(title='threshold t', range=[0, 1]),
        yaxis=dict(title='fraction of domains', range=[0, 1.02], tickformat='.0%'),
        height=FIG_H, margin=dict(l=10, r=10, t=40, b=10), font=FONT,
        template='plotly_white', showlegend=True,
        legend=dict(font=dict(size=10)))
    return fig


def _composition_fractions(version: str, dom_col: str) -> dict[tuple[float, str], np.ndarray]:
    """Cell-type composition fractions per (timepoint, domain), over the sorted
    union of all cell types of the version (same convention as the notebook:
    missing cell types count as 0). Cached per (version, dom_col)."""
    cached = _COMPOSITION_CACHE.get((version, dom_col))
    if cached is not None:
        return cached
    master = MASTERS[version]
    obs = master.obs
    cts = sorted(set(obs['annotation'].astype(str).unique().tolist()))
    ct_index = {ct: k for k, ct in enumerate(cts)}
    out: dict[tuple[float, str], np.ndarray] = {}
    for t in sorted(np.unique(obs['time'].to_numpy()).tolist()):
        m_t = (obs['time'] == t).to_numpy()
        dom = obs[dom_col].to_numpy()[m_t]
        ann = obs['annotation'].astype(str).to_numpy()[m_t]
        for d in sorted(set(dom.tolist()), key=int):
            sel = dom == d
            counts = pd.Series(ann[sel]).value_counts()
            vec = np.zeros(len(cts), dtype=float)
            for ct, c in counts.items():
                vec[ct_index[ct]] = float(c)
            out[(t, d)] = vec / vec.sum()
    _COMPOSITION_CACHE[(version, dom_col)] = out
    return out


def _js_distances(version: str, dom_col: str,
                  pairs: list[tuple[float, float]]) -> dict[tuple[float, str, str], float]:
    """Jensen-Shannon distance (base 2) between the compositions of the source
    and target domains of each transition, cached per (version, dom_col) — the
    distances do not depend on the transition method."""
    cache_key = (version, dom_col)
    cached = _JS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    from scipy.spatial.distance import jensenshannon
    comp = _composition_fractions(version, dom_col)
    out: dict[tuple[float, str, str], float] = {}
    for t_src, t_tgt in pairs:
        src_domains = domains_at(MASTERS[version], dom_col.removeprefix('domain_'), t_src)
        tgt_domains = domains_at(MASTERS[version], dom_col.removeprefix('domain_'), t_tgt)
        for s in src_domains:
            for b in tgt_domains:
                out[(t_src, s, b)] = float(jensenshannon(
                    comp[(t_src, s)], comp[(t_tgt, b)], base=2))
    _JS_CACHE[cache_key] = out
    return out


def _coherence_data(version: str, domain_key: str, method: str, dom_col: str,
                    frac_min: float):
    """Shared data for the transition-coherence figure and its table: every
    (source domain, real target domain) transition with share >= show_min as
    (pair, share, distance, cells moved), split into weak (share < frac_min)
    and strong points, each carrying its pair's legend colour."""
    master = MASTERS[version]
    times = sorted(master.obs['time'].unique().tolist())
    pairs = consecutive_pairs(times)
    js = _js_distances(version, dom_col, pairs)
    show_min = 0.01
    palette = px.colors.qualitative.Plotly
    rows = []        # (pair, share, distance, cells moved) for every transition
    weak_pts = []    # (pair, src dom, tgt dom, share, distance, cells, colour)
    strong_pts = []  # same, for share >= frac_min
    for pair_index, pair in enumerate(pairs):
        T, src_domains, tgt_domains, n_src, _ = full_transition(
            version, domain_key, method, pair, dom_col)
        if len(src_domains) == 0 or T.size == 0:
            continue
        real_target_count = sum(d != LOST_LABEL for d in tgt_domains)
        t_src, t_tgt = pair
        color = palette[pair_index % len(palette)]
        for i, s in enumerate(src_domains):
            for j, b in enumerate(tgt_domains[:real_target_count]):
                x = float(T[i, j])
                if x < show_min:
                    continue
                y = js.get((t_src, s, b))
                if y is None or not np.isfinite(y):
                    continue
                moved = x * float(n_src[i])
                rows.append((pair, x, y, moved))
                pt = (pair, s, b, x, y, moved, color)
                (strong_pts if x >= frac_min else weak_pts).append(pt)
    return pairs, rows, weak_pts, strong_pts


def coherence_fig(version: str, domain_key: str, method: str, dom_col: str,
                  frac_min: float, dist_max: float) -> go.Figure:
    """Transition coherence: for every pair and every (source domain, real
    target domain) transition with share >= show_min, one dot at
    (share, Jensen-Shannon distance between the source and target domain
    compositions). Dots are coloured by timepoint pair; weak transitions
    (share < frac_min) are small and faded, strong ones are disks whose area
    is proportional to the number of cells they move (reference sizes shown
    in the legend; legend entries toggle their pair's dots). The blue region
    marks strong transitions whose compositions are too different
    (distance > dist_max); it and the blue threshold lines are the only
    elements extending past the [0, 1] axes — there is no grid, and the axis
    lines stop at 0 and 1. Per-area transition counts live in the table
    beside the plot (coherence_table), not in the figure itself."""
    pairs, rows, weak_pts, strong_pts = _coherence_data(
        version, domain_key, method, dom_col, frac_min)
    fig = go.Figure()
    if not rows:
        return go.Figure().update_layout(
            title='transition coherence — no transitions above '
                  f'{show_min:.0%}', height=FIG_H,
            margin=dict(l=10, r=10, t=40, b=10), font=FONT,
            template='plotly_white')
    # weak dots first (drawn behind), fixed small size; each pair's dots
    # share a legendgroup with its legend entry so clicking the entry
    # toggles them
    for pair, s, b, x, y, moved, color in weak_pts:
        t_src, t_tgt = pair
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode='markers',
            legendgroup=f'{t_src} → {t_tgt}',
            marker=dict(size=4, color=color, opacity=0.3),
            customdata=[moved],
            hovertemplate=(f'{t_src} → {t_tgt} · {s} → {b}<br>'
                           'share %{x:.1%} · distance %{y:.2f}<extra></extra>'),
            showlegend=False))
    # strong disks: area ∝ cells moved; largest drawn first so the small
    # ones stay visible on top
    n_ref = max(r[3] for r in rows) or 1.0
    for pair, s, b, x, y, moved, color in sorted(strong_pts, key=lambda p: -p[5]):
        t_src, t_tgt = pair
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode='markers',
            legendgroup=f'{t_src} → {t_tgt}',
            marker=dict(size=DOT_DMAX * (moved / n_ref) ** 0.5,
                        color=color, opacity=0.9,
                        line=dict(width=1, color='black')),
            customdata=[moved],
            hovertemplate=(f'{t_src} → {t_tgt} · {s} → {b}<br>'
                           'share %{x:.1%} · distance %{y:.2f}<br>'
                           '%{customdata:,.0f} cells moved<extra></extra>'),
            showlegend=False))
    # one uniform legend entry per plotted pair, then the weak marker
    palette = px.colors.qualitative.Plotly
    plotted = {p[0] for p in strong_pts} | {p[0] for p in weak_pts}
    for pair_index, pair in enumerate(pairs):
        if pair not in plotted:
            continue
        t_src, t_tgt = pair
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers',
            legendgroup=f'{t_src} → {t_tgt}',
            marker=dict(size=8, color=palette[pair_index % len(palette)],
                        line=dict(width=1, color='black')),
            name=f'{t_src} → {t_tgt}', showlegend=True))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode='markers',
        marker=dict(size=4, color='#BBBBBB'),
        name=f'share < {frac_min:.0%}', showlegend=True))
    # size legend: reference disks sharing the data-dot size scale
    for n in (100, 500, 1000):
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(size=DOT_DMAX * (n / n_ref) ** 0.5,
                        color='white', line=dict(width=1, color='black')),
            name=f'{n:,} cells', showlegend=True))
    fig.add_shape(type='rect', x0=frac_min, x1=1.02, y0=dist_max, y1=1.0,
                  fillcolor='rgba(31,119,180,0.08)', line=dict(width=0),
                  layer='below')
    fig.add_hline(y=dist_max, line=dict(color='#1F77B4', width=1, dash='dash'))
    fig.add_vline(x=frac_min, line=dict(color='#1F77B4', width=1, dash='dash'))
    # axis lines stop at 0/1; no grid anywhere
    fig.add_shape(type='line', x0=0, x1=1.0, y0=0, y1=0,
                  line=dict(color='#444', width=1), layer='below')
    fig.add_shape(type='line', x0=0, x1=0, y0=0, y1=1.0,
                  line=dict(color='#444', width=1), layer='below')
    fig.update_layout(
        title=(f'transition coherence — {method} · blue region: share ≥ '
               f'{frac_min:.0%} and distance > {dist_max}'),
        xaxis=dict(title='% of source-domain cells mapped to target',
                   range=[0, 1.02], tickformat='.0%',
                   showgrid=False, zeroline=False),
        yaxis=dict(title='composition distance (Jensen–Shannon, base 2)',
                   range=[0, 1.0], tickvals=[0, 0.25, 0.5, 0.75, 1.0],
                   showgrid=False, zeroline=False),
        height=FIG_H + 40, margin=dict(l=10, r=10, t=40, b=40),
        font={**FONT, 'size': 10},
        template='plotly_white',
        legend=dict(title=dict(text='transition<br>dot area ∝ cells moved',
                               font=dict(size=9)), font=dict(size=9)))
    return fig


def conserved_fig(version: str, domain_key: str, method: str, dom_col: str,
                  thresh: float, mode: str = 'share') -> go.Figure:
    """Conserved domain chains: a chain is a path of domains across consecutive
    timepoints where each step's transition probability >= thresh. Every
    above-threshold edge is followed and chains may start at any timepoint;
    one row per chain, markers labelled with the domain id at each timepoint.
    mode='cells' thresholds each step by the expected number of cells the edge
    carries instead of the probability."""
    master = MASTERS[version]
    times = sorted(master.obs['time'].unique().tolist())
    pairs = consecutive_pairs(times)
    # per-pair full transitions, cached via full_transition
    trans = {p: full_transition(version, domain_key, method, p, dom_col)
             for p in pairs}

    # Chains follow EVERY above-threshold edge (not just the argmax): from each
    # domain at t, all targets d' with P(d -> d') >= thresh continue the chain.
    # Chains may START at any timepoint, even when no domain at the previous
    # timepoint feeds the first domain above the threshold.
    # Domain labels are kept in their native type (strings, as stored in obs)
    # so the membership tests against src_d / tgt_d work; chains spanning
    # >= 3 timepoints are kept, and suffixes of longer chains are dropped
    # (they are already covered by that longer chain).
    chains: list[list[tuple[float, str]]] = []
    for k0 in range(len(pairs)):
        for d0 in trans[pairs[k0]][1]:
            stack = [[(times[k0], d0)]]
            while stack:
                chain = stack.pop()
                cur = chain[-1][1]
                k = k0 + len(chain) - 1
                if k >= len(pairs):
                    chains.append(chain)
                    continue
                T, src_d, tgt_d, n_src_d, _ = trans[pairs[k]]
                if cur not in src_d:
                    chains.append(chain)
                    continue
                i = src_d.index(cur)
                real_target_domains = [
                    domain for domain in tgt_d if domain != LOST_LABEL
                ]
                target_probs = T[i, :len(real_target_domains)]
                # share mode: threshold the probability; cells mode: threshold
                # the expected number of cells the edge carries.
                edge_values = (
                    target_probs * n_src_d[i] if mode == 'cells' else target_probs
                )
                nxt = [(real_target_domains[j], float(target_probs[j]))
                       for j in np.where(edge_values >= thresh)[0]]
                if not nxt:
                    chains.append(chain)
                    continue
                for d_next, _ in nxt:
                    stack.append(chain + [(times[k + 1], d_next)])
    # Keep only chains spanning >= 3 timepoints; drop suffixes of longer chains.
    chains = [ch for ch in chains if len(ch) >= 3]
    uniq: list[list[tuple[float, str]]] = []
    for ch in chains:
        if not any(len(ch) < len(u) and ch == u[-len(ch):] for u in uniq):
            uniq.append(ch)
    chains = uniq

    fig = go.Figure()
    for ci, ch in enumerate(chains):
        xs = [t for t, _ in ch]
        ys = [ci] * len(ch)
        labels = [f'd{d}' for _, d in ch]
        k0 = times.index(ch[0][0])
        probs = []
        for k in range(len(ch) - 1):
            T, src_d, tgt_d, _, _ = trans[pairs[k0 + k]]
            i = src_d.index(ch[k][1])
            j = tgt_d.index(ch[k + 1][1])
            probs.append(T[i, j])
        hover = [f't = {t}<br>domain d{d}' for t, d in ch]
        for k in range(len(ch) - 1):
            hover[k] += f'<br>→ next: P = {probs[k]:.2f}'
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode='lines+markers+text',
            text=labels, textposition='top center', textfont=dict(size=10),
            marker=dict(size=14, color=domain_color(ch[0][1]),
                        line=dict(width=1, color='white')),
            line=dict(width=2, color=domain_color(ch[0][1])),
            name=f'chain {ci + 1} (d{ch[0][1]}@{ch[0][0]})',
            customdata=hover,
            hovertemplate='%{customdata}<extra></extra>',
            hoverinfo='text'))
    threshold_text = (
        f'≥ {thresh:.0f} cells' if mode == 'cells' else f'P ≥ {thresh:.2f}'
    )
    fig.update_layout(
        title=f'Conserved domain chains ({threshold_text} at each step) — '
              f'{len(chains)} chains',
        xaxis=dict(title='timepoint', tickvals=times, ticktext=[str(t) for t in times]),
        yaxis=dict(title='chain', autorange='reversed',
                   tickvals=list(range(len(chains))),
                   ticktext=[f'#{i + 1}' for i in range(len(chains))]),
        height=max(FIG_H, 60 * max(len(chains), 1) + 80),
        margin=dict(l=10, r=10, t=40, b=10), font=FONT,
        template='plotly_white', showlegend=False)
    return fig


def composition_fig(master: ad.AnnData, t: float, dom_col: str, sel: np.ndarray,
                    title: str, ct_colors: dict[str, str]) -> go.Figure:
    """Stacked bars: cell-type composition of each selected domain at one
    timepoint."""
    obs = master.obs
    m_t = (obs['time'] == t).to_numpy()
    keep = m_t & sel
    dom = obs[dom_col].to_numpy()[keep]
    ann = obs['annotation'].to_numpy()[keep]
    ct = pd.crosstab(pd.Series(dom), pd.Series(ann))
    doms = sorted(ct.index, key=int)
    frac = ct.div(ct.sum(axis=1), axis=0)

    fig = go.Figure()
    for c in sorted(ct.columns):
        counts = ct[c].reindex(doms).to_numpy()
        fig.add_trace(go.Bar(
            x=doms, y=frac[c].reindex(doms).to_numpy(), name=c,
            marker_color=ct_colors.get(c, GREY),
            customdata=np.stack([np.full(len(doms), c), counts.astype(str)], axis=1),
            hovertemplate='%{customdata[0]}: %{y:.1%} (%{customdata[1]} cells)'
                          '<extra></extra>'))
    fig.update_layout(barmode='stack', title=title, height=FIG_H,
                      margin=dict(l=10, r=10, t=40, b=10), font=FONT,
                      template='plotly_white', bargap=0.1,
                      legend=dict(font=dict(size=9), x=1.0, y=1.0,
                                  xanchor='left', yanchor='top'),
                      yaxis=dict(range=[0, 1], tickformat='.0%'),
                      xaxis=dict(title='domain', categoryorder='array',
                                 categoryarray=doms))
    return fig


def gene_fig(master: ad.AnnData, t: float, gene: str, dom_col: str,
             sel: np.ndarray, point_size: int) -> go.Figure:
    """Expression of one gene at one timepoint: grey unselected + colored
    overlay of the selected cells (Viridis, colorbar titled with the gene).
    No legend — the colorbar carries the gene name."""
    values = gene_values(next(iter(MASTERS)), gene) if MASTERS else None
    if values is None:
        return empty_figure(f'{gene or "gene"} @ t = {t} — gene not available')
    obs = master.obs
    m_t = (obs['time'] == t).to_numpy()
    xy = np.asarray(master.obsm['spatial'])[m_t]
    sel_t = sel[m_t]
    v = values[m_t]
    cid = obs.index.to_numpy()[m_t]
    dom = obs[dom_col].to_numpy()[m_t]
    ann = obs['annotation'].to_numpy()[m_t]

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=xy[~sel_t, 0], y=xy[~sel_t, 1], mode='markers',
        marker=dict(color=GREY, size=point_size), hoverinfo='skip',
        showlegend=False))
    fig.add_trace(go.Scattergl(
        x=xy[sel_t, 0], y=xy[sel_t, 1], mode='markers',
        marker=dict(color=v[sel_t], size=point_size, colorscale='Viridis',
                    cmin=float(np.nanmin(v)), cmax=float(np.nanmax(v)),
                    showscale=True,
                    colorbar=dict(title=gene, thickness=12)),
        customdata=np.stack([cid[sel_t], dom[sel_t], ann[sel_t],
                             v[sel_t]], axis=1),
        hovertemplate='%{customdata[0]}<br>domain %{customdata[1]}'
                      '<br>%{customdata[2]}<br>%{customdata[3]}: %{customdata[4]:.2f}'
                      '<extra></extra>',
        showlegend=False))
    fig.update_layout(title=f'{gene} @ t = {t}', height=FIG_H,
                      margin=dict(l=10, r=10, t=40, b=10), font=FONT,
                      template='plotly_white')
    fig.update_xaxes(range=X_LIM, showgrid=False, zeroline=False,
                     showline=False, showticklabels=False)
    fig.update_yaxes(range=Y_LIM, scaleanchor='x', scaleratio=1,
                     showgrid=False, zeroline=False, showline=False,
                     showticklabels=False)
    return fig


def cme_fig(master: ad.AnnData, t: float, dom_col: str, sel: np.ndarray,
            point_size: int) -> go.Figure:
    """Spatial scatter coloured by the cross-method entropy (CME): high values
    mark the cells that are the least representative of their spatial domain.
    Grey = unselected cells of the timepoint."""
    if 'cme' not in master.obs.columns:
        return empty_figure(f'CME @ t = {t} — no CME values available')
    obs = master.obs
    m_t = (obs['time'] == t).to_numpy()
    xy = np.asarray(master.obsm['spatial'])[m_t]
    sel_t = sel[m_t]
    v = obs['cme'].to_numpy()[m_t]
    cid = obs.index.to_numpy()[m_t]
    dom = obs[dom_col].to_numpy()[m_t]
    ann = obs['annotation'].to_numpy()[m_t]

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=xy[~sel_t, 0], y=xy[~sel_t, 1], mode='markers',
        marker=dict(color=GREY, size=point_size), hoverinfo='skip',
        showlegend=False))
    fig.add_trace(go.Scattergl(
        x=xy[sel_t, 0], y=xy[sel_t, 1], mode='markers',
        marker=dict(color=v[sel_t], size=point_size, colorscale='Viridis',
                    cmin=float(np.nanmin(v)), cmax=float(np.nanmax(v)),
                    showscale=True,
                    colorbar=dict(title='CME', thickness=12)),
        customdata=np.stack([cid[sel_t], dom[sel_t], ann[sel_t],
                             v[sel_t]], axis=1),
        hovertemplate='%{customdata[0]}<br>domain %{customdata[1]}'
                      '<br>%{customdata[2]}<br>CME: %{customdata[3]:.3f}'
                      '<extra></extra>',
        showlegend=False))
    fig.update_layout(title=f'CME @ t = {t}', height=FIG_H,
                      margin=dict(l=10, r=10, t=40, b=10), font=FONT,
                      template='plotly_white')
    fig.update_xaxes(range=X_LIM, showgrid=False, zeroline=False,
                     showline=False, showticklabels=False)
    fig.update_yaxes(range=Y_LIM, scaleanchor='x', scaleratio=1,
                     showgrid=False, zeroline=False, showline=False,
                     showticklabels=False)
    return fig


def chains_for(version: str, domain_key: str, method: str,
               threshold: float, mode: str = 'share') -> list[list[tuple[float, str]]]:
    master = MASTERS[version]
    times = sorted(master.obs['time'].unique().tolist())
    pairs = consecutive_pairs(times)
    dom_col = f'domain_{domain_key}'
    transitions = {
        pair: full_transition(version, domain_key, method, pair, dom_col)
        for pair in pairs
    }
    chains: list[list[tuple[float, str]]] = []
    for start_index, pair in enumerate(pairs):
        for first_domain in transitions[pair][1]:
            stack = [[(times[start_index], first_domain)]]
            while stack:
                chain = stack.pop()
                current_domain = chain[-1][1]
                pair_index = start_index + len(chain) - 1
                if pair_index >= len(pairs):
                    chains.append(chain)
                    continue
                matrix, source_domains, target_domains, source_counts, _ = transitions[
                    pairs[pair_index]
                ]
                target_domains = [
                    domain for domain in target_domains if domain != LOST_LABEL
                ]
                if current_domain not in source_domains:
                    chains.append(chain)
                    continue
                row = source_domains.index(current_domain)
                # share mode: threshold the transition probability; cells mode:
                # threshold the expected number of cells the edge carries.
                edge_values = (
                    matrix[row, :len(target_domains)] * source_counts[row]
                    if mode == 'cells' else matrix[row, :len(target_domains)]
                )
                next_domains = [
                    (target_domains[j], float(edge_values[j]))
                    for j in np.where(edge_values >= threshold)[0]
                ]
                if not next_domains:
                    chains.append(chain)
                    continue
                for next_domain, _ in next_domains:
                    stack.append(chain + [(times[pair_index + 1], next_domain)])

    chains = [chain for chain in chains if len(chain) >= 3]
    unique: list[list[tuple[float, str]]] = []
    for chain in chains:
        if not any(
            len(chain) < len(existing) and chain == existing[-len(chain):]
            for existing in unique
        ):
            unique.append(chain)
    return unique


def chain_value(chain: list[tuple[float, str]]) -> str:
    return json.dumps([[time, domain] for time, domain in chain])


def chain_label(index: int, chain: list[tuple[float, str]]) -> str:
    path = ' → '.join(f'{time}: d{domain}' for time, domain in chain)
    return f'#{index + 1} · {path}'


def empty_figure(title: str) -> go.Figure:
    return go.Figure().update_layout(
        title=title, height=FIG_H, margin=dict(l=10, r=10, t=40, b=10),
        font=FONT, template='plotly_white',
    )


def chain_sankey_fig(
    version: str,
    domain_key: str,
    method: str,
    selected: dict[float, set[str]],
    min_transition: float = 0.05,
    mode: str = 'share',
) -> go.Figure:
    """Hide links below the threshold, along with nodes left without links.

    mode='share' thresholds each link by its transition probability (residual
    links by their share of the target domain); mode='cells' thresholds by
    the expected number of cells the link carries.
    """
    master = MASTERS[version]
    times = sorted(master.obs['time'].unique().tolist())
    dom_col = f'domain_{domain_key}'
    node_keys: list[tuple[str, float, str | float]] = []
    node_counts: dict[tuple[str, float, str | float], float] = {}
    for time in times:
        at_time = master.obs['time'].to_numpy() == time
        for domain in domains_at(master, domain_key, time):
            node = ('domain', time, domain)
            node_keys.append(node)
            node_counts[node] = float(
                (at_time & (master.obs[dom_col].to_numpy() == domain)).sum()
            )

    node_indices = {node: i for i, node in enumerate(node_keys)}
    links_source: list[int] = []
    links_target: list[int] = []
    links_value: list[float] = []
    links_label: list[str] = []
    links_highlighted: list[bool] = []
    links_visible: list[bool] = []
    for t_src, t_tgt in consecutive_pairs(times):
        matrix, source_domains, target_domains, source_counts, target_counts = (
            full_transition(version, domain_key, method, (t_src, t_tgt), dom_col)
        )
        real_target_count = sum(domain != LOST_LABEL for domain in target_domains)
        incoming = np.asarray(source_counts, dtype=np.float64) @ matrix[:, :real_target_count]
        target_residual = (
            np.maximum(np.asarray(target_counts[:real_target_count]) - incoming, 0.0)
            if real_target_count < len(target_domains)
            else np.zeros(real_target_count)
        )
        for source_row, source_domain in enumerate(source_domains):
            for target_col, target_domain in enumerate(target_domains):
                probability = float(matrix[source_row, target_col])
                if probability <= 0:
                    continue
                source_node = ('domain', t_src, source_domain)
                if target_domain == LOST_LABEL:
                    target_node = ('lost', t_src, t_tgt)
                    if target_node not in node_indices:
                        node_counts[target_node] = 0.0
                        node_indices[target_node] = len(node_indices)
                        node_keys.append(target_node)
                else:
                    target_node = ('domain', t_tgt, target_domain)
                expected_cells = node_counts[source_node] * probability
                if target_domain == LOST_LABEL:
                    node_counts[target_node] += expected_cells
                links_source.append(node_indices[source_node])
                links_target.append(node_indices[target_node])
                links_value.append(expected_cells)
                links_label.append(
                    f'P = {probability:.1%} ({expected_cells:.0f} expected cells)'
                )
                links_highlighted.append(
                    source_domain in selected.get(t_src, set())
                    and target_domain != LOST_LABEL
                    and target_domain in selected.get(t_tgt, set())
                )
                links_visible.append(
                    expected_cells >= min_transition
                    if mode == 'cells' else probability >= min_transition
                )
        if target_residual.sum() > 0:
            new_node = ('new', t_src, t_tgt)
            node_counts[new_node] = float(target_residual.sum())
            node_indices[new_node] = len(node_indices)
            node_keys.append(new_node)
            for target_col, residual in enumerate(target_residual):
                if residual <= 0:
                    continue
                target_node = ('domain', t_tgt, target_domains[target_col])
                links_source.append(node_indices[new_node])
                links_target.append(node_indices[target_node])
                links_value.append(float(residual))
                links_label.append(
                    f'new: {residual:.0f} expected cells '
                    f'({residual / max(target_counts[target_col], 1):.1%} of target)'
                )
                links_highlighted.append(False)
                links_visible.append(
                    residual >= min_transition
                    if mode == 'cells'
                    else residual / max(target_counts[target_col], 1) >= min_transition
                )

    if not links_source:
        return empty_figure('Domain transitions — no transition flow')

    # Drop links below the threshold entirely: nodes left without any
    # remaining link disappear from the sankey (they stay visible in the
    # transition-matrix heatmap).
    kept = [index for index, visible in enumerate(links_visible) if visible]
    if not kept:
        return empty_figure(
            'Domain transitions — no transition above the threshold'
        )
    links_source = [links_source[index] for index in kept]
    links_target = [links_target[index] for index in kept]
    links_value = [links_value[index] for index in kept]
    links_label = [links_label[index] for index in kept]
    links_highlighted = [links_highlighted[index] for index in kept]

    active_nodes = sorted(set(links_source) | set(links_target))
    node_remap = {old: new for new, old in enumerate(active_nodes)}
    node_keys = [node_keys[index] for index in active_nodes]
    links_source = [node_remap[index] for index in links_source]
    links_target = [node_remap[index] for index in links_target]
    time_positions = {
        time: 0.02 + 0.96 * index / max(len(times) - 1, 1)
        for index, time in enumerate(times)
    }
    stages: dict[float, list[int]] = {}
    node_x: list[float] = []
    labels: list[str] = []
    colors: list[str] = []
    node_customdata: list[list[float | str]] = []
    for index, (kind, first, last) in enumerate(node_keys):
        if kind == 'domain':
            time, domain = first, str(last)
            stage_x = time_positions[time]
            labels.append(f'{time} · d{domain}')
            colors.append(
                domain_color(domain) if domain in selected.get(time, set()) else '#D9D9D9'
            )
            node_customdata.append([node_counts[(kind, first, last)], f'time {time}'])
        elif kind == 'lost':
            t_src, t_tgt = first, float(last)
            stage_x = time_positions[t_tgt]
            labels.append('lost')
            colors.append('#9E9E9E')
            node_customdata.append([node_counts[(kind, first, last)], f'{t_src} → {t_tgt}'])
        else:
            t_src, t_tgt = first, float(last)
            stage_x = time_positions[t_src]
            labels.append('new')
            colors.append('#9E9E9E')
            node_customdata.append([node_counts[(kind, first, last)], f'{t_src} → {t_tgt}'])
        node_x.append(stage_x)
        stages.setdefault(stage_x, []).append(index)
    node_y = [0.5] * len(node_keys)
    for indices in stages.values():
        for y, index in zip(np.linspace(0.04, 0.96, len(indices)), indices):
            node_y[index] = float(y)
    link_colors = [
        'rgba(31, 119, 180, 0.80)' if highlighted else 'rgba(120, 120, 120, 0.14)'
        for highlighted in links_highlighted
    ]
    fig = go.Figure(go.Sankey(
        arrangement='fixed',
        node=dict(
            label=labels, color=colors, x=node_x, y=node_y,
            customdata=node_customdata,
            hovertemplate='%{label}<br>%{customdata[0]} cells'
                          '<br>%{customdata[1]}<extra></extra>',
            pad=12, thickness=16,
        ),
        link=dict(
            source=links_source, target=links_target, value=links_value,
            label=links_label, color=link_colors,
        ),
    ))
    title = 'Domain transitions — lost and new mass shown per interval'
    threshold_text = (
        f'{min_transition:.0f} cells' if mode == 'cells' else f'{min_transition:.0%}'
    )
    fig.update_layout(
        title=f'{title} — links ≥ {threshold_text}',
        height=max(400, 40 * max(map(len, stages.values()), default=0) + 120),
        margin=dict(l=10, r=10, t=40, b=10), font={**FONT, 'size': 9},
        template='plotly_white',
    )
    return fig


def chain_composition_fig(
    version: str, domain_key: str, selected: dict[float, set[str]]
) -> go.Figure:
    obs = MASTERS[version].obs
    dom_col = f'domain_{domain_key}'
    time_values = obs['time'].to_numpy()
    domain_values = obs[dom_col].to_numpy()
    annotation_values = obs['annotation'].to_numpy()
    categories: list[str] = []
    count_frames: list[pd.Series] = []
    for time in sorted(selected):
        for domain in sorted(selected[time], key=int):
            mask = (time_values == time) & (domain_values == domain)
            if mask.any():
                category = f'{time} · d{domain}'
                categories.append(category)
                count_frames.append(
                    pd.Series(annotation_values[mask]).value_counts().rename(category)
                )
    if not categories:
        return empty_figure('Cell-type composition — no domains selected')
    counts = pd.concat(count_frames, axis=1).fillna(0)
    fractions = counts.div(counts.sum(axis=0), axis=1)
    fig = go.Figure()
    for cell_type in sorted(counts.index):
        values = fractions.loc[cell_type, categories].to_numpy()
        raw_counts = counts.loc[cell_type, categories].to_numpy().astype(int)
        fig.add_trace(go.Bar(
            x=categories, y=values, name=cell_type,
            marker_color=CT_COLORS.get(cell_type, GREY),
            customdata=raw_counts,
            hovertemplate=(
                f'{cell_type}<br>%{{x}}<br>%{{y:.1%}} '
                '(%{customdata} cells)<extra></extra>'
            ),
        ))
    fig.update_layout(
        barmode='stack', title='Cell-type composition of domains in the selection',
        height=FIG_H, margin=dict(l=10, r=10, t=40, b=10), font=FONT,
        template='plotly_white', yaxis=dict(range=[0, 1], tickformat='.0%'),
        xaxis=dict(title='timepoint · domain', categoryorder='array',
                   categoryarray=categories),
        legend=dict(font=dict(size=9), x=1.0, y=1.0,
                    xanchor='left', yanchor='top'),
    )
    return fig


# ============================================================================
# Dash app
# ============================================================================


def serve(port: int = 8050) -> None:
    import dash
    from dash import Input, Output, dcc, html

    load_everything()
    # Static cell-type colours (cold palette), assigned once at startup — the
    # mapping never changes with selections or transitions.
    CT_COLORS.clear()
    for i, c in enumerate(sorted(MASTERS[next(iter(MASTERS))].obs['annotation']
                                 .unique())):
        CT_COLORS[c] = COLD_PALETTE[i % len(COLD_PALETTE)]
    app = dash.Dash(
        __name__, title=f'Spatial domain transitions — {DATASET_NAME}',
        assets_folder=REPO_ROOT / 'assets',
        external_stylesheets=['https://fonts.googleapis.com/css2?family=Montserrat:'
                              'wght@400;500;600;700&display=swap'])
    # Montserrat is not installed on this machine — load it from Google Fonts;
    # offline it silently falls back to the default sans-serif.
    app.index_string = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        {%title%}
        {%favicon%}
        {%css%}
        <style>
            body, input, button, select, textarea {
                font-family: 'Montserrat', sans-serif;
            }
            body { background: #f7f7f8; margin: 0; }
            .page { padding: 10px 14px 18px; }
            .card {
                background: #ffffff;
                border: 1px solid #e4e4e7;
                border-radius: 10px;
                padding: 10px 14px;
                margin: 0 0 12px;
                box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
            }
            .section-title {
                font-size: 12px; font-weight: 700; color: #555;
                text-transform: uppercase; letter-spacing: 0.05em;
                margin: 0 0 8px;
            }
            .row { display: flex; align-items: stretch; gap: 10px; }
            .field { display: flex; flex-direction: column; flex: 1; min-width: 0; }
            .field-fixed { flex: 0 0 auto; }
            .field-label {
                font-size: 11px; font-weight: 600; color: #666;
                margin-bottom: 4px;
            }
            .status {
                font-size: 12px; color: #555;
                background: #ffffff; border: 1px solid #e4e4e7;
                border-radius: 10px; padding: 8px 14px;
            }
            /* Collapsible cards: native <details> with a rotating arrow. */
            .collapsible > summary {
                cursor: pointer; user-select: none;
                font-size: 12px; font-weight: 700; color: #555;
                text-transform: uppercase; letter-spacing: 0.05em;
                margin: 0 0 8px;
                list-style: none;
            }
            .collapsible > summary::-webkit-details-marker { display: none; }
            .collapsible > summary::before {
                content: '▸';
                display: inline-block;
                margin-right: 6px;
                transition: transform 0.15s ease;
            }
            .collapsible[open] > summary::before { transform: rotate(90deg); }
            /* transition-coherence table: one row per time pair, tinted with
               the pair's legend colour; the highest % in each row is bold */
            .coherence-table { border-collapse: collapse; font-size: 11px; }
            .coherence-table th, .coherence-table td {
                border: 1px solid #e4e4e7; padding: 3px 8px; text-align: right;
            }
            .coherence-table th { font-weight: 600; color: #555; background: #fafafa; }
            .coherence-table td.pair, .coherence-table th.pair { text-align: left; }
            .coherence-table td.total { font-weight: 600; }
            .coherence-table tr { border-left: 4px solid transparent; }
            .coherence-table td { white-space: nowrap; }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>"""
    version0 = next(iter(MASTERS))
    times = sorted(MASTERS[version0].obs['time'].unique().tolist())
    pairs = consecutive_pairs(times)
    genes = gene_names()
    gene0 = genes[0] if genes else None
    # Largest (time, domain) population across all versions: the upper bound
    # of the estimated-cells threshold sliders.
    max_domain_population = 0
    for master in MASTERS.values():
        for domain_key in DOMAIN_METHODS:
            dom_col = f'domain_{domain_key}'
            if dom_col not in master.obs.columns:
                continue
            counts = master.obs.groupby(['time', dom_col], observed=True).size()
            if len(counts):
                max_domain_population = max(max_domain_population, int(counts.max()))

    def dd(id_, options, value, multi=False, clearable=True, width='100%'):
        return dcc.Dropdown(id=id_, options=options, value=value, multi=multi,
                            clearable=clearable, style={'width': width})

    def sel_block(prefix: str, label: str | None = None) -> html.Div:
        # The time-label element must ALWAYS exist: the selection callback
        # writes "Source cells (t = …)" into it. With no static label it starts
        # empty and is filled by the callback on first render.
        return html.Div([
            html.B(label or '', id=f'{prefix}-time-label'),
            html.Div([dd(f'{prefix}-dom', [], None, multi=True, width='100%')],
                     style={'margin-top': '4px'}),
            html.Div([dd(f'{prefix}-ct', [], None, multi=True, width='100%')],
                     style={'margin-top': '4px'}),
        ], style={'flex': '1', 'min-width': '220px', 'margin': '0 8px'})

    # Text under the global settings row: which SACCELERATOR methods produced
    # the consensus domains.
    methods_used = saccelerator_methods_used()
    if methods_used:
        methods_line = ('SACCELERATOR methods used: '
                        + ', '.join(SACCELERATOR_METHOD_LABELS.get(m, m)
                                    for m in methods_used)
                        + ' — LCA consensus, k = #cell types per slice')
    else:
        methods_line = DOMAIN_METHODS[DOMAIN_METHOD]['label']

    # Layout helpers for the card-based grid (used by app.layout below).
    TOOLTIP = {'placement': 'bottom', 'always_visible': True}

    def section(title: str) -> html.Div:
        return html.Div(title, className='section-title')

    def row(*children) -> html.Div:
        return html.Div(list(children), className='row')

    def field(label: str, control, cls: str = '') -> html.Div:
        return html.Div([html.Div(label, className='field-label'), control],
                        className=f'field {cls}'.strip())

    def graph(id_: str, flex: int = 1) -> dcc.Graph:
        return dcc.Graph(
            id=id_, style={'flex': flex, 'min-width': '0'},
            config=EXPORT_CONFIG)

    def collapsible(title: str, children, open_by_default: bool = True) -> html.Details:
        # Card whose content collapses behind the summary arrow (native
        # <details>): no callback needed, `open` sets the initial state.
        return html.Details(
            [html.Summary(title), *children],
            className='card collapsible',
            open=open_by_default,
        )

    def coherence_table(version, domain_key, method, dom_col, frac_min, dist_max):
        """HTML table shown to the LEFT of the coherence plot: one row per
        time pair, tinted with the pair's legend colour; one column per
        quadrant with 'N transitions · M cells' (M = cells moved by those
        transitions), the highest cell count of each row in bold, and a
        total row over all transitions. Updates with
        the thresholds, the method and the version; legend toggles only
        affect the plot."""
        pairs, rows, weak_pts, strong_pts = _coherence_data(
            version, domain_key, method, dom_col, frac_min)
        if not rows:
            return html.Div('no transitions above 1% share',
                            style={'font-size': '12px', 'color': '#555'})
        palette = px.colors.qualitative.Plotly
        areas = [  # (strong?, JS-distant?) -> column header
            (True, True, 'JS-distant'),
            (True, False, 'JS-close'),
        ]
        # per (pair, area): cells moved and transition count
        per_pair = {}
        for pair, x, y, moved in rows:
            key = (pair, x >= frac_min, y > dist_max)
            c, n = per_pair.get(key, (0.0, 0))
            per_pair[key] = (c + moved, n + 1)

        def rgba(color, alpha):
            r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
            return f'rgba({r},{g},{b},{alpha})'

        header = html.Tr([html.Th('time pair', className='pair')] +
                         [html.Th(name) for _, _, name in areas])
        body = []
        tot_cells = [0.0] * len(areas)
        tot_count = [0] * len(areas)
        for pair_index, pair in enumerate(pairs):
            pair_cells = sum(per_pair.get((pair, hi_f, hi_d), (0.0, 0))[0]
                             for hi_f, hi_d, _ in areas)
            if pair_cells <= 0:
                continue
            color = palette[pair_index % len(palette)]
            counts, cells = [], []
            for k, (hi_f, hi_d, _) in enumerate(areas):
                c, n = per_pair.get((pair, hi_f, hi_d), (0.0, 0))
                tot_cells[k] += c
                tot_count[k] += n
                counts.append(n)
                cells.append(c)
            bold = max(range(len(areas)), key=lambda k: cells[k])
            tds = [html.Td(f'{pair[0]:g} → {pair[1]:g}', className='pair',
                           style={'background': rgba(color, 0.30)})]
            for k, (n, c) in enumerate(zip(counts, cells)):
                style = {'background': rgba(color, 0.12)}
                if k == bold and c > 0:
                    style['font-weight'] = '700'
                tds.append(html.Td(f'{n} · {c:,.0f} cells' if n else '—',
                                   style=style))
            body.append(html.Tr(tds))
        # total row over all plotted transitions
        bold = max(range(len(areas)), key=lambda k: tot_cells[k])
        tds = [html.Td('total', className='pair',
                       style={'background': '#fafafa'})]
        for k, (n, c) in enumerate(zip(tot_count, tot_cells)):
            style = {}
            if k == bold and c > 0:
                style['font-weight'] = '700'
            tds.append(html.Td(f'{n} · {c:,.0f} cells' if n else '—',
                               style=style))
        body.append(html.Tr(tds))
        return html.Table([html.Thead(header), html.Tbody(body)],
                          className='coherence-table',
                          id='coherence-table',
                          style={'flex': '0 0 auto', 'align-self': 'flex-start'})

    app.layout = html.Div([
        html.Div([
            html.Img(src=app.get_asset_url('ballistic-logo.svg'),
                     style={'height': '64px', 'margin-right': '12px'}),
            html.H4(f'Spatial domain transitions — {DATASET_NAME}',
                    style={'margin': '4px 0 12px', 'display': 'inline-block'}),
        ], style={'display': 'flex', 'align-items': 'center'}),

        # 1 - global settings
        collapsible('Global settings', [
            row(
                field('stories version', dd('stories-version',
                    [{'label': v['label'], 'value': k}
                     for k, v in STORIES_VERSIONS.items()
                     if k in MASTERS],
                    version0, clearable=False)),
                field('transition display mode',
                    dcc.RadioItems(
                        id='display-mode',
                        options=[
                            {'label': 'percentage', 'value': 'share'},
                            {'label': 'estimated cells', 'value': 'cells'},
                        ],
                        value='share', inline=True,
                        labelStyle={'margin-right': '12px', 'font-size': '12px'},
                    )),
                field('conserved threshold',
                    dcc.Slider(id='conserved-thresh', min=0.01, max=1.0,
                               step=0.01, value=0.7, tooltip=TOOLTIP)),
            ),
            html.Div(methods_line, style={
                'font-size': '12px', 'color': '#555', 'margin-top': '6px',
            }),
        ]),

        # 2 - chain selection (left) + conserved chains plot (right)
        collapsible('Chain selection & conserved chains', [
            row(
                html.Div([
                    section('Select a chain or manually select domains'),
                    dcc.RadioItems(
                        id='selection-mode',
                        options=[
                            {'label': 'Conserved chain', 'value': 'chain'},
                            {'label': 'Manual domains', 'value': 'manual'},
                        ],
                        value='chain',
                        inline=True,
                    ),
                    field('Chain from the plot', dd('chain-select', [], None)),
                    html.Details([
                        html.Summary(
                            'Choose domains by timepoint',
                            style={'cursor': 'pointer', 'fontWeight': 600},
                        ),
                        html.Div(
                            [
                                field(
                                    str(time),
                                    dcc.Dropdown(
                                        id=f'manual-dom-{i}', options=[], value=[],
                                        multi=True, placeholder='Select domains',
                                    ),
                                )
                                for i, time in enumerate(times)
                            ],
                            style={
                                'display': 'grid',
                                'gridTemplateColumns': 'repeat(2, minmax(0, 1fr))',
                                'gap': '10px',
                                'marginTop': '10px',
                            },
                        ),
                    ], style={'marginTop': '14px'}),
                ], style={'flex': 1, 'min-width': 0}),
                html.Div([
                    section('Conserved domain chains'),
                    graph('conserved-graph'),
                ], style={'flex': 1, 'min-width': 0}),
            ),
        ]),

        # 3 - spatial domains, fixed timepoint layout
        collapsible('Spatial domains — fixed timepoint layout', [
            html.Div(
                [graph(f'chain-spatial-{i}') for i in range(len(times))],
                style={
                    'display': 'grid',
                    'gridTemplateColumns': 'repeat(4, minmax(0, 1fr))',
                    'gap': '8px',
                },
            ),
        ]),
        html.Div(id='chain-status', className='status'),

        # 4 - cell-type composition of the selected chain
        collapsible('Cell-type composition of the selected chain', [
            graph('chain-composition'),
        ]),

        # 5 - chain sankey (closed by default)
        collapsible('Chain transitions — sankey', [
            field(
                html.Div('Minimum transition share shown',
                         id='chain-thresh-label'),
                dcc.Slider(
                    id='chain-sankey-threshold', min=0.05, max=1.0,
                    step=0.01, value=0.05, tooltip=TOOLTIP,
                ),
            ),
            graph('chain-sankey'),
        ], open_by_default=False),

        # 6 - single transition: selection controls
        collapsible('Single transition — selection', [
            row(
                field('time pair', dd('time-pair',
                    [{'label': f'{a} → {b}', 'value': f'{a} -> {b}'}
                     for a, b in pairs],
                    f'{pairs[0][0]} -> {pairs[0][1]}', clearable=False),
                    cls='field-fixed'),
                field('source cells', sel_block('src')),
                field('target cells', sel_block('tgt')),
                field(html.Div('minimum transition share shown',
                               id='mass-thresh-label'),
                    dcc.Slider(id='mass-thresh', min=0.05, max=1.0,
                                step=0.01, value=0.05, tooltip=TOOLTIP)),
                field('colour mode',
                    dcc.RadioItems(id='color-mode',
                                    options=['domain', 'annotation', 'potential',
                                            'received mass'],
                                    value='domain', inline=True,
                                    labelStyle={'margin-right': '12px',
                                                'font-size': '12px'})),
            ),
        ]),

        # 7 - single transition: heatmap and organism maps
        collapsible('Single transition — plots', [
            row(graph('transition-heatmap-graph'),
                graph('src-graph'), graph('tgt-graph')),
        ]),

        # 8 - source timepoint detail: gene expression + composition
        collapsible('Source timepoint detail', [
            row(
                field('gene', dd('gene',
                    [{'label': g, 'value': g} for g in gene_names()],
                    gene0, clearable=False), cls='field-fixed'),
                graph('gene-src-graph', flex=1),
                graph('comp-src-graph', flex=2),
            ),
        ]),

        # 9 - target timepoint detail: gene expression + composition
        collapsible('Target timepoint detail', [
            row(
                field('gene', dd('gene-tgt',
                    [{'label': g, 'value': g} for g in gene_names()],
                    gene0, clearable=False), cls='field-fixed'),
                graph('gene-tgt-graph', flex=1),
                graph('comp-tgt-graph', flex=2),
            ),
        ]),

        # 10 - cross-method entropy of the selected cells
        collapsible('Cross-method entropy (CME)', [
            row(
                graph('cme-src-graph'),
                graph('cme-tgt-graph'),
                html.Div([
                    section('What is plotted'),
                    html.Div(CME_EXPLANATION, style=EXPLANATION_STYLE),
                ], style={'flex': 1, 'min-width': '0'}),
            ),
        ], open_by_default=False),

        # 11 - evaluation of the predictions (last section)
        collapsible('Evaluation of the transitions', [
            html.Div(EXPLANATION_NULL_MODEL, style=EXPLANATION_STYLE),
            row(
                graph('thresh-curve-graph'),
                html.Div(EXPLANATION_NULL_MODEL_SHORT,
                         style={**EXPLANATION_STYLE, 'flex': 1}),
            ),
            html.Div(EXPLANATION_JS, style=EXPLANATION_STYLE),
            row(
                coherence_table(version0, DOMAIN_METHOD, 'domain_uot',
                                f'domain_{DOMAIN_METHOD}', 0.3, DIST_MAX),
                graph('coherence-graph'),
                html.Div([
                    field('coherence: minimum transition share',
                          dcc.Slider(id='coherence-frac', min=0.01, max=1.0,
                                     step=0.01, value=0.3, tooltip=TOOLTIP)),
                    html.Div(style={'height': '32px'}),
                    field('coherence: distance threshold (JS)',
                          dcc.Slider(id='coherence-dist', min=0.0, max=1.0,
                                     step=0.05, value=0.5, tooltip=TOOLTIP)),
                    html.Div(style={'height': '32px'}),
                    html.Div(EXPLANATION_SLIDERS, style=EXPLANATION_STYLE),
                ], style={'flex': 1, 'min-width': '0'}),
            ),
        ], open_by_default=False),

        html.Div(id='status', className='status'),
    ], className='page')

    @app.callback(
        [Output('src-dom', 'options'), Output('src-ct', 'options'),
         Output('tgt-dom', 'options'), Output('tgt-ct', 'options'),
         Output('src-time-label', 'children'), Output('tgt-time-label', 'children')],
        [Input('stories-version', 'value'), Input('time-pair', 'value')])
    def update_selection_options(version, pair):
        domain_key = DOMAIN_METHOD
        # Options only — selections are NOT reset here. Resetting them used to fire
        # a second update_plots with stale inputs, and whichever response landed
        # last won, freezing the sankey on an empty state. update_plots instead
        # drops selections that are no longer valid for the current method/pair.
        t_src, t_tgt = map(float, pair.split(' -> '))
        master = MASTERS[version]
        dom_col = f'domain_{domain_key}'
        out = []
        for t in (t_src, t_tgt):
            sub = master.obs[master.obs['time'] == t]
            doms = sorted(sub[dom_col].unique(), key=int)
            cts = sorted(sub['annotation'].unique())
            out += [[{'label': f'domain {d}', 'value': d} for d in doms],
                    [{'label': c, 'value': c} for c in cts]]
        return out + [f'Source cells (t = {t_src})', f'Target cells (t = {t_tgt})']

    def threshold_slider_props(mode: str):
        """(min, max, step, value) for a transition-display threshold slider.

        The minimum is the 5% floor: transitions below a 5% share (or the
        equivalent expected-cell count) are always hidden — they remain
        visible in the transition-matrix heatmap.
        """
        if mode == 'cells':
            # The cells-mode floor mirrors the 5% share default: 5% of the
            # largest domain population, rounded to a multiple of the 50-cell
            # step.
            floor = max(50, round(max_domain_population * 0.05 / 50) * 50)
            return floor, max(max_domain_population, 50), 50, floor
        return 0.05, 1.0, 0.01, 0.05

    @app.callback(
        [Output('chain-sankey-threshold', 'min'),
         Output('chain-sankey-threshold', 'max'),
         Output('chain-sankey-threshold', 'step'),
         Output('chain-sankey-threshold', 'value'),
         Output('chain-thresh-label', 'children')],
        [Input('display-mode', 'value')])
    def adapt_chain_threshold_slider(mode):
        # Switching modes fires the figure callback once with the old slider
        # value before the new range lands — transient, self-corrects.
        if mode == 'cells':
            return (*threshold_slider_props(mode), 'Minimum expected cells shown')
        return (*threshold_slider_props(mode), 'Minimum transition shown in the heatmap')

    @app.callback(
        [Output('mass-thresh', 'min'),
         Output('mass-thresh', 'max'),
         Output('mass-thresh', 'step'),
         Output('mass-thresh', 'value'),
         Output('mass-thresh-label', 'children')],
        [Input('display-mode', 'value')])
    def adapt_mass_threshold_slider(mode):
        if mode == 'cells':
            return (*threshold_slider_props(mode), 'minimum expected cells shown')
        return (*threshold_slider_props(mode), 'minimum transition share shown')

    @app.callback(
        [Output('conserved-thresh', 'min'),
         Output('conserved-thresh', 'max'),
         Output('conserved-thresh', 'step'),
         Output('conserved-thresh', 'value')],
        [Input('display-mode', 'value')])
    def adapt_conserved_threshold_slider(mode):
        # The conserved-chain threshold follows the same global display mode:
        # a probability in share mode, an expected-cell count in cells mode.
        # It is a chain-selection criterion, not a display filter, so it keeps
        # its original range (no 5% display floor).
        if mode == 'cells':
            floor = max(50, round(max_domain_population * 0.05 / 50) * 50)
            return 0, max(max_domain_population, 50), 50, floor
        return 0.01, 1.0, 0.01, 0.7

    @app.callback(
        [
            Output('chain-select', 'options'),
            Output('chain-select', 'value'),
            *[Output(f'manual-dom-{i}', 'options') for i in range(len(times))],
            Output('chain-sankey', 'figure'),
            Output('chain-composition', 'figure'),
            *[Output(f'chain-spatial-{i}', 'figure') for i in range(len(times))],
            Output('chain-status', 'children'),
        ],
        [
            Input('stories-version', 'value'),
            Input('conserved-thresh', 'value'),
            Input('chain-sankey-threshold', 'value'),
            Input('display-mode', 'value'),
            Input('chain-select', 'value'),
            Input('selection-mode', 'value'),
            *[Input(f'manual-dom-{i}', 'value') for i in range(len(times))],
        ],
    )
    def update_chain_explorer(
        version, threshold, sankey_threshold, display_mode,
        selected_chain_value, selection_mode, *manual_domains,
    ):
        domain_key = DOMAIN_METHOD
        current = MASTERS[version]
        dom_col = f'domain_{domain_key}'
        manual_options = [
            [
                {'label': f'domain {domain}', 'value': domain}
                for domain in domains_at(current, domain_key, time)
            ]
            for time in times
        ]
        plan = PLANS.get((version, 'domain_uot'))
        if plan is None:
            empty = empty_figure(
                'unbalanced OT plans not prepared — run `prepare`'
            )
            return (
                [], None, *manual_options, empty, empty,
                *[empty for _ in times],
                'unbalanced OT plans missing — prepare them and restart the dashboard',
            )

        chains = chains_for(version, domain_key, 'domain_uot', threshold, mode=display_mode)
        options = [
            {'label': chain_label(i, chain), 'value': chain_value(chain)}
            for i, chain in enumerate(chains)
        ]
        chain_by_value = {chain_value(chain): chain for chain in chains}
        if selected_chain_value not in chain_by_value:
            selected_chain_value = options[0]['value'] if options else None

        selected: dict[float, set[str]] = {}
        if selection_mode == 'manual':
            for index, time in enumerate(times):
                valid_domains = set(current.obs.loc[
                    current.obs['time'] == time, dom_col
                ].unique())
                selected[time] = {
                    str(domain) for domain in (manual_domains[index] or [])
                    if str(domain) in valid_domains
                }
        else:
            chain = chain_by_value.get(selected_chain_value)
            if chain:
                for time, domain in chain:
                    selected.setdefault(time, set()).add(domain)

        sankey = chain_sankey_fig(
            version, domain_key, 'domain_uot', selected, sankey_threshold,
            mode=display_mode,
        )
        composition = chain_composition_fig(version, domain_key, selected)
        spatial_figures = []
        for time in times:
            domains = selected.get(time, set())
            if not domains:
                spatial_figures.append(
                    empty_figure(f't = {time} — not in the selection')
                )
                continue
            selection = (
                (current.obs['time'].to_numpy() == time)
                & current.obs[dom_col].isin(domains).to_numpy()
            )
            spatial_figures.append(
                spatial_fig(
                    current, time, dom_col, selection, 'domain', None, False,
                    point_size=4,
                )
            )

        if selection_mode == 'manual':
            n_domains = sum(map(len, selected.values()))
            status = (
                f'{version} · {domain_key} · unbalanced OT · manual selection · '
                f'{n_domains} domains across '
                f'{sum(bool(domains) for domains in selected.values())} timepoints'
            )
        elif selected_chain_value in chain_by_value:
            chain = chain_by_value[selected_chain_value]
            chain_index = next(
                i for i, option in enumerate(options)
                if option['value'] == selected_chain_value
            )
            status = (
                f'{version} · {domain_key} · unbalanced OT · '
                f'{options[chain_index]["label"]} · {len(chain) - 1} transitions'
            )
        else:
            threshold_text = (
                f'≥ {threshold:.0f} cells' if display_mode == 'cells'
                else f'P ≥ {threshold:.2f}'
            )
            status = (
                f'{version} · {domain_key} · unbalanced OT · no chains meet {threshold_text}'
            )
        return (
            options, selected_chain_value, *manual_options,
            sankey, composition, *spatial_figures, status,
        )

    @app.callback(
        [Output('transition-heatmap-graph', 'figure'),
         Output('src-graph', 'figure'), Output('tgt-graph', 'figure'),
         Output('gene-src-graph', 'figure'), Output('gene-tgt-graph', 'figure'),
         Output('cme-src-graph', 'figure'), Output('cme-tgt-graph', 'figure'),
         Output('comp-src-graph', 'figure'), Output('comp-tgt-graph', 'figure'),
         Output('thresh-curve-graph', 'figure'), Output('coherence-graph', 'figure'),
         Output('conserved-graph', 'figure'),
         Output('coherence-table', 'children'),
         Output('status', 'children')],
        [Input('stories-version', 'value'),
         Input('time-pair', 'value'),
         Input('src-dom', 'value'), Input('src-ct', 'value'),
         Input('tgt-dom', 'value'), Input('tgt-ct', 'value'),
         Input('gene', 'value'), Input('gene-tgt', 'value'),
         Input('mass-thresh', 'value'), Input('display-mode', 'value'),
         Input('color-mode', 'value'),
         Input('conserved-thresh', 'value'),
         Input('coherence-frac', 'value'), Input('coherence-dist', 'value')])
    def update_plots(version, pair, src_dom, src_ct, tgt_dom, tgt_ct,
                     gene_src, gene_tgt, mass_thresh, display_mode, color_mode,
                     conserved_thresh, coherence_frac, coherence_dist):
        domain_key = DOMAIN_METHOD
        method = 'domain_uot'
        t_src, t_tgt = map(float, pair.split(' -> '))
        master = MASTERS[version]
        dom_col = f'domain_{domain_key}'
        obs = master.obs

        # Drop selections that are no longer valid for the current method/pair —
        # stale ones would silently match zero cells and blank the sankey.
        valid = {}
        for t in (t_src, t_tgt):
            sub = obs[obs['time'] == t]
            valid[t] = (set(sub[dom_col].unique()), set(sub['annotation'].unique()))
        src_dom = [d for d in (src_dom or []) if d in valid[t_src][0]]
        src_ct = [c for c in (src_ct or []) if c in valid[t_src][1]]
        tgt_dom = [d for d in (tgt_dom or []) if d in valid[t_tgt][0]]
        tgt_ct = [c for c in (tgt_ct or []) if c in valid[t_tgt][1]]

        sel_src = (obs['time'] == t_src).to_numpy()
        if src_dom:
            sel_src &= obs[dom_col].isin(src_dom).to_numpy()
        if src_ct:
            sel_src &= obs['annotation'].isin(src_ct).to_numpy()
        sel_tgt = (obs['time'] == t_tgt).to_numpy()
        if tgt_dom:
            sel_tgt &= obs[dom_col].isin(tgt_dom).to_numpy()
        if tgt_ct:
            sel_tgt &= obs['annotation'].isin(tgt_ct).to_numpy()

        plan = PLANS.get((version, method))
        point_size = 4
        if plan is None:
            empty = go.Figure().update_layout(title='unbalanced OT plans not prepared yet — '
                                              'run `prepare`', font=FONT)
            return (empty,) * 12 + (None,) + (
                'unbalanced OT plans missing — run `prepare` and restart',)
        # Heatmap: fixed full-population transition (cached per version/domain_key/
        # method/pair). The ONLY interaction that changes it is the source-domain
        # selection, which filters which source rows are shown — values are NOT
        # renormalized. Cell-type and target selections never touch the heatmap.
        T_full, src_domains, tgt_domains, n_src_full, n_tgt_full = full_transition(
            version, domain_key, method, (t_src, t_tgt), dom_col)
        if src_dom:
            keep = [i for i, d in enumerate(src_domains) if d in src_dom]
            T_full = T_full[keep]
            src_domains = [src_domains[i] for i in keep]
            n_src_full = [n_src_full[i] for i in keep]
        heatmap = transition_heatmap_fig(
            T_full, src_domains, tgt_domains, n_src_full,
            t_src, t_tgt, mass_thresh, mode=display_mode)
        heatmap_note = ('source domains ' + ', '.join(src_dom)) if src_dom \
            else 'full population'
        if src_dom:
            heatmap.update_layout(
                title=f'{t_src} → {t_tgt} transition matrix · '
                      f'source domains {", ".join(src_dom)}')

        if sel_src.sum() == 0 or sel_tgt.sum() == 0:
            empty = go.Figure().update_layout(title='no cells match the current selection',
                                              font=FONT)
            return (heatmap,) + (empty,) * 11 + (None,) + (
                f'{version} · {domain_key} · {method} · {t_src} → {t_tgt} | '
                f'source: {int(sel_src.sum())} cells, target: {int(sel_tgt.sum())} cells '
                f'— empty selection, adjust the filters (heatmap: {heatmap_note})',)
        # Selection-conditioned aggregation for the cell-level panels only.
        T, _, _, w = transition(
            plan, master, (t_src, t_tgt), sel_src, sel_tgt, dom_col)

        # One colour per cell type, STATIC (cold palette, filled once at startup).
        ct_colors = CT_COLORS

        figs = (
            heatmap,
            spatial_fig(master, t_src, dom_col, sel_src, color_mode, None, False, point_size),
            spatial_fig(master, t_tgt, dom_col, sel_tgt, color_mode, w, True, point_size),
            # gene expression of the selected cells (grey base + colored overlay)
            gene_fig(master, t_src, gene_src, dom_col, sel_src, point_size),
            gene_fig(master, t_tgt, gene_tgt, dom_col, sel_tgt, point_size),
            # cross-method entropy of the selected cells
            cme_fig(master, t_src, dom_col, sel_src, point_size),
            cme_fig(master, t_tgt, dom_col, sel_tgt, point_size),
            # cell-type composition of the selected domains (stacked bars)
            composition_fig(master, t_src, dom_col, sel_src,
                            f'source composition t = {t_src}', ct_colors),
            composition_fig(master, t_tgt, dom_col, sel_tgt,
                            f'target composition t = {t_tgt}', ct_colors),
            # population-level views (independent of the current selection)
            threshold_curve_fig(version, domain_key, method, dom_col,
                                (t_src, t_tgt)),
            coherence_fig(version, domain_key, method, dom_col,
                          coherence_frac, coherence_dist),
            conserved_fig(version, domain_key, method, dom_col,
                          conserved_thresh, mode=display_mode),
        )
        status = (f'{version} · {domain_key} · {method} · {t_src} → {t_tgt} | '
                  f'source: {int(sel_src.sum())} cells, target: {int(sel_tgt.sum())} cells | '
                  f'heatmap: {heatmap_note}')
        return figs + (coherence_table(version, domain_key, method, dom_col,
                                       coherence_frac, coherence_dist),
                       status)

    app.run(host='127.0.0.1', port=port, debug=False)


# ============================================================================
# CLI
# ============================================================================

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'export', 'serve'])
    p.add_argument('--version', default=None, help='stories version (default: all)')
    p.add_argument('--only', nargs='*', default=None,
                   help='pass `null` to (re)build the shuffled-input null model; '
                        'unbalanced OT is computed at runtime')
    p.add_argument('--domains', nargs='+', default=None,
                   help='spatial-domain method(s) for null-model preparation; '
                        'requires `--only null` (default: all methods)')
    p.add_argument('--port', type=int, default=8050,
                   help='port for the dashboard server (default: 8050)')
    args = p.parse_args()
    if args.command == 'prepare':
        prepare(args.version, args.only, args.domains)
    elif args.command == 'export':
        export_data()
    else:
        serve(args.port)
