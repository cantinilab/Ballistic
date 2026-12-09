<p align="center">
  <img src="assets/ballistic-logo.svg" alt="Ballistic logo" width="240"/>
</p>

# Ballistic

Ballistic trains the **STORIES** (Huizing et al. Nat Methods 2026) spatio-temporal model on a time-series of
spatial transcriptomics slices, computes **SACCELERATOR** (Sun et al. Nat Methods 2026) spatial domains,
and serves an interactive dashboard to explore the predicted cell-state
transitions between spatial domains across timepoints.

Everything is driven by one script (`scripts/run_pipeline.py`) which writes
all results into a single output directory; the dashboard is then launched
from that directory.

- **STORIES** (vendored in this repository as `stories_pkg/`, based on
  stories-jax 0.1.1) learns a potential
  function from the data and predicts the evolution of every cell to the next
  timepoint.
- **SACCELERATOR** assigns each cell a spatial-domain label (latent-class
  consensus over the `sedr`, `spagcn` and `graphst` methods).
- The dashboard transports the predicted source distribution onto the real
  target distribution with **unbalanced optimal transport** and displays the
  resulting domain-to-domain transitions.

---
<p align="center">
  <img src="assets/figure_Ballistic_high_def.jpg" alt="Ballistic description" width="700"/>
</p>

## 1. Data format

The pipeline takes **one AnnData h5ad file** containing all timepoints
(one "slice" per timepoint). It must contain:

| Key | Used by | Description |
|---|---|---|
| `obsm['spatial']` | all | cell coordinates (x, y) in physical units (e.g. µm), not z-scored |
| `obsm['reduced_dimensions']` | STORIES | reduced-dimensional omics features (e.g. a PCA embedding, Harmony-corrected if batches were corrected) |
| `obs['time']` | all | timepoint of each cell, at least 2 distinct values |
| `obs['annotation']` | SACCELERATOR | cell-type label per cell |
| `obs['Batch']` | preprocessing | batch label per cell (optional; values can be dropped with `--drop-batches`) |
| `layers['count']` | SACCELERATOR | raw counts (cells × genes) |

Optional: an `npz` file with the **original** (non-subsampled) coordinates (keys `cell_ids`, `spatial`, `time`) passed with `--spatial-original`; if
omitted, `obsm['spatial']` is used.

## 2. Conda environments

`SACCELERATOR/` is a separate upstream repository and is **not** included
here. Clone it into the repository root (next to `scripts/` and `envs/`):

```bash
git clone https://github.com/SpatialHackathon/SACCELERATOR.git SACCELERATOR && git -C SACCELERATOR checkout 559325a4b5335a7c2d08a52f50109717aa2379cb
```

No SACCELERATOR configuration is needed: the pipeline generates its
`excute_config.yaml` and applies the environment overrides from `envs/`
automatically. It also runs a temporary compatibility-adjusted copy of
SACCELERATOR's methods workflow; the cloned SACCELERATOR files are left
unchanged. For GraphST, Ballistic uses the first visible GPU only when the
installed PyTorch build supports its compute capability; otherwise it falls
back to CPU. The temporary method-script copy is removed after the Snakemake
run.

Then create the single environment:

```bash
conda env create -f ballistic_environment.yml 
```

On first run, Snakemake creates one conda env per domain method
(`sedr`, `spagcn`, `graphst`). This takes a while; do not interrupt it while
conda is solving. 


**GPU (Linux + NVIDIA):** STORIES is the only stage that uses jax. The env
installs the CPU build by default. With the default `--device cuda`, JAX uses
the GPU when a compatible GPU-enabled build is installed and available, and
otherwise falls back to CPU. Use `--device cpu` to force CPU. To train on the
GPU, install the CUDA build of the tested JAX 0.6.0 release into
`ballistic_env`.
STORIES is tested with JAX/JAXlib 0.6.0, Flax 0.10.7, and ott-jax 0.4.6:
the vendored `stories_pkg/` source is imported directly by the pipeline via
`PYTHONPATH`, not installed as a package.

```bash
conda activate ballistic_env
pip install "jax[cuda12]==0.6.0"
```


## 3. Run the pipeline

```bash
conda run --no-capture-output -n ballistic_env python scripts/run_pipeline.py \
    --input /path/to/your_data.h5ad \
    --dataset-name MYDATASET \
    --output-dir /path/to/output_dir \
    --quad-weights 1e-3 \
    --device cuda \
    --serve
```

What it does, in order:

1. **oneslice preprocessing**: optional batch dropping, subsampling, spatial npz;
2. **STORIES**: training + predictions (one run per `--quad-weights` value;
   `1e-3` → version `quadE-3`, the version featured first in the dashboard);
3. **SACCELERATOR**: spatial domains, runs the official Snakemake workflow
   and computes the LCA consensus (k = number of cell types per slice);
4. **dashboard prepare**: builds the master h5ad and the shuffled-input
   null models the dashboard reads (the transition matrices themselves are
   computed at dashboard runtime);
5. **relaunch helpers**: writes `run_config.json` and `serve_dashboard.sh`
   into the output directory;
6. with `--serve`, launches the dashboard.

Dashboard master files are rebuilt when their STORIES predictions, processed
h5ad, spatial coordinates, or domain-label inputs change. If a rebuilt master
has a timepoint pair without complete STORIES predictions, preparation reports
the missing pair and asks you to rerun with `--overwrite`.

Useful options:

| Option | Default | Description |
|---|---|---|
| `--quad-weights` | `1e-1` | comma-separated weights in (0, 1), one run each; e.g. `2e-3` gets version `quad2E-3` |
| `--saccelerator-methods` | `sedr,spagcn,graphst` | comma-separated subset of SACCELERATOR methods |
| `--saccelerator-cores` | 1 | maximum concurrent SACCELERATOR jobs; increase only if memory permits |
| `--saccelerator-n-clusters` | #cell types per slice | override k for **all** slices (default: per-slice k from `samples.tsv`) |
| `--device` | `cuda`, `cpu` | Prefer JAX GPU with CPU fallback, or force CPU |
| `--drop-batches` | — | comma-separated `Batch` values to drop |
| `--spatial-original` | — | npz with the original (non-subsampled) coordinates |
| `--dry-run` | — | print the plan and exit |
| `--overwrite` | — | re-run stages even if outputs exist |

Tip: run once with `--dry-run` first to check the plan without training.
To retry or isolate SACCELERATOR methods without rerunning STORIES or
dashboard preparation, use `--saccelerator-only --saccelerator-methods spagcn`.

## 4. Launch the dashboard

If you ran the pipeline with `--serve`, the dashboard is already up at
<http://127.0.0.1:8050>. Otherwise, from the **output directory**:

```bash
bash /path/to/output_dir/serve_dashboard.sh          # port 8050
bash /path/to/output_dir/serve_dashboard.sh 8051     # custom port
```

or directly, setting the pipeline output directory:

```bash
BALLISTIC_DATA_DIR=/path/to/output_dir \
  conda run -n ballistic_env python scripts/dashboard.py serve --port 8050
```
The dashboard is then visible at <http://localhost:8050/>. If you run the dashboard on a ssh server, you will need to build a bridge between the server and your machine, using 
```bash
ssh -N -L 8050:localhost:8050 ssh_alias
```


The dashboard shows, per timepoint pair: the real and predicted (virtual)
cells, the spatial domains (SACCELERATOR consensus), and the transition
flows between domains (population-level unbalanced OT, with a shuffled-input
null model). `bash /path/to/output_dir/export_dashboard.sh` re-runs the
dashboard exports (spatial domains, domain composition, transition matrices,
significant transitions) into the output directory's `dashboard/` folder.



## Citation

If you use Ballistic, please cite the Ballistic preprint (to come) 


