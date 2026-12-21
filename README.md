# SpillGATE

**Evolutionary proximity labels and graph neural networks identify sequence signatures associated with influenza A host transitions**

SpillGATE is a graph attention network (GAT) framework for sequence-based risk stratification of influenza A viruses (IAV). Instead of learning from sampling-host annotations (which largely reflect post-spillover adaptation), the models are trained on **evolutionary proximity proxy labels** derived from the genetic proximity of avian strains to human and swine viruses. Each strain is scored against four proxy classes:

| Label | Class | Proxy signal for |
|---:|---|---|
| 0 | Avian | avian-associated strains |
| 1 | A→H | transition to human |
| 2 | A→S | transition to swine |
| 3 | A→H&S | transition to both human and swine |

Each strain is represented as a residue graph: nodes carry per-residue embeddings from a pretrained protein language model (ESM-2, reduced by PCA) and edges encode either **local sequence adjacency** or **shared functional domains**. SpillGATE couples the two graph views (one local, one functional) through a gated attention fusion.

> **Repository status.** The accompanying manuscript is in preparation; citation details and pretrained model weights will be added in the final release. The repository currently contains the three model-building stages as separate scripts: ESM-2 embedding extraction (`esm_preprocess.py`), single-view GAT training (`spillgate.py`), and dual-view fusion training (`fusion_train.py`), together with a 50-strain example dataset in `example_data/`. Prediction and residue-attribution utilities are being consolidated and will be added as they are finalized.

## Workflow

```mermaid
flowchart LR
    S[Strain sequences] --> E[ESM-2 per-residue embeddings]
    E --> P[PCA to 20-d per residue]
    P --> L["GAT view 1: local sequence-adjacency edges"]
    P --> F["GAT view 2: functional-domain edges"]
    L --> Fuse[Gated attention fusion]
    F --> Fuse
    Fuse --> O["Proxy class: Avian / A→H / A→S / A→H&S"]
```

## Repository structure

```text
SpillGATE/
├── spillgate.py          # single-view GAT training (subcommand: train)
├── esm_preprocess.py     # ESM-2 per-residue embedding extraction + PCA
├── fusion_train.py       # dual-view fusion training over frozen GAT encoders
├── example_data/         # 50-strain example dataset (see example_data/README.md)
├── requirements.txt      # Python dependencies
├── CITATION.cff          # citation metadata (placeholder until publication)
├── LICENSE               # MIT License
├── .gitignore
└── README.md
```

## Installation

Requires Python 3.9 or later.

```bash
pip install -r requirements.txt
```

A CPU-only installation works for small datasets such as `example_data/`; a CUDA GPU is recommended for the full dataset. `esm_preprocess.py` additionally requires [fair-esm](https://github.com/facebookresearch/esm), which is included in `requirements.txt`.

## Input data

| File | Format | Description |
|---|---|---|
| `labels.tsv` | `<strain_id>\t<label>` per line, no header | `label` ∈ {0, 1, 2, 3} → Avian, A→H, A→S, A→H&S |
| `sequences.fasta` | FASTA | one sequence per strain (concatenated PB2–PB1–PA–HA–NP–NA); record IDs must match the labels file |
| `connections_local.tsv` | `<strain_id>\t<i-j>\t<i-j>\t...` | local sequence-adjacency edges, one line per strain |
| `connections_function.tsv` | same format | functional-domain edges, one line per strain |
| `esm_pca20/` | `<strain_id>.pt` (or `.npy`) | per-residue ESM-2 embedding after PCA, shape `[seq_len, 20]` |
| `aa2feature.tsv` | TSV with header `char` + 15 feature columns | AAindex-style residue feature table, only for `-E aaindex` |
| `train_ids.txt`, `val_ids.txt` | one strain ID per line | fixed train / validation split for `-M tv` |

See [`example_data/README.md`](example_data/README.md) for the example dataset and its file formats.

## Quick start

The three stages below run out of the box on `example_data/`: ESM-2 embeddings → one GAT encoder per graph view → fusion head over the pre-trained encoders.

### 1. Per-residue ESM-2 embeddings (`esm_preprocess.py`)

`example_data/esm_pca20/` already contains 20-dimensional embeddings, so this step is only needed for new sequences:

```bash
python esm_preprocess.py \
    -s example_data/sequences.fasta \
    -o example_data/esm_pca20 \
    -m esm2_t33_650M_UR50D --pca 20
```

This writes one `<strain_id>.pt` tensor of shape `[seq_len, 20]` per strain, the fitted `pca_model.pkl` and a `metadata.json`. Add `--pca_only` to skip extraction and run only the PCA reduction on existing `.pt` files.

### 2. Train one GAT encoder per graph view (`spillgate.py`)

```bash
python spillgate.py train -M cv \
    -l example_data/labels.tsv \
    -s example_data/sequences.fasta \
    -c example_data/connections_local.tsv \
    -E esm --esm_dir example_data/esm_pca20 \
    -d 64,128 -n 4,8 -L 1 -b 16 -e 100 -o outputs_local
```

This command runs a grid search over 4 architectures (hidden size 64/128 × 4/8 attention heads, 1 layer), each evaluated with stratified 5-fold cross-validation (`-K 5`). To train the encoder for the functional-domain view, repeat with `-c example_data/connections_function.tsv -o outputs_function`.

For a fixed train/validation split (needed for the `-M tv` fusion example below), switch the mode and provide the two ID lists:

```bash
python spillgate.py train -M tv \
    -t example_data/train_ids.txt -v example_data/val_ids.txt \
    -l example_data/labels.tsv \
    -s example_data/sequences.fasta \
    -c example_data/connections_local.tsv \
    -E esm --esm_dir example_data/esm_pca20 \
    -d 64 -n 4 -L 1 -b 16 -e 100 -o outputs_local

python spillgate.py train -M tv \
    -t example_data/train_ids.txt -v example_data/val_ids.txt \
    -l example_data/labels.tsv \
    -s example_data/sequences.fasta \
    -c example_data/connections_function.tsv \
    -E esm --esm_dir example_data/esm_pca20 \
    -d 64 -n 4 -L 1 -b 16 -e 100 -o outputs_function
```

In `-E esm` mode the embeddings are read from `--esm_dir`; alternative residue encodings are `-E aaindex` (with `-f example_data/aa2feature.tsv`) and `-E onehot`.

### 3. Train the fusion head over the trained views (`fusion_train.py`)

```bash
python fusion_train.py -M tv --fusion gated \
    -l example_data/labels.tsv \
    -s example_data/sequences.fasta \
    --esm_dir example_data/esm_pca20 \
    -c example_data/connections_function.tsv example_data/connections_local.tsv \
    --gat_ckpts outputs_function/L1-64-4/models/best_model.pth \
                outputs_local/L1-64-4/models/best_model.pth \
    --struct_names function local6 \
    -t example_data/train_ids.txt -v example_data/val_ids.txt \
    -b 8 -e 100 --lr 1e-3 -o fusion_outputs
```

`--gat_ckpts` lists the `best_model.pth` file of each view produced by `spillgate.py train`; the matching `best_model.meta.pt` must sit in the same directory. The order of `-c`, `--gat_ckpts` and `--struct_names` must be identical. Encoders are frozen and only the fusion head is trained. Use `--fusion concat` for the static-weight concatenation baseline, or `-M cv -K 5` for stratified K-fold cross-validation.

### `esm_preprocess.py` options

| Option | Default | Description |
|---|---|---|
| `-s, --fasta_file` | required | sequence FASTA |
| `-o, --outdir` | required | output directory for `<id>.pt`, `pca_model.pkl` and `metadata.json` |
| `-m, --model` | required | ESM-2 model: `esm2_t6_8M_UR50D`, `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D` or `esm2_t36_3B_UR50D` |
| `--pca` | off | PCA target dimension (e.g. `20`); existing `.pt` files in `--outdir` are overwritten in place |
| `--pca_sample` | `50000` | maximum number of randomly sampled residues used to fit PCA |
| `--pca_only` | off | skip extraction and run PCA on existing `.pt` files only |
| `--device` | auto | `cuda` or `cpu` |

### `spillgate.py train` options

| Option | Default | Description |
|---|---|---|
| `-M, --mode` | required | `cv`: stratified K-fold cross-validation; `tv`: fixed train/validation split |
| `-l, --labels_file` | required | label file (`<id>\t<label>`) |
| `-s, --fasta_file` | required | sequence FASTA |
| `-c, --connections_file` | required | edge file for one graph view |
| `-d, --hidden_dim` | required | comma-separated hidden sizes, e.g. `64,128` |
| `-n, --head_num` | required | comma-separated attention head counts, e.g. `4,8` |
| `-L, --num_layers` | required | comma-separated layer counts (`1`, `2` or `3`), e.g. `1,2,3` |
| `-b, --batch_size` | required | mini-batch size |
| `-e, --epochs` | required | maximum number of epochs |
| `-E, --encoding` | `aaindex` | residue encoding: `aaindex`, `onehot` or `esm` |
| `--esm_dir` | — | directory with per-strain ESM-2 embeddings (required for `-E esm`) |
| `-f, --features_file` | — | residue feature table (required for `-E aaindex`) |
| `-t, --train_ids` / `-v, --val_ids` | — | ID lists for `-M tv` |
| `-a, --all_ids` | all strains | optional ID subset for `-M cv` |
| `-K, --kfold` | `5` | number of CV folds |
| `-S, --seed` | `66` | random seed (NumPy, PyTorch, fold assignment, shuffling) |
| `-o, --outdir` | `outputs` | output directory |
| `-p, --dropout` | `0.2` | dropout rate |
| `-w, --weight_decay` | `1e-5` | Adam weight decay |
| `-g, --max_grad_norm` | `1.0` | gradient clipping norm |
| `--lr` | tuned per configuration | learning-rate override for all configurations |
| `--num_workers` | `0` | DataLoader worker processes |
| `--cache_dir` / `--no_cache` | `<outdir>/cache` | parsed-graph cache location / disable caching |
| `--class_names` | `Avian,A→H,A→S,A→H&S` | class names for figures, in label order |
| `--device` | auto | `cuda` or `cpu` |

Each architecture configuration (layers, hidden size, heads) uses the learning rate found by the authors' hyper-parameter search, stored in `LR_TABLE` in `spillgate.py`. If a requested combination has no entry, the script stops with a message; pass `--lr` explicitly or add an entry to `LR_TABLE`.

### `fusion_train.py` options

| Option | Default | Description |
|---|---|---|
| `-M, --mode` | required | `cv`: stratified K-fold cross-validation; `tv`: fixed train/validation split |
| `--fusion` | required | `concat`: static softmax-weighted concatenation (baseline); `gated`: sample-wise gated attention |
| `-l, --labels_file` | required | label file (`<id>\t<label>`) |
| `-s, --fasta_file` | required | sequence FASTA |
| `--esm_dir` | required | directory with per-strain ESM-2 embeddings (fusion uses ESM embeddings) |
| `-c, --connections_files` | required | one edge file per graph view, in checkpoint order |
| `--gat_ckpts` | required | one `best_model.pth` per view (with `best_model.meta.pt` alongside) |
| `--struct_names` | `struct0`, `struct1`, ... | view names in checkpoint order, e.g. `function local6` |
| `--common_dim` | `256` | `[gated]` projection dimension shared by all views |
| `-b, --batch_size` | `8` | mini-batch size (all views share one strain order) |
| `-e, --epochs` | `100` | maximum number of epochs |
| `--lr` | `1e-3` | learning rate of the fusion head |
| `-p, --dropout` | `0.0` | dropout in the fusion head |
| `-w, --weight_decay` | `0.0` | Adam weight decay |
| `--patience` | `20` | early-stopping patience in epochs (monitors validation macro-F1) |
| `-t, --train_ids` / `-v, --val_ids` | — | ID lists for `-M tv` |
| `-a, --all_ids` | all strains | optional ID subset for `-M cv` |
| `-K, --kfold` | `5` | number of CV folds |
| `-S, --seed` | `66` | random seed |
| `-o, --outdir` | `fusion_outputs` | output directory |
| `--cache_dir` / `--no_cache` | `<outdir>/cache` | parsed-graph cache location / disable caching |
| `--device` | auto | `cuda` or `cpu` |

## Outputs

```text
esm_pca20/                            # from esm_preprocess.py
├── <strain_id>.pt                    # [seq_len, dim] float32 per-residue embedding
├── pca_model.pkl                     # fitted PCA (only with --pca)
└── metadata.json                     # model, raw/pca/final dims, variance retained, FASTA name

outputs/                              # from spillgate.py train
├── grid_summary.csv                  # one row per configuration, sorted by validation macro-F1
└── L1-64-4/
    ├── fold1/ ... fold5/             # omitted in -M tv mode
    │   ├── models/best_model.pth         # best checkpoint
    │   ├── models/best_model.meta.pt     # architecture metadata (needed to rebuild the encoder)
    │   ├── roc/val_roc_raw.tsv           # per-strain validation probabilities: sample_id, true_label, probs
    │   ├── losses/L1-64-4_fold1.jpg      # train / validation loss curves
    │   ├── roc_curves.png
    │   ├── pr_curves.png
    │   └── confusion_matrix.png

fusion_outputs/                       # from fusion_train.py
└── gated/                            # one directory per fusion type
    ├── fold1/ ... fold5/             # omitted in -M tv mode
    │   ├── models/fusion_best.pth        # fusion head checkpoint
    │   ├── models/fusion_best.meta.pt    # fusion metadata (fusion, n_struct, struct_names, num_classes, ...)
    │   ├── roc/val_roc_raw.tsv
    │   ├── losses/fusion_gated_fold1.jpg
    │   ├── roc_curves.png
    │   ├── pr_curves.png
    │   └── confusion_matrix.png
    ├── cv_metrics_summary.csv        # per-fold metrics with mean / std rows (-M cv only)
    ├── cv_loss_curves.png            # mean ± std loss across folds (-M cv only)
    └── metrics.csv                   # -M tv only
```

`grid_summary.csv` contains `combo, hidden_dim, heads, layers, lr, weight_decay, max_grad_norm` followed by validation metrics. In `-M cv` mode each metric is reported as `*_mean` and `*_std` across folds (`val_acc`, `val_precision`, `val_recall`, `val_f1`, `val_bal_acc`, `val_gmean`, plus `best_metric_value` and `best_epoch`); in `-M tv` mode per-split values are reported together with the corresponding `train_*` metrics. Fusion metrics are `best_val_f1, best_epoch, final_acc, final_precision, final_recall, final_f1, final_bal_acc, final_gmean`.

## Example data

`example_data/` contains a 50-strain subset (21/9/12/8 strains of classes 0/1/2/3) with sequences, both edge files, labels, 20-d ESM-2 embeddings, the AAindex feature table and fixed train/validation ID lists; see [`example_data/README.md`](example_data/README.md). It is intended for checking the installation and the quick-start commands, not for drawing biological conclusions.

## Implementation notes

- **Embedding extraction.** `esm_preprocess.py` uses the last transformer layer of ESM-2, drops the BOS/EOS tokens and stores one `[seq_len, embed_dim]` tensor per strain; existing files are skipped so an interrupted run can be resumed. PCA is fitted on at most `--pca_sample` randomly sampled residues (fixed seed), then every `.pt` file is projected in place; `pca_model.pkl` maps new strains into the same space.
- **Class imbalance.** Training uses cross-entropy with inverse-frequency class weights computed on each training split.
- **Model selection and early stopping.** In `-M cv` mode the checkpoint is selected by validation macro-F1. Training stops early after 8, 16 or 20 epochs without improvement for 1-, 2- and 3-layer networks, respectively. In `-M tv` mode the validation split is held out for the final evaluation, so selection follows the training loss.
- **Fusion.** The per-view GAT encoders are frozen; only the fusion head is trained. `concat` learns one softmax-normalised scalar weight per view and concatenates the weighted embeddings; `gated` projects each view embedding to `--common_dim` and uses a two-layer MLP to produce sample-wise softmax weights. All views share one shuffled strain order per epoch, so every mini-batch holds the same strains in every view. Early stopping monitors validation macro-F1 (`--patience`, default 20 epochs). `fusion_train.py` imports the GAT module, data loading and plotting helpers from `spillgate.py`, so keep both files in the same directory.
- **Caching.** Parsed graphs are cached under `<outdir>/cache/` with a file name hashed from the input files (and, for `fusion_train.py`, from the edge file of each view), so switching datasets or edge files never reuses a stale cache. The cache can be deleted at any time; `--no_cache` disables it.
- **Reproducibility.** The seed controls NumPy, PyTorch, the stratified fold assignment and DataLoader shuffling.

## Citation

The manuscript is in preparation; citation details will be added to `CITATION.cff` upon publication.

## License

This repository is released under the [MIT License](LICENSE).

## Acknowledgements

Residue embeddings are produced with ESM-2 (Lin et al., *Science*, 2023). This code builds on PyTorch, PyTorch Geometric, scikit-learn, Biopython, pandas and Matplotlib.