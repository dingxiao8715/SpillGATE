# Example data (50-strain subset)

A small, self-contained subset of the SpillGATE dataset so that every command in
the top-level `README.md` runs out of the box (~48 MB in total). It is meant for
installation checks and workflow demonstrations only, not for biological
conclusions.

## Contents

```text
example_data/
├── labels.tsv                 # <strain_id>\t<label>, no header (labels 0..3), 50 strains
├── sequences.fasta            # one protein sequence per strain (concatenated PB2-PB1-PA-HA-NP-NA)
├── connections_local.tsv      # local sequence-adjacency edges (~22400 per strain, ~10.6 MB)
├── connections_function.tsv   # functional-domain edges from the full edge set (~50000 per strain, ~23.9 MB)
├── esm_pca20/                 # 50 files <strain_id>.pt, each a float32 tensor of shape [seq_len, 20]
├── aa2feature.tsv             # AAindex residue feature table for -E aaindex (header: char + 15 features)
├── train_ids.txt              # 40 strain IDs for the fixed train split (-M tv -t)
└── val_ids.txt                # 10 strain IDs for the fixed validation split (-M tv -v)
```

## Composition

- 50 strains sampled at random (seed 66) from the 1,000-strain test set, stratified by proxy class:
  class 0 (Avian) 21, class 1 (A→H) 9, class 2 (A→S) 12, class 3 (A→H&S) 8.
- `train_ids.txt` / `val_ids.txt`: stratified 40 / 10 split (seed 66); validation set:
  class 0 ×4, class 1 ×2, class 2 ×2, class 3 ×2.
- `connections_local.tsv`: the edge lines of these strains from the test connections file.
- `connections_function.tsv`: the functional-domain edge lines of the same strains taken from
  the full functional-edge file so that the dual-view `fusion_train.py` example can be run.
- `esm_pca20/`: the pre-computed ESM-2 (esm2_t33_650M_UR50D, 1280-d) embeddings of these
  strains reduced to 20 dimensions by PCA.

## File formats

- **labels.tsv** — two tab-separated columns, no header. `label` is an integer in
  `{0, 1, 2, 3}`, mapping to `Avian`, `A→H`, `A→S`, `A→H&S`.
- **sequences.fasta** — standard FASTA; the record ID matches the IDs used in
  `labels.tsv` and the edge files. Residue indices in the edge files are 0-based
  positions in this concatenated sequence.
- **connections_*.tsv** — one strain per line:
  `<strain_id>\t<i-j>\t<i-j>\t...`, where `i-j` is an undirected residue pair.
- **esm_pca20/** — one file per strain named `<strain_id>.pt` (or `.npy`)
  containing the per-residue ESM-2 embedding after PCA, shape `[seq_len, 20]`.
- **aa2feature.tsv** — tab-separated feature table whose first column `char`
  holds the one-letter residue code followed by 15 numeric features; used only
  with `spillgate.py train -E aaindex -f example_data/aa2feature.tsv`.
- **train_ids.txt / val_ids.txt** — one strain ID per line; define the fixed split
  for `-M tv`.

`*.pt` files are ignored globally by `.gitignore`; `example_data/**/*.pt` is
explicitly exempted so the demo embeddings are tracked.