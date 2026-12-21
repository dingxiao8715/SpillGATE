#!/usr/bin/env python3
"""esm_preprocess.py - per-residue ESM-2 embeddings for SpillGATE.

Extracts per-residue representations from a pretrained ESM-2 model for every
sequence in a FASTA file and optionally reduces them with PCA.  The output is
one ``<strain_id>.pt`` tensor of shape ``[seq_len, dim]`` per strain, which is
the format expected by ``spillgate.py train -E esm --esm_dir`` and
``fusion_train.py --esm_dir``.

Usage
-----
# extraction + PCA to 20 dimensions
python esm_preprocess.py -s example_data/sequences.fasta -o example_data/esm_pca20 \
    -m esm2_t33_650M_UR50D --pca 20

# PCA only, on existing .pt embeddings (skips extraction)
python esm_preprocess.py -s example_data/sequences.fasta -o example_data/esm_pca20 \
    -m esm2_t33_650M_UR50D --pca 20 --pca_only

# small model (480-d embeddings, no reduction)
python esm_preprocess.py -s sequences.fasta -o esm_480 -m esm2_t12_35M_UR50D

Notes
-----
* The last transformer layer is used and the BOS/EOS tokens are removed.
* Existing ``<strain_id>.pt`` files are skipped, so an interrupted run resumes
  where it stopped.
* PCA is fitted on at most ``--pca_sample`` randomly sampled residues (fixed
  seed) and then applied to every ``.pt`` file in place; the fitted model is
  saved as ``pca_model.pkl`` so new strains can be projected into the same
  space without refitting.
* Requires ``fair-esm`` (``pip install fair-esm``).
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
from Bio import SeqIO

# ESM-2 model registry: name -> (hub name, repr layer, embedding dim).
ESM_MODELS = {
    "esm2_t6_8M_UR50D":    ("esm2_t6_8M_UR50D",    6,  320),
    "esm2_t12_35M_UR50D":  ("esm2_t12_35M_UR50D",  12,  480),
    "esm2_t30_150M_UR50D": ("esm2_t30_150M_UR50D", 30,  640),
    "esm2_t33_650M_UR50D": ("esm2_t33_650M_UR50D", 33, 1280),
    "esm2_t36_3B_UR50D":   ("esm2_t36_3B_UR50D",   36, 2560),
}


def extract_embeddings(fasta_file, outdir, model_name, device):
    """Write one ``<id>.pt`` tensor (seq_len, embed_dim) per sequence.

    Returns ``(repr_layer, embed_dim, n_done)``.  Sequences whose output file
    already exists are skipped.
    """
    try:
        import esm
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise ImportError(
            "esm_preprocess.py requires fair-esm. Install it with: pip install fair-esm") from exc

    hub_name, repr_layer, embed_dim = ESM_MODELS[model_name]
    print(f"Loading ESM model {hub_name} (repr layer {repr_layer}, embed dim {embed_dim}) ...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(hub_name)
    model = model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()

    sequences = [(str(record.id), str(record.seq))
                 for record in SeqIO.parse(fasta_file, "fasta")]
    n_total = len(sequences)
    print(f"Sequences in FASTA: {n_total}")
    os.makedirs(outdir, exist_ok=True)

    t0 = time.time()
    n_done = 0
    for i, (name, seq) in enumerate(sequences, start=1):
        out_path = os.path.join(outdir, f"{name}.pt")
        if os.path.exists(out_path):
            n_done += 1
            continue

        _, _, batch_tokens = batch_converter([(name, seq)])
        batch_tokens = batch_tokens.to(device)
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[repr_layer], return_contacts=False)

        # (1, seq_len + 2, embed_dim) -> drop BOS/EOS -> (seq_len, embed_dim)
        seq_emb = results["representations"][repr_layer][0, 1:len(seq) + 1, :].cpu()
        torch.save(seq_emb, out_path)
        n_done += 1

        if i % 100 == 0 or i == n_total:
            elapsed = time.time() - t0
            print(f"  [{i}/{n_total}] {i / max(elapsed, 1e-9):.1f} seq/s")

    print(f"Embeddings ready: {n_done} files in {time.time() - t0:.1f}s -> {outdir}")
    return repr_layer, embed_dim, n_done


def apply_pca(embed_dir, target_dim, max_sample_rows=50000):
    """Fit PCA on a random sample of residues and project all .pt files in place.

    Returns the fitted PCA object, or ``None`` if the embeddings already have
    ``target_dim`` or fewer features.
    """
    from sklearn.decomposition import PCA

    pt_files = sorted(f for f in os.listdir(embed_dir) if f.endswith(".pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt embedding files found in {embed_dir}")

    # Pass 1: count residues per file
    file_info = []
    total_rows = 0
    for fname in pt_files:
        n_rows = torch.load(os.path.join(embed_dir, fname), weights_only=True).shape[0]
        file_info.append((fname, n_rows))
        total_rows += n_rows

    first_dim = torch.load(os.path.join(embed_dir, pt_files[0]), weights_only=True).shape[1]
    if first_dim <= target_dim:
        print(f"  Warning: embeddings already have {first_dim} dims (<= {target_dim}); PCA skipped.")
        return None

    sample_ratio = min(1.0, max_sample_rows / total_rows)
    print(f"  {len(pt_files)} files, {total_rows:,} residues; "
          f"sampling {sample_ratio * 100:.2f}% of residues to fit PCA")

    # Pass 2: collect sampled residues (fixed seed -> reproducible PCA fit)
    print("  Pass 1/2: collecting sampled residues ...")
    np.random.seed(42)
    sampled = []
    for i, (fname, n_rows) in enumerate(file_info, start=1):
        emb = torch.load(os.path.join(embed_dir, fname), weights_only=True).numpy()
        k = max(1, int(n_rows * sample_ratio))
        idx = np.random.choice(n_rows, size=k, replace=False)
        sampled.append(emb[idx])
        if i % 200 == 0:
            print(f"    [{i}/{len(pt_files)}] sampled")
    sample_matrix = np.concatenate(sampled, axis=0)
    del sampled
    print(f"  PCA fit matrix: {sample_matrix.shape}")

    # Pass 3: fit PCA
    t0 = time.time()
    pca = PCA(n_components=target_dim)
    pca.fit(sample_matrix)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    print(f"  PCA fit done in {time.time() - t0:.1f}s; "
          f"variance retained: {cum_var[-1] * 100:.1f}%")
    del sample_matrix

    # Pass 4: project every file and overwrite it in place
    print(f"  Pass 2/2: transforming {len(pt_files)} files ...")
    t0 = time.time()
    for i, (fname, _) in enumerate(file_info, start=1):
        path = os.path.join(embed_dir, fname)
        emb = torch.load(path, weights_only=True).numpy()  # (L, raw_dim)
        reduced = pca.transform(emb)                        # (L, target_dim)
        torch.save(torch.tensor(reduced, dtype=torch.float32), path)
        if i % 200 == 0 or i == len(file_info):
            print(f"    [{i}/{len(file_info)}] transformed")
    print(f"  Projection done in {time.time() - t0:.1f}s")

    pca_path = os.path.join(embed_dir, "pca_model.pkl")
    with open(pca_path, "wb") as fh:
        pickle.dump(pca, fh)
    print(f"  PCA model saved: {pca_path}")
    return pca


def build_parser():
    parser = argparse.ArgumentParser(
        prog="esm_preprocess.py",
        description="Extract per-residue ESM-2 embeddings and optionally reduce them with PCA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-s", "--fasta_file", required=True,
                        help="FASTA file with one sequence per strain")
    parser.add_argument("-o", "--outdir", required=True,
                        help="Output directory for <id>.pt embeddings, pca_model.pkl and metadata.json")
    parser.add_argument("-m", "--model", required=True, choices=list(ESM_MODELS),
                        help="ESM-2 model used to generate the embeddings")
    parser.add_argument("--pca", type=int, default=None,
                        help="Reduce embeddings to this many dimensions with PCA (e.g. 20); "
                             "the .pt files in --outdir are overwritten in place")
    parser.add_argument("--pca_sample", type=int, default=50000,
                        help="Maximum number of randomly sampled residues used to fit PCA")
    parser.add_argument("--pca_only", action="store_true",
                        help="Skip extraction and only run PCA on existing .pt files in --outdir")
    parser.add_argument("--device", default=None, help="cuda / cpu; auto-detected when omitted")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pca is not None and args.pca < 1:
        parser.error("--pca must be >= 1")
    if args.pca_sample < 1:
        parser.error("--pca_sample must be >= 1")

    device = (torch.device(args.device) if args.device
              else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    _, _, embed_dim = ESM_MODELS[args.model]

    print("=" * 60)
    print("ESM-2 residue embedding extraction")
    print(f"  FASTA:      {args.fasta_file}")
    print(f"  Output:     {args.outdir}")
    print(f"  Model:      {args.model} (embed dim {embed_dim})")
    print(f"  PCA:        {args.pca if args.pca is not None else 'off'}")
    print(f"  PCA sample: {args.pca_sample:,} residues")
    print(f"  PCA only:   {args.pca_only}")
    print(f"  Device:     {device}")
    print("=" * 60)

    if not args.pca_only:
        extract_embeddings(args.fasta_file, args.outdir, args.model, device)
    else:
        if not os.path.isdir(args.outdir):
            raise SystemExit(f"Output directory not found: {args.outdir}")
        n_pt = sum(1 for f in os.listdir(args.outdir) if f.endswith(".pt"))
        print(f"PCA-only mode: skipping extraction, found {n_pt} .pt files in {args.outdir}")

    pca = None
    if args.pca is not None:
        # Note: PCA overwrites the .pt files in --outdir in place.
        pca = apply_pca(args.outdir, args.pca, max_sample_rows=args.pca_sample)

    # Record the dimension actually stored on disk.
    pt_files = sorted(f for f in os.listdir(args.outdir) if f.endswith(".pt"))
    actual_dim = (int(torch.load(os.path.join(args.outdir, pt_files[0]), weights_only=True).shape[1])
                  if pt_files else embed_dim)
    variance_retained = (float(np.cumsum(pca.explained_variance_ratio_)[-1])
                         if pca is not None else None)

    meta = {
        "model": args.model,
        "raw_embed_dim": embed_dim,
        "pca_target_dim": args.pca,
        "pca_sample_rows": args.pca_sample,
        "actual_dim": actual_dim,
        "variance_retained": variance_retained,
        "fasta_file": os.path.basename(args.fasta_file),
    }
    meta_path = os.path.join(args.outdir, "metadata.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\nDone. Output: {args.outdir} | final dim: {actual_dim}"
          + (f" | variance retained: {variance_retained * 100:.1f}%" if variance_retained else ""))
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()