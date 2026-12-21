#!/usr/bin/env python3
"""fusion_train.py - dual-view fusion training for SpillGATE.

Each graph view (e.g. functional-domain edges and local sequence-adjacency
edges) is encoded by its own pre-trained and frozen GAT encoder produced by
``spillgate.py train``.  This script rebuilds those encoders from their
checkpoints (``best_model.pth`` + ``best_model.meta.pt``) and trains a fusion
head on top of them:

concat  ConcatFusion - one softmax-normalised scalar weight per view followed
        by concatenation (baseline).
gated   GatedAttentionFusion - each view embedding is projected to a common
        dimension and a small gating MLP produces sample-wise softmax weights.

Inputs are ESM-2 per-strain embeddings (``esm_preprocess.py``), the label file,
the FASTA file and one edge file per view.  Shared data loading, the GAT
module and plotting utilities are imported from ``spillgate.py``.

Modes
-----
tv  fixed train/validation split given by ``-t`` / ``-v`` (ID lists).
cv  stratified K-fold cross-validation over all aligned strains (or ``-a``).

Examples
--------
# train one encoder per view first (see README), e.g.
#   python spillgate.py train -M tv -t ... -v ... -c example_data/connections_function.tsv \
#       -E esm --esm_dir example_data/esm_pca20 -d 64 -n 4 -L 1 -b 16 -e 100 -o outputs_function

python fusion_train.py -M tv --fusion gated \
    -l example_data/labels.tsv -s example_data/sequences.fasta \
    --esm_dir example_data/esm_pca20 \
    -c example_data/connections_function.tsv example_data/connections_local.tsv \
    --gat_ckpts outputs_function/L1-64-4/models/best_model.pth \
                outputs_local/L1-64-4/models/best_model.pth \
    --struct_names function local6 \
    -t example_data/train_ids.txt -v example_data/val_ids.txt \
    -b 8 -e 100 --lr 1e-3 -o fusion_outputs

# 5-fold cross-validation over the fixed encoders
python fusion_train.py -M cv -K 5 --fusion gated \
    -l example_data/labels.tsv -s example_data/sequences.fasta \
    --esm_dir example_data/esm_pca20 \
    -c example_data/connections_function.tsv example_data/connections_local.tsv \
    --gat_ckpts <ckpt_function> <ckpt_local> \
    --struct_names function local6 -o fusion_outputs_cv
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Sampler
from torch_geometric.loader import DataLoader

from spillgate import (
    GAT,
    build_cache_path,
    compute_metrics,
    load_dataset,
    load_roc_tsv,
    plot_curves,
    plot_loss_curve,
    read_id_list,
    save_confusion_matrix,
    save_roc_tsv,
)


# ----------------------------------------------------------------------------
# Metrics and figures specific to fusion runs
# ----------------------------------------------------------------------------
def save_metrics_csv(folds_metrics, out_csv):
    """Write a list of metric dictionaries (one per fold / run) as CSV."""
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    pd.DataFrame(folds_metrics).to_csv(out_csv, index=False)
    return out_csv


def aggregate_cv_metrics(folds_metrics, out_csv):
    """Summarise per-fold metrics: one row per fold followed by mean and std rows."""
    df = pd.DataFrame(folds_metrics)
    df.insert(0, "fold", range(1, len(df) + 1))
    numeric_cols = [c for c in df.columns
                    if c != "fold" and pd.api.types.is_numeric_dtype(df[c])]
    mean_row = {"fold": "mean", **{c: df[c].mean() for c in numeric_cols}}
    std_row = {"fold": "std", **{c: df[c].std() for c in numeric_cols}}
    result = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    result.to_csv(out_csv, index=False)
    return result


def plot_cv_loss_curves(all_train_losses, all_val_losses, out_path):
    """Plot mean loss curves across folds with +/-1 std shading.

    Folds may stop at different epochs; shorter curves are NaN-padded.
    """
    max_len = max(max(len(v) for v in all_train_losses),
                  max(len(v) for v in all_val_losses))

    def pad_and_stack(curves):
        return np.array([c + [np.nan] * (max_len - len(c)) for c in curves], dtype=np.float64)

    train_arr = pad_and_stack(all_train_losses)
    val_arr = pad_and_stack(all_val_losses)
    epochs = np.arange(1, max_len + 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    for arr, color, label in ((train_arr, "blue", "Train"), (val_arr, "red", "Val")):
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        ax.plot(epochs, mean, color=color, lw=2, label=f"{label} (mean)")
        ax.fill_between(epochs, mean - std, mean + std, alpha=0.2, color=color)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training Loss Curves (Cross-Validation)", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ----------------------------------------------------------------------------
# Encoder rebuilding and fusion heads
# ----------------------------------------------------------------------------
def emb_dim_from_meta(meta):
    """Width of the pooled graph embedding produced by a GAT checkpoint."""
    if meta["num_layers"] == 3:
        return meta["hidden_dim"]  # last layer collapses heads into hidden_dim
    return meta["hidden_dim"] * meta["heads"]


def rebuild_gat(ckpt_path):
    """Rebuild a frozen GAT encoder from ``best_model.pth`` + ``best_model.meta.pt``."""
    meta_path = ckpt_path.replace(".pth", ".meta.pt")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found: {meta_path} (needed to rebuild the encoder).")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    meta = torch.load(meta_path, map_location="cpu", weights_only=False)
    gat = GAT(input_dim=meta["input_dim"], hidden_dim=meta["hidden_dim"],
              output_dim=meta["num_classes"], heads=meta["heads"],
              num_layers=meta["num_layers"], dropout=meta.get("dropout", 0.0))
    gat.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    return gat, meta


class SharedOrderSampler(Sampler):
    """Yield a shared, externally shuffled index list.

    All views iterate the same order, so the k-th graph of every view in a
    mini-batch is always the same strain.
    """

    def __init__(self, order):
        self.order = order

    def __iter__(self):
        return iter(self.order)

    def __len__(self):
        return len(self.order)


class ConcatFusion(nn.Module):
    """Static view weighting followed by concatenation (baseline fusion)."""

    def __init__(self, gats, emb_dims, num_classes, dropout=0.0):
        super().__init__()
        self.gats = nn.ModuleList(gats)
        self.alpha = nn.Parameter(torch.ones(len(gats)))  # softmax-normalised view weights
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(sum(emb_dims), num_classes)

    def forward(self, batches):
        alpha = torch.softmax(self.alpha, dim=0)
        embs = []
        for i, (gat, batch) in enumerate(zip(self.gats, batches)):
            with torch.no_grad():  # encoders stay frozen
                emb = gat.encode(batch.x, batch.edge_index, batch.batch)
            embs.append(emb * alpha[i])
        fused = self.dropout(torch.cat(embs, dim=1))
        return self.classifier(fused)


class GatedAttentionFusion(nn.Module):
    """Sample-wise gated attention over view embeddings.

    Each view embedding is projected to ``common_dim``; a small MLP maps the
    concatenated projections to one softmax weight per view (per strain), and
    the weighted sum is classified.
    """

    def __init__(self, gats, emb_dims, num_classes, common_dim=256, dropout=0.0):
        super().__init__()
        self.gats = nn.ModuleList(gats)
        self.n = len(gats)
        self.projections = nn.ModuleList([nn.Linear(d, common_dim) for d in emb_dims])
        self.gate = nn.Sequential(
            nn.Linear(common_dim * self.n, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.n),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(common_dim, num_classes)

    def forward(self, batches):
        proj_embs = []
        for gat, proj, batch in zip(self.gats, self.projections, batches):
            with torch.no_grad():  # encoders stay frozen
                emb = gat.encode(batch.x, batch.edge_index, batch.batch)
            proj_embs.append(proj(emb))                      # (B, common_dim)
        stack = torch.stack(proj_embs, dim=1)                # (B, n_views, common_dim)
        cat = stack.reshape(stack.size(0), -1)               # (B, n_views * common_dim)
        weights = torch.softmax(self.gate(cat), dim=1)       # (B, n_views)
        fused = (weights.unsqueeze(-1) * stack).sum(dim=1)   # (B, common_dim)
        return self.classifier(self.dropout(fused))


def build_fusion(fusion_type, gats, metas, common_dim=256, dropout=0.0):
    """Create the fusion head matching ``fusion_type`` and the encoder metadata."""
    emb_dims = [emb_dim_from_meta(m) for m in metas]
    num_classes = metas[0]["num_classes"]
    if fusion_type == "concat":
        return ConcatFusion(gats, emb_dims, num_classes, dropout=dropout)
    if fusion_type == "gated":
        return GatedAttentionFusion(gats, emb_dims, num_classes,
                                    common_dim=common_dim, dropout=dropout)
    raise ValueError(f"Unknown fusion type: {fusion_type}")


# ----------------------------------------------------------------------------
# Data alignment
# ----------------------------------------------------------------------------
def load_structures(connections_files, struct_names, labels_file, fasta_file,
                    esm_dir, cache_dir=None, use_cache=True):
    """Load one graph view per edge file; sequences, labels and embeddings are shared."""
    structs = []
    input_dim = None
    for name, conn_file in zip(struct_names, connections_files):
        cache_path = None
        if use_cache and cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = build_cache_path(
                cache_dir, "esm", labels_file=labels_file, fasta_file=fasta_file,
                connections_file=conn_file, esm_dir=esm_dir)
        print(f"\nLoading view [{name}] edges={conn_file}")
        graphs, view_dim, labels_dict = load_dataset(
            features_file=None, labels_file=labels_file, fasta_file=fasta_file,
            connections_file=conn_file, encoding="esm", esm_dir=esm_dir,
            cache_path=cache_path, verbose=True)
        if input_dim is None:
            input_dim = view_dim
        elif view_dim != input_dim:
            raise ValueError(f"View [{name}] has embedding dim {view_dim}, expected {input_dim}.")
        structs.append({
            "name": name,
            "n2g": {g.sample_names: g for g in graphs},
            "labels": labels_dict,
        })
    return structs, input_dim


def build_aligned(structs, id_list):
    """Return per-view graph lists following one common strain order.

    Strains missing in any view are reported and skipped.
    """
    common = [sid for sid in id_list if all(sid in s["n2g"] for s in structs)]
    missing = [sid for sid in id_list if sid not in common]
    if missing:
        print(f"  WARNING: {len(missing)} ID(s) missing in some views and skipped "
              f"(e.g. {missing[:5]})")
    per_view = [[s["n2g"][sid] for sid in common] for s in structs]
    ref = [g.sample_names for g in per_view[0]]
    for k, graphs in enumerate(per_view[1:], start=1):
        if [g.sample_names for g in graphs] != ref:
            raise RuntimeError(f"View {k} is not aligned with view 0")
    return per_view, common


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_fusion(model, loaders, criterion, device):
    """Return ``(labels, probabilities, mean_loss)`` for a multi-view model."""
    model.eval()
    probs_list, labels_list = [], []
    total_loss = 0.0
    for batches in zip(*loaders):
        batches = [b.to(device) for b in batches]
        y = batches[0].y
        logits = model(batches)
        total_loss += criterion(logits, y).item()
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels_list.append(y.cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    return labels, probs, total_loss / max(1, len(loaders[0]))


def train_fusion_one_split(args, train_per_view, val_per_view, gats, metas,
                           model_out_dir, roc_out_dir, device):
    """Train the fusion head on one split (encoders frozen) and evaluate the best epoch.

    Saves ``fusion_best.pth`` and ``fusion_best.meta.pt`` (read by downstream
    prediction/explanation scripts) plus ``val_roc_raw.tsv``.
    """
    os.makedirs(model_out_dir, exist_ok=True)
    os.makedirs(roc_out_dir, exist_ok=True)

    n_views = len(gats)
    num_classes = metas[0]["num_classes"]
    pin_memory = device.type == "cuda"

    # One shared index order for all views -> every mini-batch holds the same strains.
    shared_order = list(range(len(train_per_view[0])))
    train_sampler = SharedOrderSampler(shared_order)
    train_loaders = [DataLoader(graphs, batch_size=args.batch_size, sampler=train_sampler,
                                num_workers=0, pin_memory=pin_memory)
                     for graphs in train_per_view]
    val_loaders = [DataLoader(graphs, batch_size=args.batch_size, shuffle=False,
                              num_workers=0, pin_memory=pin_memory)
                   for graphs in val_per_view]

    model = build_fusion(args.fusion, gats, metas,
                         common_dim=args.common_dim, dropout=args.dropout).to(device)

    # Keep encoders frozen; only the fusion head is optimised.
    for gat in model.gats:
        for param in gat.parameters():
            param.requires_grad = False
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"  [{args.fusion}] trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    # Inverse-frequency class weights computed on the training labels.
    train_labels = np.array([int(g.y) for g in train_per_view[0]])
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    weights = 1.0 / (counts + 1e-8)
    weights = weights / weights.sum() * num_classes
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))

    optimizer = optim.Adam(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    best_epoch = -1
    best_model_path = os.path.join(model_out_dir, "fusion_best.pth")
    no_improve = 0
    train_loss_list, val_loss_list = [], []

    for epoch in range(args.epochs):
        # Shuffle the shared order once per epoch; every view follows it.
        np.random.shuffle(shared_order)
        model.train()
        for gat in model.gats:
            gat.eval()

        total_loss = 0.0
        for batches in zip(*train_loaders):
            batches = [b.to(device) for b in batches]
            y = batches[0].y
            optimizer.zero_grad()
            logits = model(batches)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / max(1, len(train_loaders[0]))

        val_labels, val_probs, val_loss = predict_fusion(model, val_loaders, criterion, device)
        res = compute_metrics(val_labels, val_probs.argmax(axis=1))

        train_loss_list.append(train_loss)
        val_loss_list.append(val_loss)
        print(f"Epoch {epoch + 1:03d} | TrainLoss={train_loss:.4f} "
              f"ValLoss={val_loss:.4f} ValF1={res['f1']:.4f}")

        if res["f1"] > best_f1:
            best_f1 = res["f1"]
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch + 1} (no improvement for {args.patience} epochs)")
                break

        scheduler.step()

    meta = {
        "fusion": args.fusion,
        "n_struct": n_views,
        "struct_names": [s["name"] for s in metas],
        "num_classes": num_classes,
        "common_dim": args.common_dim,
        "best_epoch": best_epoch,
        "best_f1": best_f1,
    }
    torch.save(meta, os.path.join(model_out_dir, "fusion_best.meta.pt"))

    # ---- Evaluate the best fusion checkpoint ----
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    val_labels, val_probs, _ = predict_fusion(model, val_loaders, criterion, device)
    save_roc_tsv(val_labels, val_probs, os.path.join(roc_out_dir, "val_roc_raw.tsv"))

    metrics = compute_metrics(val_labels, val_probs.argmax(axis=1))
    metrics_out = {
        "best_val_f1": best_f1,
        "best_epoch": best_epoch,
        "final_acc": metrics["acc"],
        "final_precision": metrics["precision"],
        "final_recall": metrics["recall"],
        "final_f1": metrics["f1"],
        "final_bal_acc": metrics["bal_acc"],
        "final_gmean": metrics["gmean"],
    }
    return {
        "metrics": metrics_out,
        "train_loss_list": train_loss_list,
        "val_loss_list": val_loss_list,
    }


def _plot_fusion_curves(combo_dir):
    """Save ROC/PR curves and confusion matrix for a finished fusion split."""
    roc_file = os.path.join(combo_dir, "roc", "val_roc_raw.tsv")
    if os.path.exists(roc_file):
        labels_arr, probs = load_roc_tsv(roc_file)
        plot_curves(labels_arr, probs, os.path.join(combo_dir, "roc_curves.png"), curve="roc")
        plot_curves(labels_arr, probs, os.path.join(combo_dir, "pr_curves.png"), curve="pr")
        preds = probs.argmax(axis=1)
        conf = confusion_matrix(labels_arr, preds, labels=list(range(probs.shape[1])))
        save_confusion_matrix(conf, os.path.join(combo_dir, "confusion_matrix.png"))


def run_fusion(args):
    device = (torch.device(args.device) if args.device
              else torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- Reproducibility ----
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.outdir, exist_ok=True)
    n_views = len(args.gat_ckpts)
    struct_names = args.struct_names

    print("=" * 78)
    print("SpillGATE fusion training")
    print(f"  mode={args.mode}  fusion={args.fusion}  views={n_views} ({', '.join(struct_names)})")
    print(f"  epochs={args.epochs}  batch_size={args.batch_size}  lr={args.lr}  "
          f"dropout={args.dropout}  weight_decay={args.weight_decay}  patience={args.patience}")
    print(f"  device={device}")
    print("=" * 78)

    # ---- 1. Rebuild the frozen per-view encoders ----
    gats, metas = [], []
    for i, ckpt in enumerate(args.gat_ckpts):
        gat, meta = rebuild_gat(ckpt)
        gat = gat.to(device).eval()
        gats.append(gat)
        metas.append({**meta, "name": struct_names[i]})
        print(f"  view[{i}] {struct_names[i]}: {ckpt} "
              f"(L{meta['num_layers']}-{meta['hidden_dim']}-{meta['heads']}, "
              f"emb_dim={emb_dim_from_meta(meta)}, best_epoch={meta.get('best_epoch')})")

    num_classes_set = {m["num_classes"] for m in metas}
    if len(num_classes_set) != 1:
        raise SystemExit(f"All views must share num_classes, got {sorted(num_classes_set)}")

    # ---- 2. Load the graph views (cached per input fingerprint) ----
    use_cache = not args.no_cache
    cache_dir = None
    if use_cache:
        cache_dir = args.cache_dir or os.path.join(args.outdir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
    structs, input_dim = load_structures(
        args.connections_files, struct_names, args.labels_file, args.fasta_file,
        args.esm_dir, cache_dir=cache_dir, use_cache=use_cache)
    print(f"\nLoaded {n_views} views | shared embedding dim={input_dim}")
    for name, s in zip(struct_names, structs):
        print(f"  view [{name}]: {len(s['n2g'])} graphs")

    # ---- 3. Train ----
    if args.mode == "tv":
        train_ids = read_id_list(args.train_ids)
        val_ids = read_id_list(args.val_ids)
        train_per_view, tr_ids = build_aligned(structs, train_ids)
        val_per_view, va_ids = build_aligned(structs, val_ids)
        print(f"Split: train={len(tr_ids)}  val={len(va_ids)}")

        combo_dir = os.path.join(args.outdir, args.fusion)
        result = train_fusion_one_split(
            args, train_per_view, val_per_view, gats, metas,
            model_out_dir=os.path.join(combo_dir, "models"),
            roc_out_dir=os.path.join(combo_dir, "roc"),
            device=device)

        plot_loss_curve(result["train_loss_list"], result["val_loss_list"],
                        name=f"fusion_{args.fusion}", out_dir=os.path.join(combo_dir, "losses"))
        _plot_fusion_curves(combo_dir)
        save_metrics_csv([result["metrics"]], os.path.join(combo_dir, "metrics.csv"))
        print(f"\nDone. Results saved to {combo_dir}")
    else:
        if args.all_ids:
            all_ids = read_id_list(args.all_ids)
        else:
            all_ids = list(structs[0]["n2g"].keys())
        labels0 = structs[0]["labels"]
        usable = [sid for sid in all_ids if all(sid in s["n2g"] for s in structs)]
        if len(usable) < args.kfold:
            raise SystemExit(f"Not enough aligned IDs ({len(usable)}) for {args.kfold}-fold CV.")
        y = np.array([int(labels0[sid]) for sid in usable])

        skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
        splits = list(skf.split(usable, y))
        print(f"Stratified {args.kfold}-fold CV over {len(usable)} aligned strains")

        fold_metrics, all_train_losses, all_val_losses = [], [], []
        for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
            fold_name = f"fold{fold_idx}"
            train_ids = [usable[i] for i in train_idx]
            val_ids = [usable[i] for i in val_idx]
            train_per_view, _ = build_aligned(structs, train_ids)
            val_per_view, _ = build_aligned(structs, val_ids)

            combo_dir = os.path.join(args.outdir, args.fusion, fold_name)
            print("\n" + "=" * 78)
            print(f"Fusion {args.fusion} | {fold_name} | train={len(train_ids)} val={len(val_ids)}")
            print("=" * 78)

            result = train_fusion_one_split(
                args, train_per_view, val_per_view, gats, metas,
                model_out_dir=os.path.join(combo_dir, "models"),
                roc_out_dir=os.path.join(combo_dir, "roc"),
                device=device)

            fold_metrics.append(result["metrics"])
            all_train_losses.append(result["train_loss_list"])
            all_val_losses.append(result["val_loss_list"])

            plot_loss_curve(result["train_loss_list"], result["val_loss_list"],
                            name=f"fusion_{args.fusion}_{fold_name}",
                            out_dir=os.path.join(combo_dir, "losses"))
            _plot_fusion_curves(combo_dir)

        combo_dir = os.path.join(args.outdir, args.fusion)
        summary = aggregate_cv_metrics(fold_metrics, os.path.join(combo_dir, "cv_metrics_summary.csv"))
        plot_cv_loss_curves(all_train_losses, all_val_losses,
                            os.path.join(combo_dir, "cv_loss_curves.png"))

        print("\n" + "=" * 60)
        print(f"Fusion CV summary ({args.fusion}) written to "
              f"{os.path.join(combo_dir, 'cv_metrics_summary.csv')}")
        print(summary.to_string(index=False))


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        prog="fusion_train.py",
        description="SpillGATE: freeze pre-trained per-view GAT encoders and train a fusion head.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-M", "--mode", required=True, choices=["tv", "cv"],
                        help="tv: fixed train/validation split; cv: stratified K-fold cross-validation")
    parser.add_argument("--fusion", required=True, choices=["concat", "gated"],
                        help="concat: static weighted concatenation (baseline); "
                             "gated: sample-wise gated attention")
    parser.add_argument("-l", "--labels_file", required=True,
                        help="Labels file: <id>\\t<label> per line, no header (labels 0..C-1)")
    parser.add_argument("-s", "--fasta_file", required=True,
                        help="FASTA file with one sequence per strain")
    parser.add_argument("--esm_dir", required=True,
                        help="Directory of per-strain ESM embeddings ({id}.pt or {id}.npy)")
    parser.add_argument("-c", "--connections_files", nargs="+", required=True,
                        help="Edge file per view, in the same order as --gat_ckpts")
    parser.add_argument("--gat_ckpts", nargs="+", required=True,
                        help="Trained GAT checkpoint per view (best_model.pth; "
                             "best_model.meta.pt must sit next to it)")
    parser.add_argument("--struct_names", nargs="+", default=None,
                        help="View names in checkpoint order, e.g. function local6 "
                             "(default: struct0, struct1, ...)")
    parser.add_argument("--common_dim", type=int, default=256,
                        help="[gated] projection dimension shared by all views")
    parser.add_argument("-b", "--batch_size", type=int, default=8)
    parser.add_argument("-e", "--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate of the fusion head")
    parser.add_argument("-p", "--dropout", type=float, default=0.0,
                        help="Dropout in the fusion head")
    parser.add_argument("-w", "--weight_decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=20,
                        help="Early-stopping patience in epochs (monitors validation macro-F1)")
    parser.add_argument("-t", "--train_ids", default=None,
                        help="[tv] File listing training IDs (one per line)")
    parser.add_argument("-v", "--val_ids", default=None,
                        help="[tv] File listing validation IDs (one per line)")
    parser.add_argument("-a", "--all_ids", default=None,
                        help="[cv] Optional file restricting cross-validation to a subset of IDs")
    parser.add_argument("-K", "--kfold", type=int, default=5,
                        help="[cv] Number of folds")
    parser.add_argument("-S", "--seed", type=int, default=66)
    parser.add_argument("-o", "--outdir", default="fusion_outputs")
    parser.add_argument("--cache_dir", default=None,
                        help="Directory for the parsed-graph cache; defaults to <outdir>/cache")
    parser.add_argument("--no_cache", action="store_true",
                        help="Disable reading/writing the parsed-graph cache")
    parser.add_argument("--device", default=None, help="cuda / cpu; auto-detected when omitted")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.connections_files) != len(args.gat_ckpts):
        parser.error("--connections_files and --gat_ckpts must have the same number of entries "
                     "(one edge file and one checkpoint per view)")
    if args.struct_names is None:
        args.struct_names = [f"struct{i}" for i in range(len(args.gat_ckpts))]
    elif len(args.struct_names) != len(args.gat_ckpts):
        parser.error("--struct_names must match the number of views")
    if args.mode == "tv" and (not args.train_ids or not args.val_ids):
        parser.error("--mode tv requires -t/--train_ids and -v/--val_ids")
    if args.kfold < 2:
        parser.error("--kfold must be >= 2")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("--epochs, --batch_size and --patience must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    run_fusion(args)


if __name__ == "__main__":
    main()