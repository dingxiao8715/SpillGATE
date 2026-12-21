#!/usr/bin/env python3
"""SpillGATE - single-view graph attention network (GAT) training.

This script trains the GAT encoder that scores every strain as one of the
host-transition proxy classes (Avian / A->H / A->S / A->H&S) from a single
residue graph.  Two kinds of residue graphs are supported through
``-c / --connections_file``:

* functional-domain edges (residues sharing a functional domain)
* local sequence-adjacency edges (residues close along the sequence)

Residue embeddings are produced beforehand with ``esm_preprocess.py`` (ESM-2)
or taken from a feature table (``-E aaindex`` / ``-E onehot``).  The fusion
stage over pre-trained view encoders is implemented in ``fusion_train.py``.

Inputs
------
labels_file       ID <TAB> label per line, no header (labels 0..C-1)
fasta_file        one protein sequence per strain (multi-protein concat.)
connections_file  ID <TAB> i-j <TAB> i-j ... (0-based residue indices)
features_file     residue feature table used by ``-E aaindex`` (optional)
esm_dir           per-strain embeddings ``{id}.pt`` or ``{id}.npy`` (``-E esm``)

Modes
-----
tv  fixed train/validation split given by ``-t`` / ``-v`` (ID lists); early
    stopping follows the training loss, the validation split is held out
cv  stratified K-fold cross-validation (optionally restricted to ``-a`` IDs);
    early stopping follows the validation macro-F1

Example
-------
python spillgate.py train -M cv \
    -l example_data/labels.tsv -s example_data/sequences.fasta \
    -c example_data/connections_local.tsv -E esm --esm_dir example_data/esm_pca20 \
    -d 64,128 -n 4,8 -L 1 -b 16 -e 100 -o outputs_local
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import os

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from Bio import SeqIO
from filelock import FileLock
from sklearn.metrics import (
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(STANDARD_AAS)}
SUPPORTED_ENCODINGS = ("aaindex", "onehot", "esm")
DEFAULT_CLASS_NAMES = ("Avian", "A→H", "A→S", "A→H&S")

# Learning rate used for each (num_layers, hidden_dim, heads) configuration.
LR_TABLE = {
    (1, 16, 2): 0.0005,
    (1, 64, 4): 0.0005,
    (1, 64, 8): 0.0005,
    (1, 128, 4): 0.0005,
    (1, 128, 8): 0.0005,
    (2, 64, 4): 0.0005,
    (2, 64, 8): 0.0003,
    (2, 128, 4): 0.0003,
    (2, 128, 8): 0.0001,
    (3, 64, 4): 0.0005,
    (3, 64, 8): 0.0001,
    (3, 128, 4): 0.0001,
    (3, 128, 8): 0.0001,
}

# Early-stopping patience (epochs without improvement) per network depth.
PATIENCE_BY_DEPTH = {1: 8, 2: 16, 3: 20}

MIN_DELTA = 1e-4

# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def _encode_onehot(sequence):
    """One-hot encode a sequence; non-standard residues become all-zero rows."""
    features = np.zeros((len(sequence), len(STANDARD_AAS)), dtype=np.float32)
    for i, aa in enumerate(sequence):
        if aa in AA_TO_INDEX:
            features[i, AA_TO_INDEX[aa]] = 1.0
    return features


def _encode_aaindex(sequence, features_dict):
    """Map residues to AAindex-derived feature vectors; unknown ones become zeros."""
    dim = len(next(iter(features_dict.values())))
    features = np.zeros((len(sequence), dim), dtype=np.float32)
    n_unknown = 0
    for i, aa in enumerate(sequence):
        vec = features_dict.get(aa)
        if vec is None:
            n_unknown += 1
        else:
            features[i] = vec
    return features, n_unknown


def _load_esm_embedding(esm_dir, sequence_id, expected_len=None, verbose=True):
    """Load a pre-extracted per-residue ESM embedding with shape (seq_len, dim).

    Supports .pt tensors saved directly (as written by the embedding extraction
    step), ESM ``extract.py`` dictionaries (``{"representations": {layer: t}}``)
    and .npy arrays.
    """
    pt_path = os.path.join(esm_dir, f"{sequence_id}.pt")
    npy_path = os.path.join(esm_dir, f"{sequence_id}.npy")

    if os.path.exists(pt_path):
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "representations" in raw:
            last_layer = max(raw["representations"].keys())
            emb = raw["representations"][last_layer]
            # Drop the BOS/EOS tokens added by the ESM tokenizer.
            emb = emb[1:-1, :] if emb.dim() == 2 else emb[0, 1:-1, :]
        elif isinstance(raw, torch.Tensor):
            emb = raw
        elif isinstance(raw, np.ndarray):
            emb = torch.from_numpy(raw)
        else:
            raise ValueError(
                f"Unsupported embedding format in {pt_path}: {type(raw).__name__}")
    elif os.path.exists(npy_path):
        emb = torch.from_numpy(np.load(npy_path))
    else:
        raise FileNotFoundError(
            f"ESM embedding for '{sequence_id}' not found in {esm_dir} "
            f"(expected {sequence_id}.pt or {sequence_id}.npy). "
            f"Run the embedding extraction step first.")

    if not isinstance(emb, torch.Tensor):
        emb = torch.as_tensor(emb)
    if emb.dim() != 2:
        raise ValueError(
            f"ESM embedding for '{sequence_id}' has shape {tuple(emb.shape)}; "
            f"expected 2D (seq_len, dim).")
    if expected_len is not None and emb.shape[0] != expected_len and verbose:
        print(f"  Warning: ESM embedding length ({emb.shape[0]}) != sequence "
              f"length ({expected_len}) for '{sequence_id}'.")
    return emb.float().numpy()


def load_dataset(features_file, labels_file, fasta_file, connections_file,
                 encoding="aaindex", esm_dir=None, cache_path=None, verbose=True):
    """Load one graph view as ``(graphs, input_dim, labels_dict)``.

    Each strain becomes a ``torch_geometric.data.Data`` object whose nodes are
    residues (one feature vector per residue) and whose edges are the residue
    pairs listed for that strain in ``connections_file``.  Out-of-range residue
    indices are dropped with a warning.
    """
    # ---- Cached parse ----
    if cache_path is not None:
        with FileLock(cache_path + ".lock"):
            if os.path.exists(cache_path):
                if verbose:
                    print(f"[cache] loading parsed graphs from {cache_path}")
                return torch.load(cache_path, weights_only=False)

    encoding = encoding.lower()
    if encoding not in SUPPORTED_ENCODINGS:
        raise ValueError(
            f"Unknown encoding '{encoding}'; expected one of {SUPPORTED_ENCODINGS}.")
    if encoding == "aaindex" and not features_file:
        raise ValueError("features_file (-f) is required for 'aaindex' encoding.")
    if encoding == "esm" and not esm_dir:
        raise ValueError("esm_dir is required for 'esm' encoding.")

    # ---- Residue feature table (aaindex only) ----
    features_dict = None
    if encoding == "aaindex":
        features_df = pd.read_csv(features_file, sep="\t")
        features_dict = {
            row.iloc[0]: row.iloc[1:].to_numpy(dtype=np.float32)
            for _, row in features_df.iterrows()
        }
        input_dim = features_df.shape[1] - 1
    elif encoding == "onehot":
        input_dim = len(STANDARD_AAS)
    else:
        input_dim = None  # auto-detected from the first embedding

    if verbose:
        if encoding == "aaindex":
            print(f"  encoding=aaindex  features_file={features_file}  input_dim={input_dim}")
        elif encoding == "onehot":
            print(f"  encoding=onehot  input_dim={input_dim}")
        else:
            print(f"  encoding=esm  esm_dir={esm_dir}")

    # ---- Labels ----
    labels_df = pd.read_csv(labels_file, sep="\t", header=None)
    if labels_df.shape[1] < 2:
        raise ValueError(
            f"{labels_file} must contain two tab-separated columns: <id>\\t<label>.")
    labels_dict = dict(zip(labels_df.iloc[:, 0].astype(str),
                           labels_df.iloc[:, 1].astype(int)))

    # ---- Sequences ----
    sequences_dict = {record.id: str(record.seq)
                      for record in SeqIO.parse(fasta_file, "fasta")}

    # ---- Edges ----
    connections_dict = {}
    with open(connections_file) as fh:
        for line_no, line in enumerate(fh, 1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            sample_id = parts[0].strip()
            edges = []
            for token in parts[1:]:
                token = token.strip()
                if not token:
                    continue
                try:
                    src, dst = (int(x) for x in token.split("-"))
                    edges.append((src, dst))
                except ValueError:
                    if verbose:
                        print(f"  Warning: malformed edge '{token}' for "
                              f"{sample_id} (line {line_no}) skipped")
            connections_dict[sample_id] = edges

    # ---- ID consistency ----
    label_ids, seq_ids, conn_ids = set(labels_dict), set(sequences_dict), set(connections_dict)
    missing_in_fasta = sorted(label_ids - seq_ids)
    missing_in_conn = sorted(label_ids - conn_ids)
    if missing_in_fasta or missing_in_conn:
        raise ValueError(
            f"IDs in {labels_file} missing from other inputs: "
            f"FASTA={len(missing_in_fasta)} (e.g. {missing_in_fasta[:3]}), "
            f"connections={len(missing_in_conn)} (e.g. {missing_in_conn[:3]})")
    extra_in_fasta = sorted(seq_ids - label_ids)
    extra_in_conn = sorted(conn_ids - label_ids)
    if extra_in_fasta or extra_in_conn:
        raise ValueError(
            f"IDs not present in {labels_file}: "
            f"FASTA={len(extra_in_fasta)} (e.g. {extra_in_fasta[:3]}), "
            f"connections={len(extra_in_conn)} (e.g. {extra_in_conn[:3]})")

    # ---- Build one graph per strain ----
    graphs = []
    total_filtered = 0
    for sequence_id in labels_df.iloc[:, 0].astype(str):
        sequence = sequences_dict[sequence_id]

        # Node features
        if encoding == "aaindex":
            node_features, n_unknown = _encode_aaindex(sequence, features_dict)
            if n_unknown and verbose:
                print(f"  Warning: {n_unknown} residue(s) without AAindex "
                      f"features in {sequence_id} encoded as zeros")
        elif encoding == "onehot":
            node_features = _encode_onehot(sequence)
        else:
            node_features = _load_esm_embedding(
                esm_dir, sequence_id, expected_len=len(sequence), verbose=verbose)
            if input_dim is None:
                input_dim = int(node_features.shape[1])
                if verbose:
                    print(f"  ESM embedding dim: {input_dim}")

        # Edges: keep only pairs whose endpoints exist in the sequence
        num_nodes = len(node_features)
        raw_edges = connections_dict[sequence_id]
        valid_edges = [(u, v) for u, v in raw_edges
                       if 0 <= u < num_nodes and 0 <= v < num_nodes]
        invalid_count = len(raw_edges) - len(valid_edges)
        if invalid_count:
            total_filtered += invalid_count
            if verbose:
                print(f"  Warning: {sequence_id}: dropped {invalid_count} edge(s) "
                      f"outside node range 0..{num_nodes - 1}")

        if valid_edges:
            edge_index = torch.tensor(valid_edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        graphs.append(Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=edge_index,
            y=torch.tensor(int(labels_dict[sequence_id]), dtype=torch.long),
            sample_names=sequence_id,
            num_edges=len(valid_edges),
        ))

    if total_filtered and verbose:
        print(f"[edges] filtered {total_filtered} invalid edge(s) in total")

    if cache_path is not None:
        with FileLock(cache_path + ".lock"):
            torch.save((graphs, input_dim, labels_dict), cache_path)

    return graphs, input_dim, labels_dict


def _file_signature(path):
    st = os.stat(path)
    return f"{os.path.abspath(path)}:{st.st_size}:{int(st.st_mtime)}"


def _esm_dir_signature(esm_dir):
    n_files, newest = 0, 0
    for entry in os.scandir(esm_dir):
        if entry.name.endswith((".pt", ".npy")):
            n_files += 1
            newest = max(newest, int(entry.stat().st_mtime))
    return f"{os.path.abspath(esm_dir)}:{n_files}:{newest}"


def build_cache_path(cache_dir, encoding, features_file=None, labels_file=None,
                     fasta_file=None, connections_file=None, esm_dir=None):
    """Cache file name keyed on the identity of all inputs.

    Switching dataset, edge file or embedding directory therefore never
    silently reuses a stale cache.
    """
    parts = [
        encoding.lower(),
        _file_signature(labels_file),
        _file_signature(fasta_file),
        _file_signature(connections_file),
    ]
    if features_file:
        parts.append(_file_signature(features_file))
    if esm_dir:
        parts.append(_esm_dir_signature(esm_dir))
    digest = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]
    return os.path.join(cache_dir, f"graphs_{encoding.lower()}_{digest}.pt")


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class GAT(nn.Module):
    """Residue-level graph attention network with global mean pooling.

    Layers 1 and 2 concatenate ``heads`` attention heads.  In the 3-layer
    variant the last layer keeps a single head and averages it into a
    ``hidden_dim``-wide channel.  Node states are pooled per graph and mapped
    to class logits by a linear layer.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, heads, num_layers=3, dropout=0.2):
        super().__init__()
        if num_layers not in (1, 2, 3):
            raise ValueError(f"num_layers must be 1, 2 or 3, got {num_layers}")
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)

        in_dim = input_dim
        for i in range(1, num_layers + 1):
            collapse = (num_layers == 3 and i == 3)
            layer_heads = 1 if collapse else heads
            self.add_module(
                f"gat{i}",
                GATConv(in_dim, hidden_dim, heads=layer_heads, concat=not collapse,
                        dropout=dropout),
            )
            in_dim = hidden_dim if collapse else hidden_dim * heads

        self.fc = nn.Linear(in_dim, output_dim)

    def encode(self, x, edge_index, batch, return_attention=False):
        """Return graph embeddings, optionally with per-layer attention weights."""
        attention = {}
        for i in range(1, self.num_layers + 1):
            layer = getattr(self, f"gat{i}")
            if return_attention:
                x, attn = layer(x, edge_index, return_attention_weights=True)
                attention[f"layer{i}"] = attn
            else:
                x = layer(x, edge_index)
            x = torch.relu(x)
            x = self.dropout(x)
        emb = global_mean_pool(x, batch)
        return (emb, attention) if return_attention else emb

    def forward(self, data, return_attention=False):
        if return_attention:
            emb, attention = self.encode(data.x, data.edge_index, data.batch,
                                         return_attention=True)
            return self.fc(emb), attention
        emb = self.encode(data.x, data.edge_index, data.batch)
        return self.fc(emb), None


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def compute_metrics(labels, preds):
    """Macro-averaged classification metrics over the classes present in ``labels``."""
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    present = sorted(set(labels.tolist()))
    recalls = recall_score(labels, preds, average=None, labels=present, zero_division=0)
    return {
        "acc": float(np.mean(preds == labels)),
        "precision": float(precision_score(labels, preds, average="macro",
                                           labels=present, zero_division=0)),
        "recall": float(recall_score(labels, preds, average="macro",
                                     labels=present, zero_division=0)),
        "f1": float(f1_score(labels, preds, average="macro",
                             labels=present, zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(labels, preds)),
        "gmean": float(np.prod(recalls) ** (1.0 / len(recalls))) if recalls.size else 0.0,
    }


def save_roc_tsv(true_labels, pred_probs, out_file):
    """Write per-strain class probabilities: ``sample_id<TAB>true_label<TAB>p0,p1,...``."""
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    with open(out_file, "w") as f:
        f.write("sample_id\ttrue_label\tprobs\n")
        for i, (label, row) in enumerate(zip(true_labels, pred_probs)):
            probs_str = ",".join(f"{float(p):.6f}" for p in row)
            f.write(f"{i}\t{int(label)}\t{probs_str}\n")
    return out_file


def load_roc_tsv(roc_file):
    """Read a file written by :func:`save_roc_tsv` back into (labels, probs)."""
    df = pd.read_csv(roc_file, sep="\t")
    labels = df["true_label"].to_numpy(dtype=int)
    probs = np.array([list(map(float, p.split(","))) for p in df["probs"]])
    return labels, probs


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def _resolve_class_names(num_classes, class_names=None):
    names = list(class_names) if class_names is not None else list(DEFAULT_CLASS_NAMES)
    if len(names) < num_classes:
        names += [f"Class {i}" for i in range(len(names), num_classes)]
    return names[:num_classes]


def plot_loss_curve(train_losses, val_losses, name, out_dir):
    """Save train/validation loss curves for one run."""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(train_losses, label="train")
    ax.plot(val_losses, label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(name)
    ax.legend()
    path = os.path.join(out_dir, f"{name}.jpg")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_curves(true_labels, pred_probs, out_path, curve="roc", class_names=None):
    """Plot one-vs-rest ROC (AUC) or precision-recall (AP) curves.

    Classes absent from ``true_labels`` are skipped; probabilities are indexed
    by the true class label so gaps in the label set are handled correctly.
    """
    true_labels = np.asarray(true_labels)
    pred_probs = np.asarray(pred_probs)
    if curve not in ("roc", "pr"):
        raise ValueError(f"Unknown curve type '{curve}'; use 'roc' or 'pr'.")

    names = _resolve_class_names(pred_probs.shape[1], class_names)
    classes = sorted(set(true_labels.tolist()))
    y_bin = label_binarize(true_labels, classes=classes)
    if len(classes) == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Set1(np.linspace(0, 0.8, len(classes)))
    scores = []

    for i, cls in enumerate(classes):
        if curve == "roc":
            x_vals, y_vals, _ = roc_curve(y_bin[:, i], pred_probs[:, cls])
            score = auc(x_vals, y_vals)
            curve_label = f"{names[cls]} (AUC={score:.3f})"
        else:
            y_vals, x_vals, _ = precision_recall_curve(y_bin[:, i], pred_probs[:, cls])
            score = average_precision_score(y_bin[:, i], pred_probs[:, cls])
            curve_label = f"{names[cls]} (AP={score:.3f})"
        scores.append(score)
        ax.plot(x_vals, y_vals, color=colors[i], lw=2, label=curve_label)

    macro_score = float(np.mean(scores))
    if curve == "roc":
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(f"ROC Curves (Macro AUC={macro_score:.3f})", fontsize=14)
        ax.legend(loc="lower right", fontsize=10)
    else:
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title(f"Precision-Recall Curves (Macro AP={macro_score:.3f})", fontsize=14)
        ax.legend(loc="best", fontsize=10)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_confusion_matrix(conf, out_path, class_names=None, title="Confusion Matrix"):
    """Save a confusion matrix as an annotated heatmap."""
    names = _resolve_class_names(conf.shape[0], class_names)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(conf, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xticks(range(conf.shape[0]))
    ax.set_yticks(range(conf.shape[0]))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=11)
    ax.set_yticklabels(names, fontsize=11)

    thresh = conf.max() / 2.0 if conf.size else 0.0
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            value = conf[i, j]
            text = str(int(value)) if float(value) == int(value) else f"{value:.1f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=12,
                    color="white" if value > thresh else "black")

    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, max_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits, _ = model(batch)
        loss = criterion(logits, batch.y)
        loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


@torch.no_grad()
def predict(model, loader, criterion, device):
    """Return ``(labels, probabilities, mean_loss)`` over ``loader``."""
    model.eval()
    probs_list, labels_list = [], []
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        logits, _ = model(batch)
        total_loss += criterion(logits, batch.y).item()
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels_list.append(batch.y.cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    return labels, probs, total_loss / max(1, len(loader))


def run_train_val(train_graphs, val_graphs, input_dim, num_classes,
                  num_layers, hidden_dim, heads, batch_size, epochs, lr,
                  dropout, weight_decay, max_grad_norm, model_out_dir, roc_out_dir,
                  device, verbose=True, mode="cv", num_workers=0):
    """Train one GAT on one split and evaluate the best checkpoint.

    Saves ``best_model.pth`` / ``best_model.meta.pt`` (used downstream to rebuild
    the encoder) and ``val_roc_raw.tsv`` (per-strain class probabilities).
    """
    os.makedirs(model_out_dir, exist_ok=True)
    os.makedirs(roc_out_dir, exist_ok=True)

    patience = PATIENCE_BY_DEPTH[num_layers]

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

    model = GAT(input_dim, hidden_dim, num_classes, heads,
                num_layers=num_layers, dropout=dropout).to(device)

    # Inverse-frequency class weights (missing classes get weight 0).
    train_labels = np.array([int(g.y) for g in train_graphs])
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    weights = 1.0 / (counts + 1e-8)
    weights = weights / weights.sum() * num_classes
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # tv: the validation split is held out for the final evaluation, so model
    #     selection follows the training loss.
    # cv: model selection follows the validation macro-F1.
    best_metric = float("inf") if mode == "tv" else -1.0
    best_epoch = -1
    best_model_path = os.path.join(model_out_dir, "best_model.pth")
    no_improve = 0

    train_loss_list, val_loss_list = [], []
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                     device, max_grad_norm)
        val_labels, val_probs, val_loss = predict(model, val_loader, criterion, device)
        val_f1 = compute_metrics(val_labels, val_probs.argmax(axis=1))["f1"]

        train_loss_list.append(train_loss)
        val_loss_list.append(val_loss)

        if verbose:
            print(f"Epoch {epoch + 1:03d} | TrainLoss={train_loss:.4f} "
                  f"ValLoss={val_loss:.4f} ValF1={val_f1:.4f}")

        if mode == "tv":
            improved = train_loss < best_metric - MIN_DELTA
        else:
            improved = val_f1 > best_metric + MIN_DELTA

        if improved:
            best_metric = train_loss if mode == "tv" else val_f1
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1} ({mode.upper()} mode)")
                break

        scheduler.step()

    meta = {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "num_classes": num_classes,
        "num_layers": num_layers,
        "heads": heads,
        "dropout": dropout,
        "best_epoch": best_epoch,
        f"best_{'train_loss' if mode == 'tv' else 'val_f1'}": best_metric,
    }
    torch.save(meta, os.path.join(model_out_dir, "best_model.meta.pt"))

    # ---- Evaluate the best checkpoint ----
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    val_labels, val_probs, _ = predict(model, val_loader, criterion, device)
    save_roc_tsv(val_labels, val_probs, os.path.join(roc_out_dir, "val_roc_raw.tsv"))

    val_metrics = compute_metrics(val_labels, val_probs.argmax(axis=1))
    metrics = {
        "best_metric_value": best_metric,
        "best_epoch": best_epoch,
        "val_acc": val_metrics["acc"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],
        "val_bal_acc": val_metrics["bal_acc"],
        "val_gmean": val_metrics["gmean"],
    }

    if mode == "tv":
        tr_labels, tr_probs, _ = predict(model, train_loader, criterion, device)
        tr_metrics = compute_metrics(tr_labels, tr_probs.argmax(axis=1))
        metrics.update({
            "train_acc": tr_metrics["acc"],
            "train_precision": tr_metrics["precision"],
            "train_recall": tr_metrics["recall"],
            "train_f1": tr_metrics["f1"],
            "train_bal_acc": tr_metrics["bal_acc"],
            "train_gmean": tr_metrics["gmean"],
        })

    return {
        "metrics": metrics,
        "train_loss_list": train_loss_list,
        "val_loss_list": val_loss_list,
    }


# ----------------------------------------------------------------------------
# Experiment driver
# ----------------------------------------------------------------------------
def parse_int_list(text):
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def combo_name(num_layers, hidden_dim, head_num):
    return f"L{num_layers}-{hidden_dim}-{head_num}"


def read_id_list(filepath):
    with open(filepath) as fh:
        return [line.strip() for line in fh if line.strip()]


def prepare_tv_splits(args, name_to_graph):
    train_ids = read_id_list(args.train_ids)
    val_ids = read_id_list(args.val_ids)
    unknown = [sid for sid in train_ids + val_ids if sid not in name_to_graph]
    if unknown:
        print(f"WARNING: {len(unknown)} ID(s) from -t/-v not found in the dataset "
              f"and skipped (e.g. {unknown[:5]})")
    train_graphs = [name_to_graph[sid] for sid in train_ids if sid in name_to_graph]
    val_graphs = [name_to_graph[sid] for sid in val_ids if sid in name_to_graph]
    if not train_graphs or not val_graphs:
        raise SystemExit("Empty train or validation split: check -t/--train_ids and -v/--val_ids.")
    return [{"name": "", "train": train_graphs, "val": val_graphs}]


def prepare_cv_splits(args, name_to_graph):
    if args.all_ids:
        ids = [sid for sid in read_id_list(args.all_ids) if sid in name_to_graph]
        cv_graphs = [name_to_graph[sid] for sid in ids]
    else:
        cv_graphs = list(name_to_graph.values())
    cv_labels = np.array([int(g.y) for g in cv_graphs])
    skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
    splits = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(cv_graphs, cv_labels), start=1):
        splits.append({
            "name": f"fold{fold_idx}",
            "train": [cv_graphs[i] for i in train_idx],
            "val": [cv_graphs[i] for i in val_idx],
        })
    return splits


def _print_leaderboard(summary_df, mode):
    """Print the hyper-parameter ranking sorted by validation macro-F1."""
    if mode == "tv":
        print(f"  {'Rank':<5}{'Combo':<14}{'LR':>10}{'WeightDecay':>13}{'MaxGradNorm':>13}"
              f"{'Val F1':>10}{'Val Acc':>10}")
        for rank, (_, row) in enumerate(summary_df.iterrows(), 1):
            mark = "  <- best" if rank == 1 else ""
            print(f"  {rank:<5}{row['combo']:<14}{row['lr']:>10}{row['weight_decay']:>13}"
                  f"{row['max_grad_norm']:>13}{row['val_f1']:>10.4f}{row['val_acc']:>10.4f}{mark}")
    else:
        print(f"  {'Rank':<5}{'Combo':<14}{'LR':>10}{'WeightDecay':>13}{'MaxGradNorm':>13}"
              f"{'Val F1 (mean±std)':>22}")
        for rank, (_, row) in enumerate(summary_df.iterrows(), 1):
            mark = "  <- best" if rank == 1 else ""
            f1_str = f"{row['val_f1_mean']:.4f}±{row['val_f1_std']:.4f}"
            print(f"  {rank:<5}{row['combo']:<14}{row['lr']:>10}{row['weight_decay']:>13}"
                  f"{row['max_grad_norm']:>13}{f1_str:>22}{mark}")


def run_train(args):
    device = (torch.device(args.device) if args.device
              else torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- Reproducibility ----
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- Resolve the hyper-parameter grid ----
    hidden_dims = parse_int_list(args.hidden_dim)
    head_nums = parse_int_list(args.head_num)
    layer_nums = parse_int_list(args.num_layers)
    for nl in layer_nums:
        if nl not in PATIENCE_BY_DEPTH:
            raise SystemExit(f"Unsupported layer count: {nl} (expected 1, 2 or 3).")
    combos = list(itertools.product(hidden_dims, head_nums, layer_nums))

    lr_by_combo = {}
    for hd, hn, nl in combos:
        key = (nl, hd, hn)
        if args.lr is not None:
            lr_by_combo[key] = args.lr
        elif key in LR_TABLE:
            lr_by_combo[key] = LR_TABLE[key]
        else:
            valid = ", ".join(f"L{nl}-{hd}-{hn}" for nl, hd, hn in sorted(LR_TABLE))
            raise SystemExit(
                f"No default learning rate for layers={nl}, hidden_dim={hd}, heads={hn}. "
                f"Default entries: {valid}. Pass --lr to specify one explicitly.")

    class_names = ([name.strip() for name in args.class_names.split(",")]
                   if args.class_names else list(DEFAULT_CLASS_NAMES))

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    # ---- Load the graph view (cached per input fingerprint) ----
    cache_path = None
    if not args.no_cache:
        cache_dir = args.cache_dir or os.path.join(outdir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = build_cache_path(
            cache_dir, args.encoding,
            features_file=args.features_file, labels_file=args.labels_file,
            fasta_file=args.fasta_file, connections_file=args.connections_file,
            esm_dir=args.esm_dir)

    print(f"Loading dataset ({args.encoding}) on {device} ...")
    graphs, input_dim, labels_dict = load_dataset(
        features_file=args.features_file, labels_file=args.labels_file,
        fasta_file=args.fasta_file, connections_file=args.connections_file,
        encoding=args.encoding, esm_dir=args.esm_dir,
        cache_path=cache_path, verbose=True)

    label_values = sorted({int(v) for v in labels_dict.values()})
    if label_values != list(range(len(label_values))):
        raise ValueError(f"Labels must be consecutive integers starting at 0; found {label_values}.")
    num_classes = len(label_values)
    if len(class_names) < num_classes:
        class_names += [f"Class {i}" for i in range(len(class_names), num_classes)]
    print(f"Loaded {len(graphs)} graphs | input_dim={input_dim} | classes={num_classes}")

    name_to_graph = {g.sample_names: g for g in graphs}
    if args.mode == "tv":
        splits = prepare_tv_splits(args, name_to_graph)
    else:
        splits = prepare_cv_splits(args, name_to_graph)

    # ---- Grid search ----
    grid_summary = []
    for hd, hn, nl in combos:
        lr_value = lr_by_combo[(nl, hd, hn)]
        cname = combo_name(nl, hd, hn)
        fold_metrics_list = []

        for split_info in splits:
            split_name = split_info["name"]
            combo_outdir = (os.path.join(outdir, cname, split_name) if split_name
                            else os.path.join(outdir, cname))
            os.makedirs(combo_outdir, exist_ok=True)

            print("\n" + "=" * 78)
            print(f"Configuration {cname}" + (f" ({split_name})" if split_name else ""))
            print(f"  mode={args.mode}  layers={nl}  hidden_dim={hd}  heads={hn}  lr={lr_value}")
            print(f"  dropout={args.dropout}  batch_size={args.batch_size}  "
                  f"weight_decay={args.weight_decay}  max_grad_norm={args.max_grad_norm}")
            print("=" * 78)

            result = run_train_val(
                train_graphs=split_info["train"], val_graphs=split_info["val"],
                input_dim=input_dim, num_classes=num_classes,
                num_layers=nl, hidden_dim=hd, heads=hn,
                batch_size=args.batch_size, epochs=args.epochs, lr=lr_value,
                dropout=args.dropout, weight_decay=args.weight_decay,
                max_grad_norm=args.max_grad_norm,
                model_out_dir=os.path.join(combo_outdir, "models"),
                roc_out_dir=os.path.join(combo_outdir, "roc"),
                device=device, verbose=True, mode=args.mode,
                num_workers=args.num_workers,
            )

            plot_loss_curve(
                result["train_loss_list"], result["val_loss_list"],
                name=(f"{cname}_{split_name}" if split_name else cname),
                out_dir=os.path.join(combo_outdir, "losses"))

            roc_file = os.path.join(combo_outdir, "roc", "val_roc_raw.tsv")
            if os.path.exists(roc_file):
                labels_arr, probs = load_roc_tsv(roc_file)
                plot_curves(labels_arr, probs, os.path.join(combo_outdir, "roc_curves.png"),
                            curve="roc", class_names=class_names)
                plot_curves(labels_arr, probs, os.path.join(combo_outdir, "pr_curves.png"),
                            curve="pr", class_names=class_names)
                preds = probs.argmax(axis=1)
                conf = confusion_matrix(labels_arr, preds, labels=list(range(probs.shape[1])))
                save_confusion_matrix(conf, os.path.join(combo_outdir, "confusion_matrix.png"),
                                      class_names=class_names)

            fold_metrics_list.append(result["metrics"])

        # ---- One summary row per configuration ----
        base_row = {
            "combo": cname, "hidden_dim": hd, "heads": hn, "layers": nl,
            "lr": lr_value, "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
        }
        row = dict(base_row)
        if args.mode == "tv":
            for key, val in fold_metrics_list[0].items():
                row[key] = round(val, 4) if isinstance(val, float) else val
        else:
            for key, val in fold_metrics_list[0].items():
                if not isinstance(val, (int, float)):
                    continue
                vals = [fm[key] for fm in fold_metrics_list]
                row[f"{key}_mean"] = round(float(np.mean(vals)), 4)
                row[f"{key}_std"] = round(float(np.std(vals)), 4)
        grid_summary.append(row)

    # ---- Save and display the summary ----
    summary_df = pd.DataFrame(grid_summary)
    sort_col = "val_f1_mean" if args.mode == "cv" else "val_f1"
    if sort_col in summary_df.columns:
        summary_df = summary_df.sort_values(sort_col, ascending=False)

    summary_path = os.path.join(outdir, "grid_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nGrid search complete. Summary written to {summary_path}\n")
    print("Validation macro-F1 ranking")
    _print_leaderboard(summary_df, args.mode)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        prog="spillgate.py",
        description="SpillGATE: single-view GAT training for influenza A host-transition proxy labels.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    p = subparsers.add_parser(
        "train",
        help="Train GAT encoder(s) with a fixed split (tv) or K-fold cross-validation (cv).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-M", "--mode", required=True, choices=["tv", "cv"],
                   help="tv: fixed train/validation split; cv: stratified K-fold cross-validation")
    p.add_argument("-f", "--features_file", default=None,
                   help="Residue feature table (TSV); required for -E aaindex")
    p.add_argument("-l", "--labels_file", required=True,
                   help="Labels file: <id>\\t<label> per line, no header (labels 0..C-1)")
    p.add_argument("-s", "--fasta_file", required=True,
                   help="FASTA file with one sequence per strain")
    p.add_argument("-c", "--connections_file", required=True,
                   help="Edge file: <id>\\t<i-j>\\t<i-j>... (0-based residue indices)")
    p.add_argument("-d", "--hidden_dim", required=True,
                   help="Comma-separated hidden sizes to search, e.g. 64,128")
    p.add_argument("-n", "--head_num", required=True,
                   help="Comma-separated attention head counts to search, e.g. 4,8")
    p.add_argument("-L", "--num_layers", required=True,
                   help="Comma-separated layer counts to search (1, 2 or 3), e.g. 1,2,3")
    p.add_argument("-b", "--batch_size", type=int, required=True)
    p.add_argument("-e", "--epochs", type=int, required=True)
    p.add_argument("-t", "--train_ids", default=None,
                   help="[tv] File listing training IDs (one per line)")
    p.add_argument("-v", "--val_ids", default=None,
                   help="[tv] File listing validation IDs (one per line)")
    p.add_argument("-a", "--all_ids", default=None,
                   help="[cv] Optional file restricting cross-validation to a subset of IDs")
    p.add_argument("-K", "--kfold", type=int, default=5,
                   help="[cv] Number of folds")
    p.add_argument("-E", "--encoding", default="aaindex", choices=list(SUPPORTED_ENCODINGS),
                   help="Residue encoding")
    p.add_argument("--esm_dir", default=None,
                   help="Directory of per-strain ESM embeddings ({id}.pt or {id}.npy); required for -E esm")
    p.add_argument("-S", "--seed", type=int, default=66)
    p.add_argument("-o", "--outdir", default="outputs")
    p.add_argument("-p", "--dropout", type=float, default=0.2)
    p.add_argument("-w", "--weight_decay", type=float, default=1e-5)
    p.add_argument("-g", "--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=None,
                   help="Learning rate override; by default each configuration uses its tuned value")
    p.add_argument("--num_workers", type=int, default=0,
                   help="DataLoader worker processes (0 = load in the main process)")
    p.add_argument("--cache_dir", default=None,
                   help="Directory for the parsed-graph cache; defaults to <outdir>/cache")
    p.add_argument("--no_cache", action="store_true",
                   help="Disable reading/writing the parsed-graph cache")
    p.add_argument("--class_names", default=None,
                   help="Comma-separated class names in label order "
                        "(default: %s)" % ",".join(DEFAULT_CLASS_NAMES))
    p.add_argument("--device", default=None, help="cuda / cpu; auto-detected when omitted")

    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        if args.mode == "tv" and (not args.train_ids or not args.val_ids):
            parser.error("--mode tv requires -t/--train_ids and -v/--val_ids")
        if args.encoding == "esm" and not args.esm_dir:
            parser.error("--encoding esm requires --esm_dir")
        if args.encoding == "aaindex" and not args.features_file:
            parser.error("--encoding aaindex requires -f/--features_file")
        if args.kfold < 2:
            parser.error("--kfold must be >= 2")
        if args.epochs < 1 or args.batch_size < 1:
            parser.error("--epochs and --batch_size must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "train":
        run_train(args)


if __name__ == "__main__":
    main()
