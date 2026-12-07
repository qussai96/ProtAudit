#!/usr/bin/env python3
"""Run ProtAudit binary scoring, conditional diagnostics, and error localization."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "models" / "manifest.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Score embeddings with a frozen ProtAudit MLP.")
    parser.add_argument("embeddings", type=Path, help="Directory created by embed.py")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output TSV")
    parser.add_argument("--plot", type=Path, help="Output plot (default: <output stem>_plot.png)")
    parser.add_argument("--model", help="Override model recorded in summary.json")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument(
        "--localization-output", type=Path,
        help="Localization-only TSV (default: <output stem>_localization.tsv)",
    )
    parser.add_argument("--localization-device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def sha256(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_ids(path, expected):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "row" not in reader.fieldnames:
            raise ValueError(f"Invalid ID table: {path}")
        id_column = "protein_id" if "protein_id" in reader.fieldnames else "canonical_id"
        ids = []
        for expected_row, row in enumerate(reader):
            if int(row["row"]) != expected_row:
                raise ValueError(f"Nonconsecutive row in {path}: expected {expected_row}")
            ids.append(row[id_column])
    if len(ids) != expected:
        raise ValueError(f"ID/embedding count mismatch: {len(ids)} != {expected}")
    return ids


def read_sequences(path, expected_ids):
    from embed import read_fasta

    records = list(read_fasta(path))
    if [identifier for identifier, _ in records] != list(expected_ids):
        raise ValueError("Sequence identifiers do not match the embedding rows")
    return [sequence for _, sequence in records]


def mlp_class(torch, dimension):
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            widths = [dimension, dimension // 2, dimension // 4, dimension // 6]
            layers = []
            for incoming, outgoing in zip(widths[:-1], widths[1:]):
                layers.extend(
                    (torch.nn.Linear(incoming, outgoing), torch.nn.LayerNorm(outgoing), torch.nn.ReLU())
                )
            self.features = torch.nn.Sequential(*layers)
            self.classifier = torch.nn.Linear(widths[-1], 1)

        def forward(self, values):
            return self.classifier(self.features(values)).squeeze(1)

    return MLP


def diagnostic_mlp_class(torch, dimension, class_count):
    class DiagnosticMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            widths = [dimension, dimension // 2, dimension // 4, dimension // 6]
            layers = []
            for incoming, outgoing in zip(widths[:-1], widths[1:]):
                layers.extend(
                    (torch.nn.Linear(incoming, outgoing), torch.nn.LayerNorm(outgoing), torch.nn.ReLU())
                )
            self.features = torch.nn.Sequential(*layers)
            self.classifier = torch.nn.Linear(widths[-1], class_count)

        def forward(self, values):
            return self.classifier(self.features(values))

    return DiagnosticMLP


def validate_classifier_metadata(checkpoint, info, classes):
    """Accept frozen legacy/v2 metadata; strict state loading checks all shapes."""
    dimension = info["dimension"]
    if checkpoint.get("dimension") != dimension:
        raise ValueError("Frozen classifier dimension is incompatible")
    if "layers" in checkpoint and checkpoint["layers"] != 3:
        raise ValueError("Frozen classifier depth is incompatible")
    hidden = [dimension // 2, dimension // 4, dimension // 6]
    if "hidden" in checkpoint and list(checkpoint["hidden"]) != hidden:
        raise ValueError("Frozen classifier hidden widths are incompatible")
    if list(checkpoint.get("classes", classes)) != list(classes):
        raise ValueError("Frozen classifier class order is incompatible")
    outputs = 1 if classes == ["negative", "positive"] else len(classes)
    if "outputs" in checkpoint and checkpoint["outputs"] != outputs:
        raise ValueError("Frozen classifier output count is incompatible")
    if info.get("corpus_sha256") and checkpoint.get("corpus_sha256") != info["corpus_sha256"]:
        raise ValueError("Frozen classifier corpus identity is incompatible")


def make_plot(scores, threshold, diagnostic_calls, diagnostic_classes, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    positive = int((scores >= threshold).sum())
    binary_counts = np.array([positive, len(scores) - positive])
    binary_labels = ("Positive", "Negative")
    binary_colors = ("#72B6C9", "#C2A4C3")
    has_diagnostics = diagnostic_calls is not None
    rows = 3 if has_diagnostics else 2
    height_ratios = [1.0, 1.2, 3.7] if has_diagnostics else [1.0, 3.7]
    fig, axes = plt.subplots(rows, 1, figsize=(7.2, 9.0 if has_diagnostics else 7.0),
                             gridspec_kw={"height_ratios": height_ratios})
    axes = np.atleast_1d(axes)

    def stacked_bar(ax, counts, labels, colors, title):
        total = counts.sum()
        left = 0.0
        for count, label, color in zip(counts, labels, colors):
            fraction = count / total if total else 0
            ax.barh(0, fraction, left=left, height=0.62, color=color, edgecolor="none")
            if count:
                text = f"{count:,} ({fraction:.0%})"
                center = left + fraction / 2
                if fraction >= 0.12:
                    ax.text(center, 0, text, ha="center", va="center", fontsize=11,
                            fontweight="bold", color="white")
                else:
                    # A full count/percentage label cannot fit inside a narrow
                    # segment. Put it below the bar and point to the segment.
                    alignment = "right" if center > 0.88 else "left" if center < 0.12 else "center"
                    anchor = min(0.985, max(0.015, center))
                    ax.annotate(text, xy=(center, -0.31), xytext=(anchor, -0.64),
                                ha=alignment, va="top", fontsize=10, fontweight="bold",
                                color="#222222", clip_on=False,
                                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.8})
            left += fraction
        ax.set(xlim=(0, 1), ylim=(-0.82, 0.55))
        ax.axis("off")
        ax.set_title(title, fontsize=17, fontweight="bold", pad=42)
        handles = [Patch(facecolor=c, label=l) for c, l in zip(colors, labels)]
        ax.legend(handles=handles,
                  loc="upper center", bbox_to_anchor=(0.5, 1.48), ncol=min(3, len(labels)),
                  frameon=False, fontsize=11, handlelength=1.2, columnspacing=1.4)

    stacked_bar(axes[0], binary_counts, binary_labels, binary_colors,
                "Overall ProtAudit classification")
    if has_diagnostics:
        diagnostic_counts = np.array([(diagnostic_calls == name).sum() for name in diagnostic_classes])
        label_map = {
            "chimeric": "chimeric fusion",
            "splice_artifact": "splice artifact",
            "terminal_abnormal": "terminal abnormal",
            "cryptic_orf": "Spurious ORFs",
            "spurious_orfs": "Spurious ORFs",
        }
        labels = tuple(label_map[name] for name in diagnostic_classes)
        colors = ("#4C78A8", "#D95862", "#F2AE3D", "#78A66A")
        stacked_bar(axes[1], diagnostic_counts, labels, colors,
                    "Composition of the negative group")

    histogram_axis = axes[-1]
    # Keep a fixed score resolution across runs. Choosing the number of bins
    # from the sample count makes tiny inputs misleading: with two proteins,
    # two adjacent half-axis bins can look like one solid rectangle.
    histogram_axis.hist(scores, bins=np.linspace(0, 1, 51),
                        color="#5B84AD", edgecolor="white", linewidth=0.6)
    histogram_axis.axvline(threshold, color="#F23845", linestyle="--", linewidth=1.8,
                           label=f"Frozen threshold = {threshold:.3f}")
    median = float(np.median(scores))
    histogram_axis.axvline(median, color="#111111", linestyle=":", linewidth=1.8,
                           label=f"Median = {median:.3f}")
    histogram_axis.set(xlim=(0, 1.03), xlabel="ProtAudit protein-likeness score",
                       ylabel="Number of proteins")
    histogram_axis.set_title("Distribution of ProtAudit protein-likeness scores",
                             fontsize=17, fontweight="bold", pad=20)
    histogram_axis.spines[["top", "right"]].set_visible(False)
    from matplotlib.ticker import MaxNLocator
    histogram_axis.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=2))
    histogram_axis.legend(frameon=False, fontsize=10, loc="upper left")
    histogram_axis.tick_params(labelsize=10)
    fig.tight_layout(h_pad=2.4)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    summary_path = args.embeddings / "summary.json"
    array_path = args.embeddings / "embeddings.npy"
    ids_path = args.embeddings / "ids.tsv"
    for path in (summary_path, array_path, ids_path, MANIFEST):
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = json.loads(summary_path.read_text())
    manifest = json.loads(MANIFEST.read_text())
    model_name = args.model or summary.get("model")
    if model_name not in manifest["models"]:
        raise ValueError(f"Unknown or missing embedding model: {model_name}")
    if args.model and summary.get("model") and args.model != summary["model"]:
        raise ValueError(
            f"--model {args.model} conflicts with embedding metadata: {summary['model']}"
        )
    info = manifest["models"][model_name]
    if summary.get("model") != model_name and args.model is None:
        raise ValueError("Embedding metadata does not identify a supported model")
    if summary.get("embedding_file_sha256") and sha256(array_path) != summary["embedding_file_sha256"]:
        raise ValueError("Embedding checksum does not match summary.json")

    embeddings = np.load(array_path, mmap_mode="r")
    if embeddings.ndim != 2 or embeddings.shape[1] != info["dimension"]:
        raise ValueError(f"Expected (*, {info['dimension']}) embeddings; found {embeddings.shape}")
    if len(embeddings) == 0:
        raise ValueError("Embedding array contains no proteins")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinity")
    ids = read_ids(ids_path, len(embeddings))
    sequences_path = args.embeddings / "sequences.faa"
    sequences = read_sequences(sequences_path, ids) if sequences_path.is_file() else None

    import torch

    checkpoint_path = ROOT / info["checkpoint"]
    if sha256(checkpoint_path) != info["sha256"]:
        raise ValueError(f"Frozen checkpoint checksum mismatch: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    validate_classifier_metadata(checkpoint, info, ["negative", "positive"])
    model = mlp_class(torch, info["dimension"])().eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(embeddings), args.batch_size):
            values = torch.from_numpy(np.array(
                embeddings[start : start + args.batch_size], dtype=np.float32, copy=True
            ))
            predictions.append(torch.sigmoid(model(values)).numpy())
    scores = np.concatenate(predictions)
    threshold = float(info["validation_threshold"])

    diagnostic_classes = None
    diagnostic_probabilities = None
    diagnostic_calls = None
    diagnostic_confidences = None
    localization = {}
    localization_output = args.localization_output or args.output.with_name(
        f"{args.output.stem}_localization.tsv"
    )
    negative = scores < threshold
    if model_name == "prott5":
        diagnostic_info = manifest["diagnostic_model"]
        if diagnostic_info["embedding_model"] != model_name or diagnostic_info["dimension"] != info["dimension"]:
            raise ValueError("Diagnostic-model metadata is incompatible with ProtT5")
        diagnostic_path = ROOT / diagnostic_info["checkpoint"]
        if sha256(diagnostic_path) != diagnostic_info["sha256"]:
            raise ValueError(f"Frozen diagnostic checkpoint checksum mismatch: {diagnostic_path}")
        diagnostic_state = torch.load(diagnostic_path, map_location="cpu", weights_only=False)
        diagnostic_classes = list(diagnostic_info["classes"])
        validate_classifier_metadata(diagnostic_state, diagnostic_info, diagnostic_classes)
        diagnostic_model = diagnostic_mlp_class(torch, info["dimension"], len(diagnostic_classes))().eval()
        diagnostic_model.load_state_dict(diagnostic_state["model_state_dict"])
        chunks = []
        negative_rows = np.flatnonzero(negative)
        with torch.inference_mode():
            for start in range(0, len(negative_rows), args.batch_size):
                rows = negative_rows[start : start + args.batch_size]
                values = torch.from_numpy(np.array(
                    embeddings[rows], dtype=np.float32, copy=True
                ))
                chunks.append(torch.softmax(diagnostic_model(values), dim=1).numpy())
        diagnostic_probabilities = (np.concatenate(chunks) if chunks else
                                    np.empty((0, len(diagnostic_classes)), dtype=np.float32))
        codes = diagnostic_probabilities.argmax(axis=1) if len(diagnostic_probabilities) else np.array([], dtype=int)
        diagnostic_calls = np.asarray(diagnostic_classes)[codes]
        diagnostic_confidences = (diagnostic_probabilities[np.arange(len(codes)), codes]
                                  if len(codes) else np.array([], dtype=np.float32))

        residue_path = args.embeddings / summary.get("residue_embedding_file", "residue_embeddings.npy")
        offsets_path = args.embeddings / summary.get("residue_offsets_file", "residue_offsets.npy")
        if summary.get("residue_embeddings_retained"):
            for path, key in (
                (residue_path, "residue_embedding_file_sha256"),
                (offsets_path, "residue_offsets_file_sha256"),
            ):
                if not path.is_file():
                    raise FileNotFoundError(path)
                if summary.get(key) and sha256(path) != summary[key]:
                    raise ValueError(f"Residue-embedding checksum mismatch: {path}")
            if sequences is None:
                raise FileNotFoundError(
                    "sequences.faa is required to report localized amino acids"
                )
            residue_embeddings = np.load(residue_path, mmap_mode="r")
            residue_offsets = np.load(offsets_path)
            if (residue_embeddings.ndim != 2 or residue_embeddings.shape[1] != 1024
                    or residue_offsets.shape != (len(ids) + 1,)
                    or int(residue_offsets[-1]) != len(residue_embeddings)):
                raise ValueError("Invalid residue-embedding store")
            expected_lengths = np.array([len(sequence) for sequence in sequences], dtype=np.int64)
            if not np.array_equal(np.diff(residue_offsets), expected_lengths):
                raise ValueError("Residue offsets do not match sequence lengths")
            localizable_mask = np.isin(
                diagnostic_calls, ["chimeric", "splice_artifact", "terminal_abnormal"]
            )
            localizable_negative_rows = negative_rows[localizable_mask]
            localizable_classes = diagnostic_calls[localizable_mask]
            if len(localizable_negative_rows):
                from localizer import load_localizer, localize_rows

                from embed import choose_device
                localization_device = choose_device(
                    torch, args.localization_device, purpose="error localization"
                )
                localizer_info = manifest["localization_model"]
                localizer_path = ROOT / localizer_info["checkpoint"]
                localizer, _ = load_localizer(
                    torch, localizer_path, localizer_info["sha256"], sha256,
                    localization_device,
                )
                validated_range = localizer_info.get("validated_length_range", [20, 2000])
                outside = [
                    row for row in localizable_negative_rows
                    if not validated_range[0] <= len(sequences[row]) <= validated_range[1]
                ]
                if outside:
                    print(
                        f"WARNING: localizing {len(outside):,} proteins outside the validated "
                        f"length range {validated_range[0]}-{validated_range[1]} aa.",
                        file=sys.stderr,
                    )
                localization = localize_rows(
                    torch, localizer, residue_embeddings, residue_offsets,
                    localizable_negative_rows, localizable_classes, localization_device,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        header = ["protein_id", "binary_call", "protein_likeness_score",
                  "passes_frozen_threshold", "score_band", "diagnostic_class",
                  "diagnostic_class_probability", "localization_status",
                  "localized_residue_number", "localized_amino_acid",
                  "localization_probability"]
        if diagnostic_classes:
            header.extend(f"probability_{name}" for name in diagnostic_classes)
        writer.writerow(header)
        negative_row = 0
        for row_index, (identifier, score) in enumerate(zip(ids, scores)):
            is_positive = bool(score >= threshold)
            band = ("negative_below_threshold" if not is_positive else
                    "positive_>=0.9" if score >= 0.9 else "positive_below_0.9")
            row = [identifier, "positive" if is_positive else "negative", f"{score:.8f}",
                   str(is_positive), band, "", "", "not_applicable_positive" if is_positive else "", "", "", ""]
            if diagnostic_classes:
                row.extend([""] * len(diagnostic_classes))
                if not is_positive:
                    row[5] = diagnostic_calls[negative_row]
                    row[6] = f"{diagnostic_confidences[negative_row]:.8f}"
                    if diagnostic_calls[negative_row] in ("cryptic_orf", "spurious_orfs"):
                        row[7] = "not_applicable_spurious_orf"
                    elif not summary.get("residue_embeddings_retained"):
                        row[7] = "unavailable_no_residue_embeddings"
                    elif expected_row := localization.get(row_index):
                        peak, probability = expected_row
                        row[7:11] = ["localized", str(peak + 1), sequences[row_index][peak],
                                     f"{probability:.8f}"]
                    row[11:] = [f"{value:.8f}" for value in diagnostic_probabilities[negative_row]]
                    negative_row += 1
            writer.writerow(row)
    localization_output.parent.mkdir(parents=True, exist_ok=True)
    with localization_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("protein_id", "diagnostic_class", "protein_length",
                         "localized_residue_number", "localized_amino_acid",
                         "localization_probability"))
        for row in sorted(localization):
            peak, probability = localization[row]
            writer.writerow((ids[row], diagnostic_calls[np.searchsorted(negative_rows, row)],
                             len(sequences[row]), peak + 1, sequences[row][peak],
                             f"{probability:.8f}"))
    plot_path = args.plot or args.output.with_name(f"{args.output.stem}_plot.png")
    make_plot(scores, threshold, diagnostic_calls, diagnostic_classes, plot_path)
    print(f"Scored {len(scores):,} proteins with {model_name}")
    print(f"Binary calls: {int((~negative).sum()):,} positive; {int(negative.sum()):,} negative")
    if diagnostic_classes:
        print(f"Assigned conditional diagnostic probabilities to {int(negative.sum()):,} negatives")
        print(f"Localized {len(localization):,} chimeric, splice-artifact, or terminal negatives")
    else:
        print("Conditional diagnostics are available only for ProtT5 embeddings")
    print(f"TSV:  {args.output}")
    print(f"Localization TSV: {localization_output}")
    print(f"Plot: {plot_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
