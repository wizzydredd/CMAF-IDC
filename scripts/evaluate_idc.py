import argparse
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from cmaf_idc.data import get_transforms, make_dataloader, extract_patch_info
from cmaf_idc.model import CMAFNetIDC
from cmaf_idc.losses import AdaptiveClassBalancedFocalLoss
from cmaf_idc.engine import evaluate
from cmaf_idc.metrics import find_best_threshold, compute_binary_metrics
from cmaf_idc.utils import ensure_dir, save_json, load_checkpoint


LABEL_NAMES = {0: "benign", 1: "malignant"}


def plot_confusion_matrix(cm, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Benign", "Malignant"])
    ax.set_yticklabels(["Benign", "Malignant"])

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("IDC Test Set Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_prediction_dataframe(y_true, y_pred, y_probs, paths, threshold):
    records = []

    for i in range(len(y_true)):
        true_label = int(y_true[i])
        pred_label = int(y_pred[i])

        prob_benign = float(y_probs[i, 0])
        prob_malignant = float(y_probs[i, 1])
        pred_prob = prob_malignant if pred_label == 1 else prob_benign

        if true_label == 1 and pred_label == 0:
            error_type = "false_negative_malignant"
        elif true_label == 0 and pred_label == 1:
            error_type = "false_positive_malignant"
        else:
            error_type = "correct"

        patient_id, folder_label, filename, x_coord, y_coord, filename_class = extract_patch_info(paths[i])

        records.append({
            "path": paths[i],
            "patient_id": patient_id,
            "filename": filename,
            "x_coord": x_coord,
            "y_coord": y_coord,
            "true_label": true_label,
            "pred_label": pred_label,
            "true_class": LABEL_NAMES[true_label],
            "pred_class": LABEL_NAMES[pred_label],
            "prob_benign": prob_benign,
            "prob_malignant": prob_malignant,
            "pred_prob": pred_prob,
            "threshold": float(threshold),
            "correct": bool(true_label == pred_label),
            "error_type": error_type,
        })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ib-weight", type=float, default=0.001)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = load_checkpoint(args.checkpoint, device)
    image_size = int(checkpoint.get("image_size", 224))
    class_counts = checkpoint.get("train_class_counts", [1, 1])

    _, eval_transform = get_transforms(image_size)

    val_df = pd.read_csv(args.val_csv)
    test_df = pd.read_csv(args.test_csv)

    val_loader = make_dataloader(val_df, eval_transform, args.batch_size, False, args.num_workers, torch.cuda.is_available())
    test_loader = make_dataloader(test_df, eval_transform, args.batch_size, False, args.num_workers, torch.cuda.is_available())

    model = CMAFNetIDC(num_classes=2, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = AdaptiveClassBalancedFocalLoss(class_counts=class_counts).to(device)

    _, _, y_val_true, _, y_val_probs, _, _ = evaluate(
        model, val_loader, criterion, device, ib_weight=args.ib_weight
    )

    if args.threshold is None:
        threshold, threshold_df = find_best_threshold(y_val_true, y_val_probs[:, 1], metric="balanced_accuracy")
    else:
        threshold = float(args.threshold)
        threshold_df = pd.DataFrame()

    if len(threshold_df) > 0:
        threshold_df.to_csv(output_dir / "validation_thresholds.csv", index=False)

    test_loss, test_metrics_argmax, y_true, _, y_probs, test_paths, mean_tau = evaluate(
        model, test_loader, criterion, device, ib_weight=args.ib_weight
    )

    y_pred = (y_probs[:, 1] >= threshold).astype(int)
    test_metrics = compute_binary_metrics(y_true, y_pred, y_probs[:, 1])
    cm = confusion_matrix(y_true, y_pred)

    pred_df = build_prediction_dataframe(y_true, y_pred, y_probs, test_paths, threshold)

    pred_df.to_csv(output_dir / "test_predictions_with_errors.csv", index=False)
    save_json({
        "test_loss": float(test_loss),
        "threshold": float(threshold),
        "test_metrics_thresholded": test_metrics,
        "test_metrics_argmax": test_metrics_argmax,
        "mean_tau": [float(x) for x in mean_tau],
        "confusion_matrix": cm.tolist(),
    }, output_dir / "test_metrics.json")

    plot_confusion_matrix(cm, output_dir / "test_confusion_matrix_idc.png")

    print("Threshold:", threshold)
    print("Metrics:", test_metrics)
    print("Confusion matrix:\n", cm)
    print("Saved predictions to:", output_dir / "test_predictions_with_errors.csv")


if __name__ == "__main__":
    main()
