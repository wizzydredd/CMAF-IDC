import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


MORPH_FEATURES = [
    "background_fraction",
    "tissue_fraction",
    "mean_intensity",
    "contrast",
    "dark_fraction",
    "purple_dark_proxy",
    "edge_density",
    "mean_edge_strength",
    "color_heterogeneity",
]


def compute_patch_morphology_features(path, resize_to=224):
    try:
        img = Image.open(path).convert("RGB")
        img = img.resize((resize_to, resize_to))
        arr = np.asarray(img).astype(np.float32)

        if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return {**{k: np.nan for k in MORPH_FEATURES}, "feature_error": "invalid_image_shape"}

        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b

        background_mask = (r > 220) & (g > 220) & (b > 220)
        background_fraction = background_mask.mean()
        tissue_fraction = 1.0 - background_fraction

        mean_intensity = gray.mean() / 255.0
        contrast = gray.std() / 255.0
        dark_fraction = (gray < 120).mean()

        purple_dark_proxy = (
            (gray < 180)
            & (b > 80)
            & (r > 70)
            & (b >= g * 0.85)
            & (r >= g * 0.85)
        ).mean()

        gray_norm = gray / 255.0
        gy, gx = np.gradient(gray_norm)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        edge_density = (grad_mag > 0.08).mean()
        mean_edge_strength = grad_mag.mean()

        color_heterogeneity = arr.reshape(-1, 3).std(axis=0).mean() / 255.0

        return {
            "background_fraction": background_fraction,
            "tissue_fraction": tissue_fraction,
            "mean_intensity": mean_intensity,
            "contrast": contrast,
            "dark_fraction": dark_fraction,
            "purple_dark_proxy": purple_dark_proxy,
            "edge_density": edge_density,
            "mean_edge_strength": mean_edge_strength,
            "color_heterogeneity": color_heterogeneity,
            "feature_error": "none",
        }

    except Exception as e:
        return {**{k: np.nan for k in MORPH_FEATURES}, "feature_error": str(e)}


def add_morphology_features(pred_df, resize_to=224):
    records = []
    for _, row in tqdm(pred_df.iterrows(), total=len(pred_df), desc="Extracting morphology features"):
        feats = compute_patch_morphology_features(row["path"], resize_to=resize_to)
        feats["path"] = row["path"]
        records.append(feats)

    feature_df = pd.DataFrame(records)
    return pred_df.merge(feature_df, on="path", how="left")


def summarize_morphology(pred_morph_df):
    summary_correct_vs_error = pred_morph_df.groupby("correct")[MORPH_FEATURES].mean().T
    summary_correct_vs_error.columns = ["misclassified_mean", "correct_mean"]
    summary_correct_vs_error["difference_error_minus_correct"] = (
        summary_correct_vs_error["misclassified_mean"] - summary_correct_vs_error["correct_mean"]
    )

    correct_malignant_df = pred_morph_df[
        (pred_morph_df["true_label"] == 1) & (pred_morph_df["pred_label"] == 1)
    ]

    false_negative_df = pred_morph_df[
        pred_morph_df["error_type"] == "false_negative_malignant"
    ]

    fn_summary = pd.DataFrame({
        "false_negative_mean": false_negative_df[MORPH_FEATURES].mean(),
        "correct_malignant_mean": correct_malignant_df[MORPH_FEATURES].mean(),
    })
    fn_summary["difference_FN_minus_correct_malignant"] = (
        fn_summary["false_negative_mean"] - fn_summary["correct_malignant_mean"]
    )

    return summary_correct_vs_error, fn_summary


def infer_failure_mode(row):
    if row["error_type"] == "false_positive_malignant":
        if row["purple_dark_proxy"] > 0.75 and row["edge_density"] > 0.03:
            return "FP: dense glandular tissue"
        elif row["dark_fraction"] > 0.20:
            return "FP: hyperchromatic benign patch"
        elif row["contrast"] > 0.14:
            return "FP: high-texture stroma"
        elif row["tissue_fraction"] > 0.90:
            return "FP: tissue-dense benign patch"
        else:
            return "FP: morphology overlap"

    if row["error_type"] == "false_negative_malignant":
        if row["background_fraction"] > 0.25:
            return "FN: adipose-rich / sparse tumour"
        elif row["contrast"] < 0.10:
            return "FN: low-contrast tissue"
        elif row["purple_dark_proxy"] < 0.60 and row["dark_fraction"] < 0.15:
            return "FN: weak nuclear density"
        elif row["tissue_fraction"] < 0.80:
            return "FN: limited tumour area"
        else:
            return "FN: subtle malignant morphology"

    return "Other"
