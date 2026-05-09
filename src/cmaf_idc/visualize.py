from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .gradcam import GradCAM, preprocess_image_for_gradcam, overlay_cam_on_image


def chunk_dataframe(df, chunk_size):
    return [df.iloc[i:i + chunk_size].reset_index(drop=True) for i in range(0, len(df), chunk_size)]


def select_representative_cases(error_df, n_total=4, threshold=0.48):
    df = error_df.copy()
    if len(df) == 0:
        return df.head(0)

    high_n = max(n_total - 1, 1)
    high_conf = df.sort_values("wrong_confidence", ascending=False)

    selected_rows = []
    selected_indices = set()

    for idx, row in high_conf.iterrows():
        if len(selected_rows) >= high_n:
            break
        selected_rows.append(row)
        selected_indices.add(idx)

    borderline_candidates = df.loc[~df.index.isin(selected_indices)].copy()
    if len(borderline_candidates) > 0:
        borderline_candidates = borderline_candidates.sort_values("distance_to_threshold", ascending=True)
        selected_rows.append(borderline_candidates.iloc[0])

    selected_df = pd.DataFrame(selected_rows).reset_index(drop=True)

    if len(selected_df) > 1:
        borderline_idx = selected_df["distance_to_threshold"].idxmin()
        borderline_row = selected_df.loc[[borderline_idx]]
        other_rows = selected_df.drop(index=borderline_idx).sort_values("wrong_confidence", ascending=False)
        selected_df = pd.concat([other_rows, borderline_row], axis=0).reset_index(drop=True)

    return selected_df


def prepare_selected_failure_samples(pred_morph_df, n_fp=4, n_fn=4, threshold=0.48):
    df = pred_morph_df.copy()

    if "prob_benign" not in df.columns:
        df["prob_benign"] = 1.0 - df["prob_malignant"]

    df["wrong_confidence"] = np.where(
        df["error_type"] == "false_positive_malignant",
        df["prob_malignant"],
        np.where(df["error_type"] == "false_negative_malignant", df["prob_benign"], np.nan),
    )
    df["distance_to_threshold"] = np.abs(df["prob_malignant"] - threshold)

    from .morphology import infer_failure_mode
    df["failure_mode_label"] = df.apply(infer_failure_mode, axis=1)

    fp_df = df[df["error_type"] == "false_positive_malignant"].copy()
    fn_df = df[df["error_type"] == "false_negative_malignant"].copy()

    fp_sel = select_representative_cases(fp_df, n_total=n_fp, threshold=threshold)
    fn_sel = select_representative_cases(fn_df, n_total=n_fn, threshold=threshold)

    selected = pd.concat([fp_sel, fn_sel], axis=0).reset_index(drop=True)
    return selected, fp_sel, fn_sel


def plot_failure_rows_publication_paged(
    samples_df,
    model,
    eval_transform,
    device,
    output_dir,
    image_size=224,
    base_filename="failure_cases_triplet_publication_idc",
    title="Representative Failure Cases on the IDC Test Set",
    rows_per_page=4,
    fig_width=14,
    row_height=3.2,
    save_png=True,
    save_pdf=True,
):
    if len(samples_df) == 0:
        print("No samples to plot.")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    order_map = {
        "false_positive_malignant": 0,
        "false_negative_malignant": 1,
    }

    df = samples_df.copy()
    df["error_order"] = df["error_type"].map(order_map)
    df = df.sort_values(
        by=["error_order", "wrong_confidence"],
        ascending=[True, False],
    ).reset_index(drop=True)

    pages = chunk_dataframe(df, rows_per_page)
    saved_paths = []

    for page_num, page_df in enumerate(pages, start=1):
        n_rows = len(page_df)
        n_cols = 3

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(fig_width, row_height * n_rows),
            dpi=300,
        )

        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        col_titles = ["Ground Truth", "Model Prediction", "Grad-CAM"]
        for j in range(n_cols):
            axes[0, j].set_title(col_titles[j], fontsize=13, fontweight="bold", pad=10)

        target_layer = model.spatial_branch.layer4
        cam_generator = GradCAM(model, target_layer)

        for i, (_, row) in enumerate(page_df.iterrows()):
            image_tensor, display_img = preprocess_image_for_gradcam(
                row["path"], eval_transform, device, image_size=image_size
            )

            target_class = int(row["pred_label"])
            cam = cam_generator.generate(image_tensor, target_class=target_class)
            overlay = overlay_cam_on_image(display_img, cam)

            ax1 = axes[i, 0]
            ax1.imshow(display_img)
            ax1.axis("off")
            ax1.text(0.5, -0.10, f"True: {row['true_class']}", transform=ax1.transAxes,
                     ha="center", va="top", fontsize=9)

            ax2 = axes[i, 1]
            ax2.imshow(display_img)
            ax2.axis("off")
            ax2.text(0.5, -0.10,
                     f"Pred: {row['pred_class']} | P(mal): {row['prob_malignant']:.3f}",
                     transform=ax2.transAxes, ha="center", va="top", fontsize=9)

            ax3 = axes[i, 2]
            ax3.imshow(overlay)
            ax3.axis("off")
            ax3.text(0.5, -0.10, row["failure_mode_label"], transform=ax3.transAxes,
                     ha="center", va="top", fontsize=8.8)

            group_label = "FP" if row["error_type"] == "false_positive_malignant" else "FN"
            axes[i, 0].text(-0.13, 0.5, group_label, transform=axes[i, 0].transAxes,
                            rotation=90, va="center", ha="center", fontsize=10.5,
                            fontweight="bold")

        cam_generator.remove_hooks()

        fp_count = (page_df["error_type"] == "false_positive_malignant").sum()
        fn_count = (page_df["error_type"] == "false_negative_malignant").sum()
        if fp_count > 0 and fn_count > 0 and fp_count < n_rows:
            y_sep = axes[fp_count - 1, 0].get_position().y0 - 0.01
            fig.add_artist(
                plt.Line2D([0.06, 0.98], [y_sep, y_sep], transform=fig.transFigure,
                           color="black", linewidth=0.8, alpha=0.4)
            )

        fig.suptitle(f"{title} (Page {page_num})", fontsize=16, fontweight="bold", y=0.995)

        plt.subplots_adjust(
            left=0.08,
            right=0.98,
            top=0.94,
            bottom=0.05,
            wspace=0.18,
            hspace=0.55,
        )

        png_path = output_dir / f"{base_filename}_page{page_num}.png"
        pdf_path = output_dir / f"{base_filename}_page{page_num}.pdf"

        if save_png:
            plt.savefig(png_path, dpi=400, facecolor="white", bbox_inches=None, pad_inches=0.15)
            saved_paths.append(str(png_path))

        if save_pdf:
            plt.savefig(pdf_path, facecolor="white", bbox_inches=None, pad_inches=0.15)
            saved_paths.append(str(pdf_path))

        plt.close(fig)

    return saved_paths
