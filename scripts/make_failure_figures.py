import argparse
from pathlib import Path
import sys
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from cmaf_idc.data import get_transforms
from cmaf_idc.model import CMAFNetIDC
from cmaf_idc.morphology import add_morphology_features, summarize_morphology
from cmaf_idc.visualize import prepare_selected_failure_samples, plot_failure_rows_publication_paged
from cmaf_idc.utils import ensure_dir, load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-fp", type=int, default=4)
    parser.add_argument("--n-fn", type=int, default=4)
    parser.add_argument("--rows-per-page", type=int, default=4)
    parser.add_argument("--fig-width", type=float, default=14)
    parser.add_argument("--row-height", type=float, default=3.2)
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pred_df = pd.read_csv(args.predictions_csv)
    checkpoint = load_checkpoint(args.checkpoint, device)
    image_size = int(checkpoint.get("image_size", 224))

    _, eval_transform = get_transforms(image_size)

    model = CMAFNetIDC(num_classes=2, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pred_morph_df = add_morphology_features(pred_df, resize_to=image_size)
    pred_morph_path = output_dir / "test_predictions_with_morphology_features.csv"
    pred_morph_df.to_csv(pred_morph_path, index=False)

    correct_vs_error, fn_summary = summarize_morphology(pred_morph_df)
    correct_vs_error.to_csv(output_dir / "morphology_summary_correct_vs_misclassified.csv")
    fn_summary.to_csv(output_dir / "morphology_summary_false_negative_vs_correct_malignant.csv")

    threshold = float(pred_df["threshold"].iloc[0]) if "threshold" in pred_df.columns else 0.48
    selected, fp_sel, fn_sel = prepare_selected_failure_samples(
        pred_morph_df,
        n_fp=args.n_fp,
        n_fn=args.n_fn,
        threshold=threshold,
    )

    selected.to_csv(output_dir / "selected_failure_cases.csv", index=False)
    fp_sel.to_csv(output_dir / "selected_false_positives.csv", index=False)
    fn_sel.to_csv(output_dir / "selected_false_negatives.csv", index=False)

    saved = plot_failure_rows_publication_paged(
        samples_df=selected,
        model=model,
        eval_transform=eval_transform,
        device=device,
        output_dir=output_dir,
        image_size=image_size,
        rows_per_page=args.rows_per_page,
        fig_width=args.fig_width,
        row_height=args.row_height,
    )

    print("Saved morphology-enriched predictions:", pred_morph_path)
    print("Saved selected failure cases:", output_dir / "selected_failure_cases.csv")
    print("Saved figures:")
    for p in saved:
        print(p)


if __name__ == "__main__":
    main()
