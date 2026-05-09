import argparse
from pathlib import Path
import pandas as pd
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from cmaf_idc.data import scan_idc_dataset, check_filename_labels, make_patient_level_splits
from cmaf_idc.utils import ensure_dir, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)

    df = scan_idc_dataset(args.data_root)
    df = check_filename_labels(df)

    if len(df) == 0:
        raise RuntimeError("No IDC images found. Check --data-root.")

    train_df, val_df, test_df, patient_summary = make_patient_level_splits(df, seed=args.seed)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    patient_summary.to_csv(output_dir / "patient_summary.csv", index=False)

    summary = pd.DataFrame({
        "split": ["all", "train", "val", "test"],
        "images": [len(df), len(train_df), len(val_df), len(test_df)],
        "patients": [
            df["patient_id"].nunique(),
            train_df["patient_id"].nunique(),
            val_df["patient_id"].nunique(),
            test_df["patient_id"].nunique(),
        ],
        "benign": [
            int((df["label"] == 0).sum()),
            int((train_df["label"] == 0).sum()),
            int((val_df["label"] == 0).sum()),
            int((test_df["label"] == 0).sum()),
        ],
        "malignant": [
            int((df["label"] == 1).sum()),
            int((train_df["label"] == 1).sum()),
            int((val_df["label"] == 1).sum()),
            int((test_df["label"] == 1).sum()),
        ],
    })
    summary.to_csv(output_dir / "dataset_summary.csv", index=False)

    print(summary)
    mismatch_count = int((~df["filename_label_ok"]).sum()) if "filename_label_ok" in df else 0
    print(f"Filename/folder label mismatches: {mismatch_count}")
    print(f"Saved splits to: {output_dir}")


if __name__ == "__main__":
    main()
