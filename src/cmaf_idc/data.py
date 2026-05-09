from pathlib import Path
import re
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .config import LABEL_NAMES, IMAGENET_MEAN, IMAGENET_STD


VALID_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def scan_idc_dataset(data_root):
    data_root = Path(data_root)
    patient_dirs = sorted([p for p in data_root.iterdir() if p.is_dir()])

    records = []
    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        for class_folder in ["0", "1"]:
            class_dir = patient_dir / class_folder
            if not class_dir.exists():
                continue

            label = int(class_folder)
            class_name = LABEL_NAMES[label]

            for img_path in class_dir.rglob("*"):
                if img_path.suffix.lower() in VALID_EXTS:
                    records.append({
                        "patient_id": patient_id,
                        "label": label,
                        "class_name": class_name,
                        "path": str(img_path),
                        "filename": img_path.name,
                    })

    return pd.DataFrame(records)


def check_filename_labels(df):
    if len(df) == 0:
        return df
    df = df.copy()
    df["filename_label_ok"] = [
        f"class{label}" in filename
        for label, filename in zip(df["label"], df["filename"])
    ]
    return df


def make_patient_level_splits(df, seed=42):
    patient_summary = df.groupby("patient_id").agg(
        total_images=("path", "count"),
        benign_images=("label", lambda x: int((x == 0).sum())),
        malignant_images=("label", lambda x: int((x == 1).sum())),
    ).reset_index()

    patients = patient_summary["patient_id"].values

    train_patients, temp_patients = train_test_split(
        patients,
        test_size=0.30,
        random_state=seed,
        shuffle=True,
    )

    val_patients, test_patients = train_test_split(
        temp_patients,
        test_size=2 / 3,
        random_state=seed,
        shuffle=True,
    )

    train_df = df[df["patient_id"].isin(train_patients)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_patients)].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_patients)].reset_index(drop=True)

    assert set(train_df["patient_id"]).isdisjoint(set(val_df["patient_id"]))
    assert set(train_df["patient_id"]).isdisjoint(set(test_df["patient_id"]))
    assert set(val_df["patient_id"]).isdisjoint(set(test_df["patient_id"]))

    return train_df, val_df, test_df, patient_summary


class IDCDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        label = int(row["label"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label, row["path"]


def get_transforms(image_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.03,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, eval_transform


def make_dataloader(df, transform, batch_size=32, shuffle=False, num_workers=2, pin_memory=True):
    ds = IDCDataset(df, transform=transform)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def extract_patch_info(path):
    path_obj = Path(path)
    patient_id = path_obj.parts[-3]
    folder_label = path_obj.parts[-2]
    filename = path_obj.name

    match = re.search(r"_x(\d+)_y(\d+)_class([01])", filename)
    if match:
        x_coord = int(match.group(1))
        y_coord = int(match.group(2))
        filename_class = int(match.group(3))
    else:
        x_coord = None
        y_coord = None
        filename_class = None

    return patient_id, folder_label, filename, x_coord, y_coord, filename_class
