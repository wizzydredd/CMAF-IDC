import argparse
from pathlib import Path
import sys
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from cmaf_idc.config import RuntimeConfig, LABEL_NAMES
from cmaf_idc.data import get_transforms, make_dataloader
from cmaf_idc.model import CMAFNetIDC
from cmaf_idc.losses import AdaptiveClassBalancedFocalLoss
from cmaf_idc.engine import train_one_epoch, evaluate
from cmaf_idc.utils import set_seed, ensure_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ib-weight", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)

    train_transform, eval_transform = get_transforms(args.image_size)

    train_loader = make_dataloader(
        train_df, train_transform, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = make_dataloader(
        val_df, eval_transform, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available()
    )

    class_counts = train_df["label"].value_counts().sort_index().values
    print("Training class counts:", class_counts)

    model = CMAFNetIDC(num_classes=2, pretrained=not args.no_pretrained).to(device)
    criterion = AdaptiveClassBalancedFocalLoss(class_counts=class_counts).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_bal_acc = 0.0
    best_model_path = output_dir / "best_cmafnet_idc_reproduced.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, ib_weight=args.ib_weight
        )

        val_loss, val_metrics, _, _, _, _, mean_tau = evaluate(
            model, val_loader, criterion, device, ib_weight=args.ib_weight
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"tau_head_{i}": float(mean_tau[i]) for i in range(len(mean_tau))},
        }
        history.append(row)

        print("Train loss:", round(train_loss, 4))
        print("Val loss:", round(val_loss, 4))
        print("Train balanced accuracy:", round(train_metrics["balanced_accuracy"], 4))
        print("Val balanced accuracy:", round(val_metrics["balanced_accuracy"], 4))
        print("Val malignant sensitivity:", round(val_metrics["sensitivity_malignant"], 4))
        print("Val AUPRC:", round(val_metrics["auprc"], 4))

        if val_metrics["balanced_accuracy"] > best_val_bal_acc:
            best_val_bal_acc = val_metrics["balanced_accuracy"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "label_names": LABEL_NAMES,
                "image_size": args.image_size,
                "train_class_counts": class_counts,
                "epoch": epoch,
                "val_metrics": val_metrics,
            }, best_model_path)
            print("Saved best model:", best_model_path)

    history_df = pd.DataFrame(history)
    history_path = output_dir / "training_history_cmafnet_idc_reproduced.csv"
    history_df.to_csv(history_path, index=False)
    print("Saved history:", history_path)


if __name__ == "__main__":
    main()
