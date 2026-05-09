import numpy as np
import torch
from tqdm import tqdm

from .metrics import compute_binary_metrics


def train_one_epoch(model, loader, criterion, optimizer, device, ib_weight=0.001):
    model.train()

    total_loss = 0.0
    all_true = []
    all_pred = []
    all_prob_malignant = []

    for images, labels, _ in tqdm(loader, desc="Training", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        output = model(images)
        logits = output["logits"]

        classification_loss = criterion(logits, labels)
        entropy_loss = ib_weight * output["attention_entropy"]
        loss = classification_loss + entropy_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        probs = torch.softmax(logits.detach(), dim=1)
        preds = torch.argmax(probs, dim=1)

        total_loss += loss.item() * images.size(0)
        all_true.extend(labels.detach().cpu().numpy())
        all_pred.extend(preds.detach().cpu().numpy())
        all_prob_malignant.extend(probs[:, 1].detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_binary_metrics(all_true, all_pred, all_prob_malignant)

    return avg_loss, metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, ib_weight=0.001):
    model.eval()

    total_loss = 0.0
    all_true = []
    all_pred = []
    all_probs = []
    all_paths = []
    tau_values = []

    for images, labels, paths in tqdm(loader, desc="Evaluating", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        output = model(images)
        logits = output["logits"]

        classification_loss = criterion(logits, labels)
        entropy_loss = ib_weight * output["attention_entropy"]
        loss = classification_loss + entropy_loss

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        total_loss += loss.item() * images.size(0)
        all_true.extend(labels.detach().cpu().numpy())
        all_pred.extend(preds.detach().cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())
        all_paths.extend(paths)
        tau_values.append(output["tau"].detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    all_probs = np.array(all_probs)

    metrics = compute_binary_metrics(all_true, all_pred, all_probs[:, 1])
    mean_tau = np.mean(np.vstack(tau_values), axis=0)

    return (
        avg_loss,
        metrics,
        np.array(all_true),
        np.array(all_pred),
        all_probs,
        all_paths,
        mean_tau,
    )
