import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


def run_epoch(model, loader, criterion,device,class_weights, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_weight = 0.0
    all_labels = []
    all_predictions = []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected.")

            if training:
                loss.backward()
                optimizer.step()

            batch_weight = class_weights[labels].sum().item()
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

            predictions = logits.argmax(dim=1)
            all_labels.append(labels.detach().cpu().numpy())
            all_predictions.append(predictions.detach().cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        pos_label=1,
        zero_division=0,
    )

    return {
        "loss": total_loss / total_weight,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "horse_precision": precision,
        "horse_recall": recall,
        "horse_f1": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }