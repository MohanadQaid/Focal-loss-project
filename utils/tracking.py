"""Per-example tracking of training outputs.

Shared by the 2% and 5% label-noise runs, so both save exactly the same data.
After each epoch, record_train_outputs() looks at every training image once and
returns P(horse) and the per-image training loss. save_per_example() writes all
epochs for one run to a compressed .npz file.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def record_train_outputs(model, dataset, device, class_weights, gamma=0.0, batch_size=512):
    """Return (p_horse, loss) for every image in dataset, in dataset order.

    Per-image loss = w[y] * (1 - p_y) ** gamma * (-log p_y),
    where y is the label used for training (the noisy label) and p_y its probability.
    With gamma = 0 this is weighted cross-entropy before averaging.

    No gradients, fixed order and no random numbers, so calling this between
    epochs does not change training.
    """
    was_training = model.training
    model.eval()

    images, labels = dataset.tensors
    p_horse_parts = []
    loss_parts = []

    for start in range(0, len(labels), batch_size):
        x = images[start:start + batch_size].to(device)
        y = labels[start:start + batch_size].to(device)

        log_probs = F.log_softmax(model(x), dim=1)
        log_p_y = log_probs.gather(1, y.unsqueeze(1)).squeeze(1)
        p_y = log_p_y.exp()

        loss = -class_weights[y] * (1.0 - p_y) ** gamma * log_p_y

        p_horse_parts.append(log_probs[:, 1].exp().cpu())
        loss_parts.append(loss.cpu())

    model.train(was_training)

    p_horse = torch.cat(p_horse_parts).numpy().astype(np.float32)
    loss = torch.cat(loss_parts).numpy().astype(np.float32)
    return p_horse, loss


def save_per_example(file_path, p_horse, loss, clean_labels, noisy_labels,
                     original_indices, noise, gamma, seed):
    """Save one run's per-image outputs.

    p_horse and loss have shape (epochs + 1, n_images): row 0 is before training.
    """
    p_horse = np.asarray(p_horse, dtype=np.float32)
    loss = np.asarray(loss, dtype=np.float32)
    n_images = len(noisy_labels)

    if p_horse.shape != loss.shape or p_horse.shape[1] != n_images:
        raise ValueError("p_horse and loss must both have shape (epochs + 1, n_images).")

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        file_path,
        index=np.arange(n_images, dtype=np.int32),
        original_index=np.asarray(original_indices),
        clean_label=np.asarray(clean_labels, dtype=np.uint8),
        noisy_label=np.asarray(noisy_labels, dtype=np.uint8),
        noisy_mask=np.asarray(clean_labels) != np.asarray(noisy_labels),
        epoch=np.arange(p_horse.shape[0], dtype=np.int32),
        p_horse=p_horse,
        loss=loss,
        noise_percent=np.array(noise),
        gamma=np.array(gamma),
        seed=np.array(seed),
    )

    print("Saved:", file_path)