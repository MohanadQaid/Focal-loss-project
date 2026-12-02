from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset,DataLoader


def make_dataset(images, labels):
    # Convert NumPy arrays into PyTorch tensors.
    # Rearrange image dimensions and scale pixels from 0–255 to 0–1.
    x = (
        torch.from_numpy(images)
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 255.0
    )

    # Cross-Entropy expects integer class labels of type int64.
    y = torch.from_numpy(labels).long()

    return TensorDataset(x, y)


def load_datasets(noise=0):
    data_dir = Path("deer_horse_data")

    if noise not in [0,2,5]:
        raise ValueError("Noise must be 0, 2 or 5.")

    if noise ==0:
        train_path = data_dir / "train.npz"
    else:
        train_path = (data_dir / "noisy_datasets" / f"train_noise_{noise}pct.npz")

    with np.load(train_path, allow_pickle=False) as data:
        train_dataset = make_dataset(data["images"], data["labels"])
    
    with np.load(data_dir / "validation.npz", allow_pickle=False) as data:
        val_dataset = make_dataset(data["images"], data["labels"])
    with np.load(data_dir / "test.npz", allow_pickle=False) as data:
        test_dataset = make_dataset(data["images"], data["labels"])

    return train_dataset,val_dataset,test_dataset

def make_loaders(train_dataset,val_dataset, seed, batch_size=64):
    # A fresh generator makes training-data shuffling reproducible.
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader