
import numpy as np
import json
from pathlib import Path


def serialise_metrics(metrics):

    return {
        key: value.tolist() if isinstance(value, np.ndarray)
        else float(value)
        for key, value in metrics.items()
    }


def summarise_results(records, split="test"):

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "horse_precision",
        "horse_recall",
        "horse_f1",
    ]

    summary = {}

    for metric in metric_names:

        values = np.array([
            record[split][metric]
            for record in records
        ])

        summary[metric] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
        }

    return summary


def print_summary(summary):

    for metric, values in summary.items():

        mean = values["mean"]
        std = values["sample_std"]

        print(f"{metric}: {mean:.4f} ± {std:.4f}")


def save_results(results, file_path):

    file_path = Path(file_path)

    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w") as file:
        json.dump(results, file, indent=2, allow_nan=False)

    print("Saved:", file_path)