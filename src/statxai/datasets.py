"""Training and evaluation partitions with source row identifiers."""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DataSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray
    feature_names: list[str]
    train_indices: np.ndarray
    eval_indices: np.ndarray
    dataset: str = "Wisconsin Diagnostic Breast Cancer"
    classes: tuple[str, str] = ("malignant", "benign")


def wdbc(split_seed: int, test_fraction: float) -> DataSplit:
    dataset = load_breast_cancer()
    if dataset.target_names.tolist() != ["malignant", "benign"]:
        raise ValueError("Expected class 0 for malignant and class 1 for benign")

    train, evaluation = train_test_split(
        np.arange(len(dataset.target)),
        test_size=test_fraction,
        random_state=split_seed,
        stratify=dataset.target,
    )
    return DataSplit(
        x_train=dataset.data[train],
        y_train=dataset.target[train],
        x_eval=dataset.data[evaluation],
        y_eval=dataset.target[evaluation],
        feature_names=dataset.feature_names.tolist(),
        train_indices=train,
        eval_indices=evaluation,
    )
