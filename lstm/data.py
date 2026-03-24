import numpy as np
import pandas as pd
from pathlib import Path
from tensorflow.keras.utils import timeseries_dataset_from_array


MODULE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODULE_DIR.parent


def resolve_existing_path(path):
    path_obj = Path(path)
    if path_obj.is_absolute() and path_obj.exists():
        return path_obj

    candidates = [
        Path.cwd() / path_obj,
        MODULE_DIR / path_obj,
        PROJECT_DIR / path_obj,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return path_obj


def resolve_first_existing_path(paths):
    for path in paths:
        resolved = resolve_existing_path(path)
        if resolved.exists():
            return resolved
    return Path(paths[0])


def read_csv(path):
    return pd.read_csv(resolve_existing_path(path))


def build_sliding_windows(values, window_size):
    end = len(values) - (window_size + 1)
    windows = [values[i:i + window_size] for i in range(end)]
    targets = values[window_size:-1]
    return np.array(windows), np.array(targets)


def make_timeseries_dataset(data, targets, window_size):
    return timeseries_dataset_from_array(
        data=data,
        targets=targets,
        sequence_length=window_size,
    )
