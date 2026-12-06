import json
import os
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

from ..config import AppConfig


def save_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def serialize_history(history: Dict[str, Any]) -> Dict[str, Any]:
    serialized = {}
    for key, values in history.items():
        if isinstance(values, list):
            serialized[key] = [float(v) if isinstance(v, (int, float)) else v for v in values]
        else:
            serialized[key] = values
    return serialized


def apply_config_dict(config: AppConfig, payload: Optional[Dict[str, Any]]) -> AppConfig:
    if not payload:
        return config
    config_fields = getattr(config, "__dataclass_fields__", {})
    for key, value in payload.items():
        if key == "data_dir":
            if isinstance(value, str) and os.path.exists(value):
                config.data_dir = value
            continue
        if key in config_fields:
            setattr(config, key, value)
    return config


def infer_experiment_dir(checkpoint_path: str) -> str:
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    if os.path.basename(ckpt_dir) == "checkpoints":
        return os.path.dirname(ckpt_dir)
    return ckpt_dir


def unwrap_dataset(data_source: Any) -> Any:
    dataset = getattr(data_source, "dataset", data_source)
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset


def get_processor(data_source: Any) -> Any:
    return getattr(unwrap_dataset(data_source), "processor", None)


def get_station_ids(data_source: Any) -> Any:
    return getattr(unwrap_dataset(data_source), "station_ids", None)


def _subset_indices(dataset: Any) -> list:
    indices = getattr(dataset, "indices", None)
    if indices is None:
        return list(range(len(dataset)))
    return [int(idx) for idx in indices]


def build_split_manifest(config: AppConfig, train_loader, val_loader, test_loader) -> Dict[str, Any]:
    base_dataset = unwrap_dataset(train_loader)
    train_indices = _subset_indices(train_loader.dataset)
    val_indices = _subset_indices(val_loader.dataset)
    test_indices = _subset_indices(test_loader.dataset)
    return {
        "train_ratio": float(config.train_ratio),
        "val_ratio": float(config.val_ratio),
        "full_length": int(len(base_dataset)),
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
    }


def save_experiment_state(
    exp_dir: str,
    config: AppConfig,
    train_loader=None,
    val_loader=None,
    test_loader=None,
) -> None:
    config_dict = asdict(config)
    config_path = os.path.join(exp_dir, "config_backup.txt")
    os.makedirs(exp_dir, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        f.write("Experiment Configuration:\n")
        f.write("=" * 50 + "\n")
        for key, value in config_dict.items():
            f.write(f"{key}: {value}\n")
    save_json(os.path.join(exp_dir, "config.json"), config_dict)
    if train_loader is not None and val_loader is not None and test_loader is not None:
        split_manifest = build_split_manifest(config, train_loader, val_loader, test_loader)
        save_json(os.path.join(exp_dir, "split_manifest.json"), split_manifest)


def load_experiment_state(
    checkpoint_path: Optional[str] = None,
    exp_dir: Optional[str] = None,
    checkpoint_config: Optional[Dict[str, Any]] = None,
) -> Tuple[AppConfig, Optional[Dict[str, Any]], Optional[str]]:
    if exp_dir is None and checkpoint_path is not None:
        exp_dir = infer_experiment_dir(checkpoint_path)
    config = AppConfig()
    if exp_dir is not None:
        config_json_path = os.path.join(exp_dir, "config.json")
        if os.path.exists(config_json_path):
            with open(config_json_path, "r", encoding="utf-8") as f:
                apply_config_dict(config, json.load(f))
    apply_config_dict(config, checkpoint_config)
    split_manifest = None
    if exp_dir is not None:
        split_path = os.path.join(exp_dir, "split_manifest.json")
        if os.path.exists(split_path):
            with open(split_path, "r", encoding="utf-8") as f:
                split_manifest = json.load(f)
    return config, split_manifest, exp_dir
