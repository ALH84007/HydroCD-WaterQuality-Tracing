"""
Independent variant training entry point.

This launcher keeps the default AppConfig untouched and supports runtime config
overrides via JSON payload/file for isolated experiments (e.g., 24-step runs).
"""
import argparse
import json
import logging
import os
import socket
import sys
import time
import traceback
from datetime import datetime, timedelta
from typing import Dict, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

# Add project root to path
current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(current_file_path)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from wq_causal.config import AppConfig
from wq_causal.data.data_processor import DataProcessor
from wq_causal.data.loader import create_dataloaders
from wq_causal.models.hydrocd import HydroCDModel
from wq_causal.training.trainer import Trainer
from wq_causal.utils.experiment import apply_config_dict, get_processor, save_experiment_state, save_json, serialize_history
from wq_causal.utils.helpers import get_logger, set_seed


def setup_ddp(rank: int, world_size: int, master_port: int, config: AppConfig) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(master_port)
    backend = config.ddp_backend or ("gloo" if sys.platform == "win32" else "nccl")

    last_err = None
    for _ in range(10):
        try:
            dist.init_process_group(
                backend,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=int(config.ddp_timeout_seconds)),
            )
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except Exception:
                    pass
            time.sleep(0.5)
    if last_err is not None:
        print(f"Failed to initialize DDP on rank {rank} with MASTER_PORT={master_port}: {last_err}")
        raise last_err

    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def _load_override_payload(overrides: Optional[str], overrides_file: Optional[str]) -> Dict:
    merged: Dict = {}

    if overrides_file:
        with open(overrides_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("--overrides_file must contain a JSON object")
        merged.update(data)

    if overrides:
        payload = overrides
        if os.path.isfile(overrides):
            with open(overrides, "r", encoding="utf-8") as f:
                payload = f.read()
        data = json.loads(payload)
        if not isinstance(data, dict):
            raise ValueError("--overrides must be a JSON object or a JSON file path")
        merged.update(data)

    return merged


def _pick_master_port(master_port: Optional[int]) -> int:
    if master_port is not None:
        return int(master_port)
    if os.environ.get("MASTER_PORT"):
        return int(os.environ["MASTER_PORT"])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def _build_exp_dir(exp_root: str, exp_name: Optional[str]) -> str:
    run_name = exp_name if exp_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(exp_root, run_name)


def main_worker(rank, world_size, master_port, config, exp_dir, log_dir, ckpt_dir):
    setup_ddp(rank, world_size, master_port, config)

    log_path = os.path.join(log_dir, f"training_rank{rank}.log")
    logger = get_logger(log_path=log_path)
    if not is_main_process(rank):
        for handler in list(logger.handlers):
            if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout:
                logger.removeHandler(handler)

    if is_main_process(rank):
        logger.info(f"Experiment Directory: {exp_dir}")
        logger.info(f"Independent variant training enabled. Rank: {rank}/{world_size}")

    try:
        set_seed(config.seed + rank)

        if is_main_process(rank):
            logger.info("Loading data...")
        train_loader, val_loader, test_loader = create_dataloaders(config)
        if is_main_process(rank):
            save_experiment_state(exp_dir, config, train_loader, val_loader, test_loader)

        processor = get_processor(train_loader)
        if processor is None:
            raise RuntimeError("Failed to resolve training processor from train_loader")
        adj, dist_mat, vel_mat = processor.get_matrices()

        if is_main_process(rank):
            logger.info("Creating model...")
        model = HydroCDModel(
            config,
            topology_matrix=adj,
            distance_matrix=dist_mat,
            velocity_matrix=vel_mat,
        )

        device = torch.device(f"cuda:{rank}")
        model = model.to(device)
        model = DDP(
            model,
            device_ids=[rank],
            # Stage-dependent branches can leave some params unused on certain
            # steps; default to True for robust multi-GPU runs.
            find_unused_parameters=bool(getattr(config, "ddp_find_unused_parameters", True)),
        )

        if is_main_process(rank):
            logger.info(f"Model parameters: {sum(p.numel() for p in model.module.parameters()):,}")

        trainer = Trainer(
            config,
            model,
            train_loader,
            val_loader,
            test_loader,
            device=device,
            logger=logger,
        )

        if is_main_process(rank):
            logger.info("\nStarting training...")

        trainer.train_stage1()
        dist.barrier()
        if is_main_process(rank):
            trainer.save_model(os.path.join(ckpt_dir, "stage1_model.pth"))
        dist.barrier()

        trainer.train_stage2()
        dist.barrier()
        if is_main_process(rank):
            trainer.save_model(os.path.join(ckpt_dir, "best_model.pth"))
            history_path = os.path.join(ckpt_dir, "training_history.json")
            save_json(history_path, serialize_history(trainer.history))
            logger.info(f"Training history saved to {history_path}")
            logger.info("\nTraining completed successfully!")
        dist.barrier()

    except Exception as exc:
        logger.error(f"Rank {rank}: An error occurred: {str(exc)}")
        logger.error(traceback.format_exc())
        try:
            if is_main_process(rank) and "trainer" in locals():
                trainer.save_model(os.path.join(ckpt_dir, "emergency_save.pth"))
        except Exception:
            pass
        raise
    finally:
        cleanup_ddp()


def main():
    parser = argparse.ArgumentParser(description="Independent variant training with runtime config overrides")
    parser.add_argument("--exp_root", type=str, default="experiments_variant")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--overrides", type=str, default=None, help="JSON object string or JSON file path")
    parser.add_argument("--overrides_file", type=str, default=None, help="JSON file path")
    parser.add_argument("--master_port", type=int, default=None, help="Optional fixed DDP master port")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Variant training requires CUDA GPUs")
    world_size = torch.cuda.device_count()
    if world_size < 1:
        raise RuntimeError("No visible GPUs found")

    override_payload = _load_override_payload(args.overrides, args.overrides_file)
    config = AppConfig()
    apply_config_dict(config, override_payload)

    exp_dir = _build_exp_dir(args.exp_root, args.exp_name)
    log_dir = os.path.join(exp_dir, "logs")
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    save_json(
        os.path.join(exp_dir, "variant_info.json"),
        {
            "exp_root": os.path.abspath(args.exp_root),
            "exp_name": args.exp_name,
            "applied_overrides": override_payload,
            "world_size": int(world_size),
        },
    )

    print("Preprocessing data in main process to update config dimensions...")
    processor = DataProcessor(config)
    processor.load_raw_data()
    processor.process()

    master_port = _pick_master_port(args.master_port)
    mp.spawn(
        main_worker,
        args=(world_size, master_port, config, exp_dir, log_dir, ckpt_dir),
        nprocs=world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
