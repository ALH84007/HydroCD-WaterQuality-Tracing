"""
Strict anchored training entry point.

This launcher reuses a completed experiment's saved config and split manifest,
applies a small set of explicit overrides, and then runs the same DDP training
path as train.py. It is intended for formal robustness runs anchored to one
reference experiment.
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
from typing import Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(current_file_path)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from wq_causal.data.data_processor import DataProcessor
from wq_causal.data.loader import create_dataloaders
from wq_causal.models.hydrocd import HydroCDModel
from wq_causal.training.trainer import Trainer
from wq_causal.utils.experiment import (
    apply_config_dict,
    get_processor,
    load_experiment_state,
    save_experiment_state,
    save_json,
    serialize_history,
)
from wq_causal.utils.helpers import get_logger, set_seed


def setup_ddp(rank, world_size, master_port: int, ddp_backend: Optional[str], timeout_seconds: int):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(master_port)
    backend = ddp_backend or ("gloo" if sys.platform == "win32" else "nccl")

    last_err = None
    for _ in range(10):
        try:
            dist.init_process_group(
                backend,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=int(timeout_seconds)),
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


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def _load_override_payload(arg_value: Optional[str]):
    if not arg_value:
        return {}
    payload = arg_value
    if os.path.isfile(arg_value):
        with open(arg_value, "r", encoding="utf-8") as f:
            payload = f.read()
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("Override payload must be a JSON object")
    return data


def _build_cli_overrides(args):
    overrides = {}
    if args.seed is not None:
        overrides["seed"] = int(args.seed)
    if args.lambda_sparse is not None:
        overrides["lambda_sparse"] = float(args.lambda_sparse)
    if args.gumbel_temperature is not None:
        overrides["gumbel_temperature"] = float(args.gumbel_temperature)
    if args.learning_rate is not None:
        overrides["learning_rate"] = float(args.learning_rate)
    if args.dropout is not None:
        overrides["dropout"] = float(args.dropout)
    if args.weight_decay is not None:
        overrides["weight_decay"] = float(args.weight_decay)
    if args.e1 is not None:
        overrides["e1"] = int(args.e1)
    if args.e2 is not None:
        overrides["e2"] = int(args.e2)
    if args.device is not None:
        overrides["device"] = str(args.device)
    return overrides


def _pick_master_port():
    if os.environ.get("MASTER_PORT"):
        return int(os.environ["MASTER_PORT"])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def _build_exp_dir(exp_root: str, exp_name: Optional[str], anchor_exp: str):
    anchor_name = os.path.basename(os.path.abspath(anchor_exp.rstrip("\\/")))
    if exp_name:
        run_name = exp_name
    else:
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(exp_root, f"{anchor_name}__{run_name}")


def main_worker(rank, world_size, master_port, config, split_manifest, exp_dir, log_dir, ckpt_dir):
    setup_ddp(rank, world_size, master_port, config.ddp_backend, int(config.ddp_timeout_seconds))

    log_path = os.path.join(log_dir, f"training_rank{rank}.log")
    logger = get_logger(log_path=log_path)
    if not is_main_process(rank):
        for handler in list(logger.handlers):
            if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout:
                logger.removeHandler(handler)

    if is_main_process(rank):
        logger.info(f"Experiment Directory: {exp_dir}")
        logger.info(f"Anchor-based strict training enabled. Rank: {rank}/{world_size}")

    try:
        set_seed(config.seed + rank)

        if is_main_process(rank):
            logger.info("Loading data with anchored split manifest...")
        train_loader, val_loader, test_loader = create_dataloaders(config, split_spec=split_manifest)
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
            find_unused_parameters=bool(getattr(config, "ddp_find_unused_parameters", False)),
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor_exp", type=str, required=True)
    parser.add_argument("--exp_root", type=str, default="experiments_robust")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--overrides", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lambda_sparse", type=float, default=None)
    parser.add_argument("--gumbel_temperature", type=float, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--e1", type=int, default=None)
    parser.add_argument("--e2", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    anchor_exp = os.path.abspath(args.anchor_exp)
    config, split_manifest, resolved_exp_dir = load_experiment_state(exp_dir=anchor_exp)
    if resolved_exp_dir is None:
        raise ValueError("Failed to resolve anchor experiment directory")
    if split_manifest is None:
        raise ValueError(f"Anchor experiment does not contain split_manifest.json: {resolved_exp_dir}")

    file_overrides = _load_override_payload(args.overrides)
    cli_overrides = _build_cli_overrides(args)
    apply_config_dict(config, file_overrides)
    apply_config_dict(config, cli_overrides)

    if not torch.cuda.is_available():
        raise RuntimeError("Strict DDP training requires CUDA GPUs")
    world_size = torch.cuda.device_count()
    if world_size < 1:
        raise RuntimeError("No visible GPUs found")

    exp_dir = _build_exp_dir(args.exp_root, args.exp_name, resolved_exp_dir)
    log_dir = os.path.join(exp_dir, "logs")
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    save_json(
        os.path.join(exp_dir, "anchor_info.json"),
        {
            "anchor_exp": resolved_exp_dir,
            "anchor_config_path": os.path.join(resolved_exp_dir, "config.json"),
            "anchor_split_manifest_path": os.path.join(resolved_exp_dir, "split_manifest.json"),
            "applied_file_overrides": file_overrides,
            "applied_cli_overrides": cli_overrides,
            "world_size": int(world_size),
        },
    )

    print("Preprocessing data in main process to update config dimensions...")
    processor = DataProcessor(config)
    processor.load_raw_data()
    processor.process()

    master_port = _pick_master_port()
    mp.spawn(
        main_worker,
        args=(world_size, master_port, config, split_manifest, exp_dir, log_dir, ckpt_dir),
        nprocs=world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
