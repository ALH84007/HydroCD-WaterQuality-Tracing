"""
Training Entry Point
"""
import os
import sys
import logging
import traceback
import time

# Add project root to path
# Use absolute path of current file to find project root
current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(current_file_path)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datetime import datetime, timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from wq_causal.config import AppConfig
from wq_causal.data.loader import create_dataloaders
from wq_causal.data.data_processor import DataProcessor
from wq_causal.models.hydrocd import HydroCDModel
from wq_causal.training.trainer import Trainer
from wq_causal.utils.experiment import get_processor, save_experiment_state, serialize_history, save_json
from wq_causal.utils.helpers import set_seed, get_logger

def setup_ddp(rank, world_size, master_port: int, config: AppConfig):
    """Initialize DDP"""
    os.environ['MASTER_ADDR'] = 'localhost'
    backend = config.ddp_backend or ('gloo' if sys.platform == 'win32' else 'nccl')
    
    os.environ['MASTER_PORT'] = str(master_port)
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
        except Exception as e:
            last_err = e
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

def main_worker(rank, world_size, timestamp, master_port, config, exp_dir, log_dir, ckpt_dir):
    """Worker process"""
    setup_ddp(rank, world_size, master_port, config)
    
    log_path = os.path.join(log_dir, f'training_rank{rank}.log')
    logger = get_logger(log_path=log_path)
    if not is_main_process(rank):
        for h in list(logger.handlers):
            if isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stdout:
                logger.removeHandler(h)
    
    if is_main_process(rank):
        logger.info(f"Experiment Directory: {exp_dir}")
        logger.info(f"Distributed training enabled. Rank: {rank}/{world_size}")
    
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
            velocity_matrix=vel_mat
        )
        
        # Explicitly set device for model
        device = torch.device(f'cuda:{rank}')
        model = model.to(device)
        
        # Ensure DDP uses the correct device_ids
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
            logger=logger
        )
        
        if is_main_process(rank):
            logger.info("\nStarting training...")
        
        trainer.train_stage1()
        dist.barrier()
        if is_main_process(rank):
            trainer.save_model(os.path.join(ckpt_dir, 'stage1_model.pth'))
        dist.barrier()
        
        trainer.train_stage2()
        dist.barrier()
        if is_main_process(rank):
            trainer.save_model(os.path.join(ckpt_dir, 'best_model.pth'))
            
            history_path = os.path.join(ckpt_dir, 'training_history.json')
            save_json(history_path, serialize_history(trainer.history))
            logger.info(f"Training history saved to {history_path}")
            logger.info("\nTraining completed successfully!")
        dist.barrier()
            
    except Exception as e:
        logger.error(f"Rank {rank}: An error occurred: {str(e)}")
        logger.error(traceback.format_exc())
        try:
            if is_main_process(rank) and 'trainer' in locals():
                trainer.save_model(os.path.join(ckpt_dir, 'emergency_save.pth'))
        except Exception:
            pass
        raise
    finally:
        cleanup_ddp()

def main():
    world_size = torch.cuda.device_count()
    if world_size < 1:
        print("Error: No GPU found.")
        return
        
    print(f"Found {world_size} GPUs. Starting distributed training...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    import socket
    if os.environ.get("MASTER_PORT"):
        master_port = int(os.environ["MASTER_PORT"])
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', 0))
            master_port = int(s.getsockname()[1])
        
    # Create directories before starting workers to avoid races or a stalled barrier after a failure.
    exp_dir = os.path.join('experiments', timestamp)
    log_dir = os.path.join(exp_dir, 'logs')
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Initialize and preprocess data in the main process so workers share consistent configuration dimensions.
    config = AppConfig()
    print("Preprocessing data in main process to update config dimensions...")
    processor = DataProcessor(config)
    processor.load_raw_data()
    processor.process() # Update configuration dimensions, including config.n, and write the cache.
    
    mp.spawn(
        main_worker,
        args=(world_size, timestamp, master_port, config, exp_dir, log_dir, ckpt_dir),
        nprocs=world_size,
        join=True
    )

if __name__ == '__main__':
    main()
