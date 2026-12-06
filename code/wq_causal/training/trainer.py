"""
Training Utilities
"""
from __future__ import annotations

import copy
import time
from contextlib import nullcontext
from dataclasses import asdict
from typing import Dict, Optional, Any

import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ..config import AppConfig
from .losses import HydroCDLoss
from ..utils.experiment import unwrap_dataset


class Trainer:
    def __init__(
        self,
        config: AppConfig,
        model: torch.nn.Module,
        train_loader,
        val_loader,
        test_loader=None,
        device: Optional[torch.device] = None,
        logger=None,
    ):
        self.config = config
        self.model = model
        self.raw_model = model.module if hasattr(model, "module") else model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device if device is not None else torch.device(config.device)
        self.logger = logger

        self.loss_fn = HydroCDLoss(config).to(self.device)
        self.optimizer = None
        self.scheduler = None

        self.history: Dict[str, list] = {
            "stage1_train_loss": [],
            "stage1_val_loss": [],
            "stage1_val_recon": [],
            "stage1_val_sparse": [],
            "stage1_val_acyclic": [],
            "stage2_train_loss": [],
            "stage2_val_loss": [],
            "stage2_val_pred": [],
            "stage2_val_cross": [],
        }

        self.best_val_loss = float("inf")
        self.best_model_state = None

        self.alpha = torch.zeros(1, device=self.device).squeeze()
        self.rho = torch.tensor(float(self.config.lagrangian_rho_init), device=self.device)
        self.prev_h = None
        self.non_blocking = bool(getattr(self.config, "pin_memory_non_blocking", True)) and bool(
            getattr(self.config, "pin_memory", False)
        )
        self.amp_enabled = False
        self.amp_dtype = torch.float16
        self.scaler = None
        self._runtime_options_logged = False
        self._configure_runtime_acceleration()

    def _log(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.info(msg)

    def _configure_runtime_acceleration(self) -> None:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            self.scaler = torch.cuda.amp.GradScaler(enabled=False)
            return

        self.amp_enabled, self.amp_dtype = self._resolve_amp_config()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled and self.amp_dtype == torch.float16)

        tf32_enabled = bool(getattr(self.config, "tf32_enabled", True))
        torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = tf32_enabled
        matmul_precision = str(getattr(self.config, "matmul_precision", "high")).lower()
        if hasattr(torch, "set_float32_matmul_precision") and matmul_precision in {"highest", "high", "medium"}:
            torch.set_float32_matmul_precision(matmul_precision)

    def _resolve_amp_config(self) -> tuple[bool, torch.dtype]:
        if not bool(getattr(self.config, "amp_enabled", True)):
            return False, torch.float16

        requested = str(getattr(self.config, "amp_dtype", "auto")).lower()
        if requested == "auto":
            if torch.cuda.is_bf16_supported():
                return True, torch.bfloat16
            return True, torch.float16
        if requested in {"bf16", "bfloat16"}:
            if torch.cuda.is_bf16_supported():
                return True, torch.bfloat16
            self._log("Requested bf16 AMP, but current GPU does not support bf16; falling back to fp16.")
            return True, torch.float16
        if requested in {"fp16", "float16", "half"}:
            return True, torch.float16
        self._log(f"Unknown amp_dtype={requested}; AMP disabled.")
        return False, torch.float16

    def _autocast_context(self):
        if not self.amp_enabled or self.device.type != "cuda":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _log_runtime_options(self) -> None:
        if self._runtime_options_logged:
            return
        amp_desc = "disabled"
        if self.amp_enabled:
            amp_desc = "bf16" if self.amp_dtype == torch.bfloat16 else "fp16"
        self._log(
            "Runtime acceleration: "
            f"amp={amp_desc}, "
            f"tf32={bool(getattr(self.config, 'tf32_enabled', True))}, "
            f"matmul_precision={getattr(self.config, 'matmul_precision', 'high')}, "
            f"non_blocking={self.non_blocking}"
        )
        self._runtime_options_logged = True

    def _should_log_train_progress(self, step: int, total_steps: int) -> bool:
        interval = max(1, int(getattr(self.config, "train_log_interval", 50)))
        return step == 1 or step == total_steps or (step % interval == 0)

    def _is_distributed(self) -> bool:
        return dist.is_available() and dist.is_initialized()

    def _is_main(self) -> bool:
        if not self._is_distributed():
            return True
        return dist.get_rank() == 0

    def _sync_scalar(self, x: torch.Tensor) -> torch.Tensor:
        if not self._is_distributed():
            return x
        x = x.detach().clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        x = x / float(dist.get_world_size())
        return x

    def _sync_flag_or(self, flag: torch.Tensor) -> torch.Tensor:
        if not self._is_distributed():
            return flag
        flag = flag.detach().clone()
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return flag

    def _broadcast_model_params(self, src: int = 0) -> None:
        if not self._is_distributed():
            return
        for p in self.raw_model.parameters():
            dist.broadcast(p.data, src=src)
        for b in self.raw_model.buffers():
            dist.broadcast(b.data, src=src)

    def _unwrap_dataset(self, loader) -> Any:
        return unwrap_dataset(loader)

    def _get_station_ids(self) -> Optional[list]:
        for loader in (self.test_loader, self.val_loader, self.train_loader):
            dataset = self._unwrap_dataset(loader)
            station_ids = getattr(dataset, "station_ids", None)
            if station_ids is not None:
                return list(station_ids)
        return None

    def _set_requires_grad(self, module: torch.nn.Module, requires_grad: bool) -> None:
        for p in module.parameters():
            p.requires_grad = requires_grad

    def _set_all_requires_grad(self, requires_grad: bool) -> None:
        for p in self.raw_model.parameters():
            p.requires_grad = requires_grad

    def _ensure_frozen_eval(self, stage: str) -> None:
        if stage == "stage1":
            if hasattr(self.raw_model, "predictor"):
                self.raw_model.predictor.eval()
        elif stage == "stage2":
            if hasattr(self.raw_model, "csl"):
                self.raw_model.csl.eval()

    def _build_optimizer(self) -> None:
        params = [p for p in self.raw_model.parameters() if p.requires_grad]
        self.optimizer = AdamW(params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=max(1, self.config.early_stopping_patience // 4)
        )

    def _summarize_trainable_parameters(self) -> str:
        trainable = [(name, p.numel()) for name, p in self.raw_model.named_parameters() if p.requires_grad]
        total_params = sum(n for _, n in trainable)
        if not trainable:
            return "trainable_params=0"
        names = ", ".join(name for name, _ in trainable)
        return f"trainable_params={total_params:,}; names=[{names}]"

    def _trainable_parameters(self):
        return [p for p in self.raw_model.parameters() if p.requires_grad]

    def _compute_constrained_loss(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = losses.get("acyclic", None)
        if h is None:
            return losses["total"]
        return losses["total"] + self.alpha * h + 0.5 * self.rho * (h * h)

    @torch.no_grad()
    def _update_lagrangian(self, current_h: torch.Tensor) -> None:
        current_h = current_h.detach()
        if not torch.isfinite(current_h):
            return
        self.alpha = (self.alpha + self.rho * current_h).detach()
        if self.prev_h is None:
            self.prev_h = float(current_h.item())
            return
        if float(current_h.item()) > float(self.config.lagrangian_gamma) * float(self.prev_h):
            self.rho = (self.rho * float(self.config.lagrangian_eta)).detach()
        self.prev_h = float(current_h.item())

    def train_epoch(self, epoch: int, stage: str) -> Dict[str, float]:
        self.model.train()
        self._ensure_frozen_eval(stage)

        if self.optimizer is None:
            self._build_optimizer()

        if hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
            try:
                self.train_loader.sampler.set_epoch(epoch)
            except Exception:
                pass

        total_loss = 0.0
        total_pred = 0.0
        n_batches = 0

        accum_steps = max(1, int(getattr(self.config, "accumulation_steps", 1)))
        total_steps = len(self.train_loader)
        epoch_start_time = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader):
            batch = {
                k: (v.to(self.device, non_blocking=self.non_blocking) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            with self._autocast_context():
                outputs = self.model(batch, stage=stage)
                losses = self.loss_fn(outputs, batch, stage=stage)
                loss = self._compute_constrained_loss(losses) if stage == "stage1" else losses["total"]
            loss_scaled = loss / float(accum_steps)

            bad = torch.logical_not(torch.isfinite(loss.detach())).to(device=self.device, dtype=torch.int)
            bad = self._sync_flag_or(bad)
            if int(bad.item()) == 1:
                if self._is_distributed():
                    dist.barrier()
                    dist.destroy_process_group()
                raise ValueError("NaN/Inf loss detected")

            should_step = ((step + 1) % accum_steps == 0) or ((step + 1) == total_steps)
            if self._is_distributed() and hasattr(self.model, "no_sync") and not should_step:
                with self.model.no_sync():
                    if self.scaler is not None and self.scaler.is_enabled():
                        self.scaler.scale(loss_scaled).backward()
                    else:
                        loss_scaled.backward()
            else:
                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

            if should_step:
                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self._trainable_parameters(), max_norm=1.0)
                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach().item())
            if stage == "stage2":
                total_pred += float(losses["prediction"].detach().item())
            n_batches += 1

            if self._is_main() and self._should_log_train_progress(step + 1, total_steps):
                elapsed = time.perf_counter() - epoch_start_time
                avg_step_time = elapsed / max(1, step + 1)
                eta_seconds = avg_step_time * max(0, total_steps - (step + 1))
                lr = float(self.optimizer.param_groups[0]["lr"])
                msg = (
                    f"[{stage}] epoch {epoch} step {step + 1}/{total_steps} "
                    f"loss={total_loss / n_batches:.6f} "
                    f"lr={lr:.6e} "
                    f"elapsed={elapsed / 60.0:.2f}m eta={eta_seconds / 60.0:.2f}m"
                )
                if stage == "stage2":
                    msg += f" pred={total_pred / n_batches:.6f}"
                self._log(msg)

        if n_batches == 0:
            return {"loss": float("inf"), "pred_loss": float("inf")}

        metrics = {"loss": total_loss / n_batches}
        if stage == "stage2":
            metrics["pred_loss"] = total_pred / n_batches
        return metrics

    @torch.no_grad()
    def validate(self, stage: str) -> Dict[str, float]:
        self.model.eval()
        self._ensure_frozen_eval(stage)

        total = torch.zeros(1, device=self.device).squeeze()
        pred = torch.zeros(1, device=self.device).squeeze()
        cross = torch.zeros(1, device=self.device).squeeze()
        recon = torch.zeros(1, device=self.device).squeeze()
        sparse = torch.zeros(1, device=self.device).squeeze()
        acyclic = torch.zeros(1, device=self.device).squeeze()
        n_batches = torch.zeros(1, device=self.device).squeeze()

        for batch in self.val_loader:
            batch = {
                k: (v.to(self.device, non_blocking=self.non_blocking) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            with self._autocast_context():
                outputs = self.model(batch, stage=stage)
                losses = self.loss_fn(outputs, batch, stage=stage)
                loss = self._compute_constrained_loss(losses) if stage == "stage1" else losses["total"]

            total += loss.detach()
            if stage == "stage2":
                pred += losses["prediction"].detach()
                cross += losses.get("crossing", torch.zeros(1, device=self.device).squeeze()).detach()
            recon += losses.get("reconstruction", torch.zeros(1, device=self.device).squeeze()).detach()
            sparse += losses.get("sparse", torch.zeros(1, device=self.device).squeeze()).detach()
            acyclic += losses.get("acyclic", torch.zeros(1, device=self.device).squeeze()).detach()
            n_batches += 1.0

        if self._is_distributed():
            for x in (total, pred, cross, recon, sparse, acyclic, n_batches):
                dist.all_reduce(x, op=dist.ReduceOp.SUM)

        denom = float(max(1.0, n_batches.item()))
        out = {
            "loss": float((total / denom).item()),
            "recon": float((recon / denom).item()),
            "sparse": float((sparse / denom).item()),
            "acyclic": float((acyclic / denom).item()),
        }
        if stage == "stage2":
            out["pred_loss"] = float((pred / denom).item())
            out["crossing"] = float((cross / denom).item())
        return out

    def train_stage1(self, n_epochs: Optional[int] = None) -> None:
        n_epochs = int(n_epochs if n_epochs is not None else self.config.e1)

        self._set_all_requires_grad(True)
        if hasattr(self.raw_model, "predictor"):
            self._set_requires_grad(self.raw_model.predictor, False)
        if hasattr(self.raw_model, "csl"):
            self._set_requires_grad(self.raw_model.csl, True)

        self.best_val_loss = float("inf")
        self.best_model_state = None
        self.alpha = torch.zeros(1, device=self.device).squeeze()
        self.rho = torch.tensor(float(self.config.lagrangian_rho_init), device=self.device)
        self.prev_h = None

        self._build_optimizer()
        self._log_runtime_options()
        self._log(f"Stage 1 started: epochs={n_epochs}, train_steps={len(self.train_loader)}, val_steps={len(self.val_loader)}")
        self._log(f"[stage1] {self._summarize_trainable_parameters()}")

        for epoch in range(1, n_epochs + 1):
            tr = self.train_epoch(epoch, stage="stage1")
            val = self.validate(stage="stage1")

            val_loss = torch.tensor(val["loss"], device=self.device)
            val_loss_synced = self._sync_scalar(val_loss).item()

            if self._is_main():
                self.history["stage1_train_loss"].append(float(tr["loss"]))
                self.history["stage1_val_loss"].append(float(val_loss_synced))
                self.history["stage1_val_recon"].append(float(val["recon"]))
                self.history["stage1_val_sparse"].append(float(val["sparse"]))
                self.history["stage1_val_acyclic"].append(float(val["acyclic"]))

            self.scheduler.step(val_loss)

            if val_loss_synced < self.best_val_loss:
                self.best_val_loss = float(val_loss_synced)
                self.best_model_state = copy.deepcopy(self.raw_model.state_dict())

            h_val = torch.tensor(val["acyclic"], device=self.device)
            h_val = self._sync_scalar(h_val)
            self._update_lagrangian(h_val)

            self._log(
                f"[stage1] epoch {epoch} done "
                f"train_loss={tr['loss']:.6f} val_loss={val_loss_synced:.6f} "
                f"val_recon={val['recon']:.6f} val_sparse={val['sparse']:.6f} "
                f"val_acyclic={val['acyclic']:.6f}"
            )

            if bool(getattr(self.config, "stage1_stop_on_acyclic", False)) and float(h_val.item()) <= float(self.config.lagrangian_h_tol):
                break

        if self.best_model_state is not None:
            self.raw_model.load_state_dict(self.best_model_state, strict=True)
        self._broadcast_model_params(src=0)

    def train_stage2(self, n_epochs: Optional[int] = None) -> None:
        n_epochs = int(n_epochs if n_epochs is not None else self.config.e2)

        self._set_all_requires_grad(False)
        if hasattr(self.raw_model, "csl"):
            self._set_requires_grad(self.raw_model.csl, False)
        if hasattr(self.raw_model, "predictor"):
            self._set_requires_grad(self.raw_model.predictor, True)

        self.best_val_loss = float("inf")
        self.best_model_state = None

        self._build_optimizer()
        self._log_runtime_options()

        patience = max(1, int(self.config.early_stopping_patience))
        bad_epochs = 0
        self._log(f"Stage 2 started: epochs={n_epochs}, train_steps={len(self.train_loader)}, val_steps={len(self.val_loader)}")
        self._log(f"[stage2] {self._summarize_trainable_parameters()}")

        for epoch in range(1, n_epochs + 1):
            tr = self.train_epoch(epoch, stage="stage2")
            val = self.validate(stage="stage2")

            val_loss = torch.tensor(val["loss"], device=self.device)
            val_loss_synced = self._sync_scalar(val_loss).item()

            if self._is_main():
                self.history["stage2_train_loss"].append(float(tr["loss"]))
                self.history["stage2_val_loss"].append(float(val_loss_synced))
                self.history["stage2_val_pred"].append(float(val.get("pred_loss", float("nan"))))
                self.history["stage2_val_cross"].append(float(val.get("crossing", 0.0)))

            self.scheduler.step(val_loss)

            if val_loss_synced < self.best_val_loss:
                self.best_val_loss = float(val_loss_synced)
                self.best_model_state = copy.deepcopy(self.raw_model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
            self._log(
                f"[stage2] epoch {epoch} done "
                f"train_loss={tr['loss']:.6f} val_loss={val_loss_synced:.6f} "
                f"val_pred={val.get('pred_loss', float('nan')):.6f} "
                f"val_cross={val.get('crossing', 0.0):.6f} "
                f"bad_epochs={bad_epochs}/{patience}"
            )
            if bad_epochs >= patience:
                break

        if self.best_model_state is not None:
            self.raw_model.load_state_dict(self.best_model_state, strict=True)
        self._broadcast_model_params(src=0)

    def save_model(self, path: str) -> None:
        payload = {
            "model_state": self.raw_model.state_dict(),
            "config": asdict(self.config),
            "history": self.history,
            "best_val_loss": float(self.best_val_loss),
        }
        station_ids = self._get_station_ids()
        if station_ids is not None:
            payload["station_ids"] = station_ids
        torch.save(payload, path)

    def load_model(self, path: str, strict: bool = True) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.raw_model.load_state_dict(ckpt["model_state"], strict=strict)
        if "history" in ckpt and isinstance(ckpt["history"], dict):
            self.history = ckpt["history"]
        if "best_val_loss" in ckpt:
            self.best_val_loss = float(ckpt["best_val_loss"])
        self._broadcast_model_params(src=0)

    def load_model_ddp(self, path: str, strict: bool = True) -> None:
        if not self._is_distributed():
            self.load_model(path, strict=strict)
            return
        rank = dist.get_rank()
        if rank == 0:
            ckpt = torch.load(path, map_location=self.device)
            self.raw_model.load_state_dict(ckpt["model_state"], strict=strict)
        dist.barrier()
        self._broadcast_model_params(src=0)
