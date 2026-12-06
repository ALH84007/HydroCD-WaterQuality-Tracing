"""
Joint finetuning trainer.

This trainer is intentionally isolated from the default two-stage Trainer so
the main pipeline remains unchanged.
"""
from __future__ import annotations

import copy
import time
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .trainer import Trainer


class JointFinetuneTrainer(Trainer):
    """Warm-start joint finetuning over the causal module and predictor."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history.setdefault("joint_train_loss", [])
        self.history.setdefault("joint_val_loss", [])
        self.history.setdefault("joint_val_pred", [])
        self.history.setdefault("joint_val_cross", [])
        self.history.setdefault("joint_val_acyclic", [])

    def _joint_mode(self, stage: str) -> bool:
        return stage in {"stage2", "joint"}

    def _configure_joint_requires_grad(self, train_feature_builder: bool) -> None:
        for name, p in self.raw_model.named_parameters():
            enable = False
            if name.startswith("predictor."):
                enable = True
            elif name.startswith("csl."):
                enable = True
            elif train_feature_builder:
                enable = True
            p.requires_grad = enable

    def _build_joint_optimizer(
        self,
        csl_lr_scale: float,
        predictor_lr_scale: float,
        backbone_lr_scale: float,
    ) -> None:
        base_lr = float(self.config.learning_rate)
        param_groups = []

        named_params = list(self.raw_model.named_parameters())
        csl_params = [p for name, p in named_params if name.startswith("csl.") and p.requires_grad]
        predictor_params = [p for name, p in named_params if name.startswith("predictor.") and p.requires_grad]
        backbone_params = [
            p
            for name, p in named_params
            if not name.startswith("csl.") and not name.startswith("predictor.") and p.requires_grad
        ]

        if csl_params:
            param_groups.append(
                {
                    "params": csl_params,
                    "lr": base_lr * float(csl_lr_scale),
                    "group_name": "csl",
                }
            )
        if predictor_params:
            param_groups.append(
                {
                    "params": predictor_params,
                    "lr": base_lr * float(predictor_lr_scale),
                    "group_name": "predictor",
                }
            )
        if backbone_params:
            param_groups.append(
                {
                    "params": backbone_params,
                    "lr": base_lr * float(backbone_lr_scale),
                    "group_name": "backbone",
                }
            )

        if not param_groups:
            raise ValueError("No trainable parameters found for joint finetuning")

        self.optimizer = AdamW(param_groups, lr=base_lr, weight_decay=self.config.weight_decay)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=max(1, self.config.early_stopping_patience // 4)
        )

    def _optimizer_group_summary(self) -> str:
        if self.optimizer is None:
            return "optimizer_groups=[]"
        parts = []
        for idx, group in enumerate(self.optimizer.param_groups):
            name = group.get("group_name", f"group{idx}")
            lr = float(group.get("lr", 0.0))
            count = sum(int(p.numel()) for p in group.get("params", []))
            parts.append(f"{name}:lr={lr:.3e}:params={count:,}")
        return "optimizer_groups=[" + ", ".join(parts) + "]"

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
        predictive_stage = self._joint_mode(stage)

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
                loss = self._compute_constrained_loss(losses) if stage in ("stage1", "joint") else losses["total"]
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
            if predictive_stage:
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
                if predictive_stage:
                    msg += f" pred={total_pred / n_batches:.6f}"
                self._log(msg)

        if n_batches == 0:
            return {"loss": float("inf"), "pred_loss": float("inf")}

        metrics = {"loss": total_loss / n_batches}
        if predictive_stage:
            metrics["pred_loss"] = total_pred / n_batches
        return metrics

    @torch.no_grad()
    def validate(self, stage: str) -> Dict[str, float]:
        self.model.eval()
        self._ensure_frozen_eval(stage)
        predictive_stage = self._joint_mode(stage)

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
                loss = self._compute_constrained_loss(losses) if stage in ("stage1", "joint") else losses["total"]

            total += loss.detach()
            if predictive_stage:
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
        if predictive_stage:
            out["pred_loss"] = float((pred / denom).item())
            out["crossing"] = float((cross / denom).item())
        return out

    def train_joint_finetune(
        self,
        n_epochs: Optional[int] = None,
        csl_lr_scale: float = 0.1,
        predictor_lr_scale: float = 1.0,
        backbone_lr_scale: float = 0.0,
        train_feature_builder: bool = False,
    ) -> None:
        n_epochs = int(n_epochs if n_epochs is not None else self.config.e2)

        self._configure_joint_requires_grad(train_feature_builder=train_feature_builder)
        self.best_val_loss = float("inf")
        self.best_model_state = None
        self.alpha = torch.zeros(1, device=self.device).squeeze()
        self.rho = torch.tensor(float(self.config.lagrangian_rho_init), device=self.device)
        self.prev_h = None

        self._build_joint_optimizer(
            csl_lr_scale=csl_lr_scale,
            predictor_lr_scale=predictor_lr_scale,
            backbone_lr_scale=backbone_lr_scale,
        )
        self._log_runtime_options()

        patience = max(1, int(self.config.early_stopping_patience))
        bad_epochs = 0
        self._log(
            f"Joint finetune started: epochs={n_epochs}, train_steps={len(self.train_loader)}, "
            f"val_steps={len(self.val_loader)}, train_feature_builder={bool(train_feature_builder)}"
        )
        self._log(f"[joint] {self._summarize_trainable_parameters()}")
        self._log(f"[joint] {self._optimizer_group_summary()}")

        for epoch in range(1, n_epochs + 1):
            tr = self.train_epoch(epoch, stage="joint")
            val = self.validate(stage="joint")

            val_loss = torch.tensor(val["loss"], device=self.device)
            val_loss_synced = self._sync_scalar(val_loss).item()

            if self._is_main():
                self.history["joint_train_loss"].append(float(tr["loss"]))
                self.history["joint_val_loss"].append(float(val_loss_synced))
                self.history["joint_val_pred"].append(float(val.get("pred_loss", float("nan"))))
                self.history["joint_val_cross"].append(float(val.get("crossing", 0.0)))
                self.history["joint_val_acyclic"].append(float(val.get("acyclic", float("nan"))))

            self.scheduler.step(val_loss)

            if val_loss_synced < self.best_val_loss:
                self.best_val_loss = float(val_loss_synced)
                self.best_model_state = copy.deepcopy(self.raw_model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

            h_val = torch.tensor(val["acyclic"], device=self.device)
            h_val = self._sync_scalar(h_val)
            self._update_lagrangian(h_val)

            self._log(
                f"[joint] epoch {epoch} done "
                f"train_loss={tr['loss']:.6f} val_loss={val_loss_synced:.6f} "
                f"val_pred={val.get('pred_loss', float('nan')):.6f} "
                f"val_cross={val.get('crossing', 0.0):.6f} "
                f"val_acyclic={val.get('acyclic', float('nan')):.6f} "
                f"bad_epochs={bad_epochs}/{patience}"
            )
            if bad_epochs >= patience:
                break

        if self.best_model_state is not None:
            self.raw_model.load_state_dict(self.best_model_state, strict=True)
        self._broadcast_model_params(src=0)
