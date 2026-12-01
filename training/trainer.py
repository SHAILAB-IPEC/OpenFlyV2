# Copyright 2025 EO-Robotics Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import time

import torch
import torch.nn as nn
from torch.utils.data import IterableDataset
from transformers import Trainer
from transformers.trainer import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    is_sagemaker_mp_enabled,
    nested_gather,
    logger,
)
from transformers.trainer_utils import SaveStrategy

from data.samplers import TypeAwareDistributedSampler


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


class TorchProfilerCallback(TrainerCallback):
    def __init__(self):
        self.profiler = None
        self.trace_dir = None
        self.enabled = _env_flag("OPENFLY_TORCH_PROFILER")

    @staticmethod
    def _rank_enabled(rank: int) -> bool:
        ranks = os.environ.get("OPENFLY_TORCH_PROFILER_RANKS", "0").strip().lower()
        if ranks in {"all", "*", "-1"}:
            return True
        try:
            return rank in {int(x.strip()) for x in ranks.split(",") if x.strip()}
        except ValueError:
            logger.warning("Invalid OPENFLY_TORCH_PROFILER_RANKS=%s; profiling rank 0 only.", ranks)
            return rank == 0

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not self.enabled or not self._rank_enabled(args.process_index):
            return control

        wait = int(os.environ.get("OPENFLY_TORCH_PROFILER_WAIT", "1"))
        warmup = int(os.environ.get("OPENFLY_TORCH_PROFILER_WARMUP", "1"))
        active = int(os.environ.get("OPENFLY_TORCH_PROFILER_ACTIVE", "3"))
        repeat = int(os.environ.get("OPENFLY_TORCH_PROFILER_REPEAT", "1"))
        base_dir = os.environ.get("OPENFLY_TORCH_PROFILER_DIR", os.path.join(args.output_dir, "torch_profiler"))
        self.trace_dir = os.path.join(base_dir, f"rank{args.process_index}")
        os.makedirs(self.trace_dir, exist_ok=True)

        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        self.profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(self.trace_dir),
            record_shapes=_env_flag("OPENFLY_TORCH_PROFILER_RECORD_SHAPES", "1"),
            profile_memory=_env_flag("OPENFLY_TORCH_PROFILER_MEMORY", "1"),
            with_stack=_env_flag("OPENFLY_TORCH_PROFILER_WITH_STACK", "0"),
        )
        self.profiler.__enter__()
        logger.warning(
            "Torch profiler enabled on rank=%s; trace_dir=%s wait=%s warmup=%s active=%s repeat=%s",
            args.process_index,
            self.trace_dir,
            wait,
            warmup,
            active,
            repeat,
        )
        return control

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self.profiler is not None:
            self.profiler.step()
        return control

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self.profiler is None:
            return control
        profiler = self.profiler
        self.profiler = None
        try:
            profiler.__exit__(None, None, None)
            sort_by = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
            summary = profiler.key_averages().table(sort_by=sort_by, row_limit=50)
            summary_path = os.path.join(self.trace_dir, "profile_summary.txt")
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(summary)
                f.write("\n")
            logger.warning("Torch profiler summary written to %s\n%s", summary_path, summary)
        finally:
            self.profiler = None
        return control


class MetaLossesTrainerState(TrainerCallback):
    def __init__(self, meta_losses: list[str]):
        self.meta_losses = meta_losses

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        control.meta_losses = {k: torch.tensor(0.0).to(args.device) for k in self.meta_losses}
        return control


class AeroBrainTrainer(Trainer):
    """Custom Trainer for the AeroBrain model.
    This class extends the Trainer class from the transformers library to provide
    additional functionality specific to the AeroBrain model.
    It includes methods for creating an optimizer with different learning rates for
    different parts of the model, and for handling mixed precision training.
    Args:
        processor (Processor): The processor to use for data processing.
        *args: Additional positional arguments.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 模型即使没有 text labels 也能返回 loss（fm_loss 等），
        # 强制让 Trainer 的 prediction_step 走 loss 计算路径
        self.can_return_loss = True
        self.label_names = []

        meta_losses = ["ar_loss", "fm_loss", "prior_nll", "fm_loss_xyz", "fm_loss_stop"]
        self.add_callback(MetaLossesTrainerState(meta_losses))
        if _env_flag("OPENFLY_TORCH_PROFILER"):
            self.add_callback(TorchProfilerCallback())

    def _log_batch_type(self, inputs):

        rank = 0
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        has_actions = "actions" in inputs and inputs["actions"] is not None
        has_states = "states" in inputs and inputs["states"] is not None
        has_labels = "labels" in inputs and inputs["labels"] is not None
        action_is_pad = inputs.get("action_is_pad")
        all_action_pad = None
        if isinstance(action_is_pad, torch.Tensor):
            all_action_pad = bool(action_is_pad.all().item())
        logger.warning(
            "batch-type rank=%s step=%s actions=%s states=%s labels=%s all_action_pad=%s",
            rank,
            self.state.global_step,
            has_actions,
            has_states,
            has_labels,
            all_action_pad,
        )

    def training_step(self, model, inputs, num_items_in_batch=None):
        # self._log_batch_type(inputs)

        # ---- 瓶颈诊断计时 ----
        # if not hasattr(self, "_diag_step_start"):
        #     self._diag_step_start = time.perf_counter()
        #     self._diag_data_time = 0.0
        #     self._diag_compute_time = 0.0
        #     self._diag_count = 0

        # now = time.perf_counter()
        # data_time = now - self._diag_step_start  # 从上一步结束到本步开始 = 数据加载时间

        # compute_start = time.perf_counter()
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        if os.environ.get("OPENFLY_DEBUG_NAN_GRAD", "").lower() in {"1", "true", "yes"}:
            unwrapped = self.accelerator.unwrap_model(model)
            bad_grad_message = None
            for name, param in unwrapped.named_parameters():
                if param.grad is None:
                    continue
                grad = param.grad
                if not torch.isfinite(grad).all():
                    finite = torch.isfinite(grad)
                    bad_grad_message = (
                        "non-finite gradient at step=%s param=%s shape=%s finite=%s/%s "
                        "grad_min=%s grad_max=%s"
                    ) % (
                        self.state.global_step,
                        name,
                        tuple(grad.shape),
                        int(finite.sum().item()),
                        grad.numel(),
                        torch.nan_to_num(grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).min().item(),
                        torch.nan_to_num(grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).max().item(),
                    )
                    logger.warning(bad_grad_message)
                    if os.environ.get("OPENFLY_ABORT_ON_NAN_GRAD", "").lower() in {"1", "true", "yes"}:
                        raise RuntimeError(bad_grad_message)
                    break
        # torch.cuda.synchronize()
        # compute_time = time.perf_counter() - compute_start

        # self._diag_data_time += data_time
        # self._diag_compute_time += compute_time
        # self._diag_count += 1

        # 每 50 步打印一次汇总
        # if self._diag_count % 50 == 0:
        #     rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        #     avg_data = self._diag_data_time / self._diag_count
        #     avg_compute = self._diag_compute_time / self._diag_count
        #     total = avg_data + avg_compute
        #     logger.warning(
        #         "[DIAG] rank=%d step=%d | avg_data=%.3fs (%.0f%%) | avg_compute=%.3fs (%.0f%%) | total=%.3fs",
        #         rank, self.state.global_step,
        #         avg_data, avg_data / total * 100 if total > 0 else 0,
        #         avg_compute, avg_compute / total * 100 if total > 0 else 0,
        #         total,
        #     )
        #     self._diag_data_time = 0.0
        #     self._diag_compute_time = 0.0
        #     self._diag_count = 0

        # self._diag_step_start = time.perf_counter()
        return loss

    def create_optimizer(self):
        """
        Setup the optimizer.
        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if getattr(self.args, "training_objective", "legacy") != "legacy":
            if self.optimizer is None:
                decay = set(self.get_decay_parameter_names(self.model))
                groups = []
                # The last two only contribute under full_joint; every other stage
                # leaves the prefix frozen, so they produce no groups there.
                for prefix, lr in (("motion_prior.", self.args.prior_lr),
                                   ("qwen3_5_with_expert.expert.", self.args.expert_lr),
                                   ("qwen3_5_with_expert.vlm_backbone.", getattr(self.args, "vlm_lr", 5e-5)),
                                   ("mam_memory_encoder.", getattr(self.args, "vlm_lr", 5e-5))):
                    for with_decay in (True, False):
                        params = [p for n, p in self.model.named_parameters()
                                  if p.requires_grad and n.startswith(prefix) and (n in decay) == with_decay]
                        if params:
                            groups.append(dict(params=params, lr=lr, weight_decay=self.args.weight_decay if with_decay else 0.))
                actual = [id(p) for group in groups for p in group['params']]
                expected = {id(p) for p in self.model.parameters() if p.requires_grad}
                if len(actual) != len(set(actual)) or set(actual) != expected or not actual:
                    raise ValueError("Stage optimizer groups do not exactly cover trainable parameters")
                self.optimizer = torch.optim.AdamW(groups, betas=(self.args.adam_beta1, self.args.adam_beta2),
                                                   eps=self.args.adam_epsilon)
            return self.optimizer
        if is_sagemaker_mp_enabled() or (self.args.vision_lr is None and self.args.merger_lr is None):
            return super().create_optimizer()

        opt_model = self.model
        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(opt_model)
            visual_parameters, merger_parameters = [], []

            if self.args.vision_lr is not None:
                visual_parameters = [
                    name
                    for name, _ in opt_model.named_parameters()
                    if "visual" in name and "merger" not in name
                ]
            if self.args.merger_lr is not None:
                merger_parameters = [name for name, _ in opt_model.named_parameters() if "merger" in name]

            special_lr_parameters = merger_parameters + visual_parameters

            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (n in decay_parameters and n not in special_lr_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (n not in decay_parameters and n not in special_lr_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]

            if visual_parameters:
                optimizer_grouped_parameters.extend(
                    [
                        {
                            "params": [
                                p
                                for n, p in opt_model.named_parameters()
                                if (n in decay_parameters and n in visual_parameters and p.requires_grad)
                            ],
                            "weight_decay": self.args.weight_decay,
                            "lr": self.args.vision_lr,
                        },
                        {
                            "params": [
                                p
                                for n, p in opt_model.named_parameters()
                                if (n not in decay_parameters and n in visual_parameters and p.requires_grad)
                            ],
                            "weight_decay": 0.0,
                            "lr": self.args.vision_lr,
                        },
                    ]
                )

            if merger_parameters:
                optimizer_grouped_parameters.extend(
                    [
                        {
                            "params": [
                                p
                                for n, p in opt_model.named_parameters()
                                if (n in decay_parameters and n in merger_parameters and p.requires_grad)
                            ],
                            "weight_decay": self.args.weight_decay,
                            "lr": self.args.merger_lr,
                        },
                        {
                            "params": [
                                p
                                for n, p in opt_model.named_parameters()
                                if (n not in decay_parameters and n in merger_parameters and p.requires_grad)
                            ],
                            "weight_decay": 0.0,
                            "lr": self.args.merger_lr,
                        },
                    ]
                )

            if self.optimizer_cls_and_kwargs is not None:
                optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
            else:
                optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            # Overwrite `params` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for GaLore optimizer.
            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")

            # Overwrite `model` in case it's created by `get_optimizer_cls_and_kwargs`
            # e.g. for LOMO optimizer.
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")

            # For layer-wise dummy optimizers we overwrite optimizer_grouped_parameters with `optimizer_dict`
            # to avoid arguments conflicts.
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped / 2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped / 2**20}M params")

        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not hasattr(self.control, "meta_losses"):
            return super().compute_loss(model, inputs, return_outputs=return_outputs)

        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)

        if not isinstance(outputs, dict):
            raise ValueError(
                "The model output should be a dictionary or ModelOutput and not a tuple or list."
            )

        if model.training:
            # 训练：累加到 control.meta_losses（按 gradient_accumulation_steps 均摊）
            for k, v in outputs.items():
                if k in self.control.meta_losses and v is not None:
                    self.control.meta_losses[k] += v.detach().mean() / self.args.gradient_accumulation_steps
        else:
            # 验证：收集每个 batch 的分项 loss
            for k in self.control.meta_losses:
                v = outputs.get(k) if isinstance(outputs, dict) else getattr(outputs, k, None)
                if v is not None:
                    self._eval_meta_losses.setdefault(k, []).append(v.detach().mean().item())

        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        self._eval_meta_losses = {}
        metrics = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
        # 将分项 eval loss 均值追加到 metrics 并补充日志
        extra = {}
        for k, vals in self._eval_meta_losses.items():
            if vals:
                extra[f"{metric_key_prefix}_{k}"] = sum(vals) / len(vals)
        if extra:
            metrics.update(extra)
            self.log(extra)
        self._eval_meta_losses = {}
        return metrics

    def _get_train_sampler(self, train_dataset=None):
        if train_dataset is None:
            train_dataset = self.train_dataset
        if train_dataset is None:
            return None
        if not getattr(self.args, "sync_batch_type_across_ranks", False):
            return super()._get_train_sampler()
        if isinstance(train_dataset, IterableDataset):
            return super()._get_train_sampler()

        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        return TypeAwareDistributedSampler(
            train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            shuffle=True,
            seed=seed,
            drop_last=self.args.dataloader_drop_last,
        )

    def _maybe_log_save_evaluate(
        self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time, learning_rate=None
    ):
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
            # if is_torch_xla_available():
            #     xm.mark_step()
            logs: dict[str, float] = {}

            # all_gather + mean() to get average loss over all processes
            tr_loss_scalar = nested_gather(tr_loss, self.args.parallel_mode).mean().item()

            # reset tr_loss to zero
            tr_loss -= tr_loss

            logs["loss"] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            if grad_norm is not None:
                logs["grad_norm"] = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            if learning_rate is not None:
                logs["learning_rate"] = learning_rate
            else:
                logs["learning_rate"] = self._get_learning_rate()

            if hasattr(self.control, "meta_losses"):
                for k, v in self.control.meta_losses.items():
                    logs[k] = nested_gather(v, self.args.parallel_mode).mean().item()
                    self.control.meta_losses[k] -= self.control.meta_losses[k]
                    logs[k] = round(logs[k] / (self.state.global_step - self._globalstep_last_logged), 4)

            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()

            self.log(logs, start_time)

        metrics = None
        if self.control.should_evaluate:
            metrics = self._evaluate(trial, ignore_keys_for_eval)
            is_new_best_metric = self._determine_best_metric(metrics=metrics, trial=trial)

            if self.args.save_strategy == SaveStrategy.BEST:
                self.control.should_save = is_new_best_metric

        if self.control.should_save:
            self._save_checkpoint(model, trial)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)
