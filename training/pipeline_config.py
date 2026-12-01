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

import warnings
from dataclasses import dataclass, field

from lerobot.configs.types import NormalizationMode
from transformers import TrainingArguments


@dataclass
class TrainPipelineConfig(TrainingArguments):
    """Qwen3.5 vision parameters"""

    # Record training metrics by default. WANDB_MODE may be set to offline
    # on cluster workers to keep a durable run without requiring network access.
    report_to: str = field(default="wandb")

    image_min_pixels: int | None = field(default=64 * 28 * 28)
    image_max_pixels: int | None = field(default=128 * 28 * 28)
    video_min_pixels: int | None = field(default=64 * 28 * 28)
    video_max_pixels: int | None = field(default=128 * 28 * 28)
    image_resized_width: int = field(default=None)
    image_resized_height: int = field(default=None)
    video_resized_width: int = field(default=None)
    video_resized_height: int = field(default=None)
    fps: float = 1.0

    """dataset parameters"""
    data_path: str = field(default=None, metadata={"help": "Path to training data or yaml config."})
    train_mm_only: bool = False
    train_lerobot_only: bool = True
    lerobot_data_video_backend: str | None = "torchcodec"
    state_mode: NormalizationMode | None = NormalizationMode.MIN_MAX
    pack_dataset: bool = False
    max_packed_length: int = field(default=768, metadata={"help": "Maximum sequence length."})
    mini_action_set_length: int = field(
        default=256, metadata={"help": "Maximum length of mini action set data in dataset packing."}
    )
    reset_sample_rate: bool = False

    """ model parameters """
    model_name_or_path: str | None = field(default=None)
    vlm_name_or_path: str | None = field(default=None)
    processor_name_or_path: str | None = field(default=None)
    chat_template: str | None = field(default=None)
    chunk_size: int | None = 10
    history_size: int | None = 0
    history_sampling: str = "memory_curve"
    include_history_actions: bool = False
    token_merge: bool = False
    share_linear_attention_state: bool = field(
        default=True,
        metadata={
            "help": (
                "Initialize each Expert Gated DeltaNet layer from the corresponding "
                "VLM prefix recurrent state."
            )
        },
    )
    max_action_dim: int | None = 3
    use_msp: bool = False
    training_objective: str = "legacy"
    prior_lr: float = 1e-4
    expert_lr: float = 1e-5
    prior_loss_weight: float = 0.1
    # Relative weight of the stop channel in the flow-matching loss. 1.0 is an
    # exact no-op; raise it when whitening tilts the pooled loss toward xyz.
    fm_stop_weight: float = 1.0
    # full_joint only: learning rate for the unfrozen VLM/vision/MAM prefix.
    vlm_lr: float = 5e-5
    motion_prior_path: str | None = field(default=None, metadata={"help": "V5 template motion prior JSON; embedded in checkpoint. Required for new priors."})
    motion_prediction_head_path: str | None = field(default=None, metadata={"help": "Pretrained token+state regression head directory, for new template-prior conversion only."})
    # ── Motion-Adaptive Memory (MAM) — Phase 1 ────────────────────────────
    # Enables a per-step dense history path: each training sample carries the
    # past `mam_history_steps` (action, image) pairs so the model can build
    # saliency-driven, chunk-aware memory tokens at the VLM prefix.
    use_mam_memory: bool = False
    mam_history_steps: int = 48                # K * chunk_size, e.g. 4 chunks × 12 steps
    mam_tau_percentile: float = 80.0           # saliency τ percentile (over non-zero steps)
    # INERT: kept for checkpoint/back-compat only. Event detection is action-only
    # on both the dataset side (`detect_events_single` takes no visual term) and
    # the model side (`select_events` passes pooled_visual=None, lambda_visual=0).
    # Changing this value has no effect anywhere; not exposed by train.sh.
    mam_lambda_visual: float = 1.0
    mam_nms_gap: int = -1                      # -1 => auto = chunk_size // 2
    mam_m_max: int = 16                        # event cap per window
    mam_tokens_per_event: int = 2              # M memory tokens per detected event
    mam_prompt_text: str = "Recent flight memory:"  # textual framing prepended before MAM tokens
    mam_chunk_boundary_mode: str = "first_only"     # all / first_only / none
    # Event segmentation rule. "window" (default) keeps the legacy
    # percentile+NMS behaviour so existing checkpoints reproduce exactly.
    # "causal" switches to append-only detection: absolute thresholds, each
    # step decided once, committed events never re-partitioned.
    mam_event_mode: str = "window"                 # window / causal
    mam_tau_action: float = 0.25                   # causal: absolute ||a_i - a_{i-1}|| threshold
    mam_max_seg_steps: int = 40                    # causal: force an event after this many steps
    mam_min_gap: int = 4                           # causal: refractory period after an event
    # causal: always end the last segment at the newest step, so the most recent
    # motion is never outside every segment. Without it 41% of replans leave a
    # full chunk of recent motion invisible to MAM. The extra anchor it needs is
    # frame t-1, which `dual_anchor_sampling` already pins as the last history
    # frame, so the main VLM prefix encodes it in the same forward -- net new
    # vision-tower work is 0.39 frames/replan either way.
    mam_live_tail: bool = True
    # ── Real-Time-Chunking train-time action-prefix conditioning ──────────
    # Freeze the first `d` clean actions of the chunk as a committed prefix
    # (simulating inference delay) and supervise only the tail, so the model
    # learns to continue smoothly from an already-committed prefix. At deploy
    # time this removes RTC's inference-time guidance/gradient entirely.
    use_action_prefix_conditioning: bool = False
    action_prefix_max_len: int = 0                  # d_max; 0 => auto = chunk_size // 2 when enabled
    action_prefix_p_zero: float = 0.5              # prob a sample uses d=0 (keeps the vanilla path)
    action_prefix_noise_std: float = 0.0           # std of noise added to the frozen prefix (exposure-bias robustness)
    auto_resume: bool = True

    """ training parameters """
    ddp_find_unused_parameters: bool = False
    sync_batch_type_across_ranks: bool = field(
        default=True,
        metadata={"help": "Ensure each step uses a single data type across all ranks."},
    )
    cache_dir: str | None = field(default=None)
    optim: str = field(default="adamw_torch")
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    freeze_vision_tower: bool = field(default=True)
    freeze_llm: bool = field(default=True)
    freeze_lm_head: bool = field(default=True)
    freeze_merger: bool = field(default=False)
    freeze_expert: bool = field(default=True)
    freeze_mam: bool = field(default=False, metadata={"help": "Freeze MAM weights independently of the VLM during joint training."})
    attn_implementation: str = field(default="sdpa")  # sdpa, flash_attention_2, flash_attention_3

    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"

    vision_lr: float | None = None
    merger_lr: float | None = None
    lora_namespan_exclude: str = field(
        default=None, metadata={"help": "List of namespan to exclude for LoRA"}
    )
    num_lora_modules: int = -1

    """experiment parameters"""
    output_base: str = field(default="outputs", metadata={"help": "Base directory for output."})

    def __post_init__(self):
        super().__post_init__()
        if self.training_objective not in ("legacy", "prior_warmup", "expert_adapt", "flow_joint", "full_joint"):
            raise ValueError("Unknown training_objective")
        if self.training_objective != "legacy":
            if self.gradient_checkpointing or self.lora_enable or self.pack_dataset or self.use_action_prefix_conditioning:
                raise ValueError("Frozen-prefix stages require unpacked data, no LoRA/APC/gradient checkpointing")
            # Navigation-only was a first-version simplification. It is actively
            # harmful for full_joint: the base checkpoint is jointly trained on
            # VQA+VLN, and fine-tuning the unfrozen VLM on navigation alone is a
            # catastrophic-forgetting setup. The frozen stages keep the
            # restriction, where VQA batches would only produce a dummy loss.
            if self.training_objective != "full_joint" and not self.train_lerobot_only:
                raise ValueError("Only full_joint may mix VQA batches; the frozen stages need navigation-only data")
            # full_joint deliberately trains the prefix, so it is the one stage
            # exempt from the freeze requirement; it still reuses the prefix-first
            # forward, just with gradients enabled.
            if self.training_objective != "full_joint" and (
                    not self.freeze_llm or not self.freeze_vision_tower or not self.freeze_lm_head):
                raise ValueError("Frozen-prefix stages require frozen VLM/vision/LM head")
            if self.training_objective == "full_joint" and self.freeze_llm and self.freeze_vision_tower:
                raise ValueError("full_joint requires unfreezing the VLM and/or the vision tower")
            if self.prior_lr <= 0 or self.expert_lr <= 0 or self.prior_loss_weight <= 0:
                raise ValueError("Stage learning rates/loss weight must be positive")
            if self.training_objective == "full_joint" and self.vlm_lr <= 0:
                raise ValueError("full_joint requires a positive vlm_lr")
            if self.fm_stop_weight <= 0:
                raise ValueError("fm_stop_weight must be positive")
        elif self.fm_stop_weight != 1.0:
            raise ValueError("fm_stop_weight only applies to the frozen-prefix objectives")

        """check validity"""
        if self.train_lerobot_only and self.train_mm_only:
            self.train_mm_only = False
            warnings.warn("`train_mm_only` is set to False when `train_lerobot_only` is True.", stacklevel=2)

        if self.history_sampling not in {"memory_curve", "recent", "random"}:
            raise ValueError(
                "`history_sampling` must be one of 'memory_curve', 'recent', or 'random', "
                f"got {self.history_sampling!r}."
            )

        if self.lora_enable and not self.freeze_llm:
            self.freeze_llm = True
            warnings.warn("`freeze_llm` is set to True when `lora_enable`.", stacklevel=2)

        if not self.lora_enable:
            self.vision_lora = False
            warnings.warn("`vision_lora` is set to False when `lora_enable` is False.", stacklevel=2)

        if self.use_mam_memory:
            if self.mam_history_steps <= 0:
                raise ValueError("`mam_history_steps` must be positive.")
            if self.mam_m_max <= 0:
                raise ValueError("`mam_m_max` must be positive.")
            if self.mam_tokens_per_event <= 0:
                raise ValueError("`mam_tokens_per_event` must be positive.")
            if not (0.0 < self.mam_tau_percentile < 100.0):
                raise ValueError("`mam_tau_percentile` must be in (0, 100).")
            if self.mam_event_mode not in ("window", "causal"):
                raise ValueError(
                    "`mam_event_mode` must be 'window' or 'causal', "
                    f"got {self.mam_event_mode!r}."
                )
            if self.mam_event_mode == "causal":
                if self.mam_tau_action <= 0.0:
                    raise ValueError("`mam_tau_action` must be positive.")
                if self.mam_max_seg_steps <= 0:
                    raise ValueError("`mam_max_seg_steps` must be positive.")
                if self.mam_min_gap <= 0:
                    raise ValueError("`mam_min_gap` must be positive.")
                # The append-only guarantee only holds while the window still
                # contains the whole episode. Once the window truncates, the
                # causal scan restarts from a moving first-valid step and the
                # min_gap / max_seg_steps chain re-derives, which reintroduces
                # re-partitioning (measured 7.1% on episodes longer than the
                # window, versus 0.0% when the window covers them). 22.6% of
                # frames in the OpenFly corpus sit in episodes longer than 120
                # steps, 3.6% beyond 180, 0.4% beyond 240.
                if self.mam_history_steps < 240:
                    warnings.warn(
                        "`mam_event_mode='causal'` wants `mam_history_steps` to cover the "
                        f"longest episode; got {self.mam_history_steps}. Events stop being "
                        "append-only once the window truncates. 240 covers 99.6% of the "
                        "OpenFly corpus. The extra cost is only a larger action tensor -- "
                        "vision-tower work stays bounded by `mam_m_max`.",
                        stacklevel=2,
                    )
            if self.mam_nms_gap < 0:
                self.mam_nms_gap = max(1, (self.chunk_size or 1) // 2)
            if self.pack_dataset:
                self.pack_dataset = False
                warnings.warn(
                    "`pack_dataset` is disabled when `use_mam_memory` is True.",
                    stacklevel=2,
                )

        if self.use_action_prefix_conditioning:
            chunk = self.chunk_size or 1
            if self.action_prefix_max_len <= 0:
                self.action_prefix_max_len = max(1, chunk // 2)
            # need at least one supervised tail step
            self.action_prefix_max_len = min(self.action_prefix_max_len, max(1, chunk - 1))
            self.action_prefix_p_zero = float(min(max(self.action_prefix_p_zero, 0.0), 1.0))
            self.action_prefix_noise_std = max(0.0, float(self.action_prefix_noise_std))

        if self.vision_lora and not self.freeze_vision_tower:
            self.freeze_vision_tower = True
            warnings.warn("`freeze_vision_tower` is set to True when `vision_lora` is True.", stacklevel=2)

        if self.processor_name_or_path is None:
            self.processor_name_or_path = self.model_name_or_path or self.vlm_name_or_path

        if self.output_dir == "trainer_output":
            import datetime as dt

            self.output_dir = f"{self.output_base}/{dt.datetime.now():%Y-%m-%d/%H-%M-%S}-{self.run_name}"
