"""AeroBrain stateful inference for navigation episodes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image as PILImage

from transformers import AutoProcessor

from .types import Observation, PolicyAction

from .preprocessing import (
    normalize_action,
    normalize_state,
    sample_history,
    unnormalize_action,
)
from model.aerobrain import AeroBrain
from inference.action_coordinates import decode_action_prediction
from model.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_VIDEO_TOKEN,
    SYSTEM_MESSAGE,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
)
from model.mam.saliency import (
    detect_events_causal_single,
    detect_events_single,
)
from data.dataset import get_image_info


@dataclass
class PolicyConfig:
    model_path: str
    chunk_size: Optional[int] = None
    denoise_steps: Optional[int] = 5
    history_size: Optional[int] = None
    use_history: Optional[bool] = None
    source_seed: Optional[int] = None
    # Real-Time Chunking: replan after this many actions of the current chunk
    # have executed, freezing whatever remains as the committed prefix (needs a
    # model fine-tuned with use_action_prefix_conditioning). None => plain
    # open-loop (replan only when the chunk is fully drained). e.g. chunk 12 +
    # rtc_execute_horizon 9 => replan every 9 steps, freezing the last 3.
    rtc_execute_horizon: Optional[int] = None
    device: str = "cuda"
    calibration: Optional[str] = None


# ----------------------------------------------------------------------
# runtime helpers (MAM anchor rebuild — mirrors the legacy code)
# ----------------------------------------------------------------------


def _as_1d_float_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
    else:
        tensor = torch.as_tensor(value)
    return tensor.reshape(-1).to(torch.float32)


def _to_mam_pil_anchor(img):
    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[..., ::-1]  # BGR -> RGB
        arr = np.ascontiguousarray(arr)
        return PILImage.fromarray(arr)
    if isinstance(img, PILImage.Image):
        return img
    raise TypeError(f"Unsupported MAM anchor image type: {type(img).__name__}")


def _get_runtime_mam_processor_cache(model) -> dict:
    cache = getattr(model, "_runtime_mam_processor_cache", None)
    if cache is None:
        cache = {}
        setattr(model, "_runtime_mam_processor_cache", cache)
    return cache


def _get_runtime_mam_action_norm_cache(model) -> dict:
    cache = getattr(model, "_runtime_mam_action_norm_cache", None)
    if cache is None:
        cache = {}
        setattr(model, "_runtime_mam_action_norm_cache", cache)
    return cache


@dataclass
class MamEventAnchors:
    """Everything the runtime needs to fetch and key the MAM anchor frames.

    `unique_anchors` is in window-slot space, `anchor_rel` indexes the caller's
    `selected_images`, and `anchor_cache_keys` are absolute episode steps; the
    three are parallel lists. Keeping the slot -> rel -> abs conversion in one
    place matters: the caller used to hold its own copy, and when the mapping
    was extracted into this function that copy was left behind as a dangling
    reference to a name that no longer existed.
    """

    unique_anchors: list[int]
    anchor_rel: list[int]
    anchor_cache_keys: list[int]
    event_anchor_start: list[int]
    event_anchor_end: list[int]
    event_cache_keys: list[list[int]]


def build_mam_event_anchors(
    *,
    event_mask_list: list,
    seg_start_list: list,
    seg_end_list: list,
    m_max: int,
    history_steps: int,
    available: int,
    history_start_abs: int,
):
    """Map per-event segment endpoints onto a de-duplicated anchor-frame list.

    Adjacent segments share a boundary (`seg_start[k] == seg_end[k-1]`), so the
    unique-anchor set is roughly half of `2 * n_events`. That de-dup is what
    keeps the vision tower bounded by ~`m_max` frames instead of the whole
    history window.

    Returns `(unique_anchors, event_anchor_start, event_anchor_end,
    event_cache_keys)`. The two anchor lists index into `unique_anchors` in
    window-slot space; the cache keys are ABSOLUTE episode step indices, so a
    committed segment keeps the same key for the rest of the episode and its
    encoded content stays cacheable.

    Split out of `build_runtime_mam_kwargs` so the mapping can be tested
    directly instead of through a copy of it.
    """
    base_slot = history_steps - available

    def slot_to_rel(slot: int) -> int:
        """Window slot -> index into the caller's `selected_images`."""
        return min(max(0, int(slot) - base_slot), available - 1)

    def slot_to_abs(slot: int) -> int:
        return history_start_abs + slot_to_rel(slot)

    unique_anchors: list[int] = []
    anchor_to_local: dict[int, int] = {}
    event_anchor_start = [-1] * m_max
    event_anchor_end = [-1] * m_max
    event_cache_keys = [[-1, -1, -1, -1] for _ in range(m_max)]
    for k in range(m_max):
        if not event_mask_list[k]:
            continue
        s = int(seg_start_list[k])
        e = int(seg_end_list[k])
        if s not in anchor_to_local:
            anchor_to_local[s] = len(unique_anchors)
            unique_anchors.append(s)
        if e not in anchor_to_local:
            anchor_to_local[e] = len(unique_anchors)
            unique_anchors.append(e)
        event_anchor_start[k] = anchor_to_local[s]
        event_anchor_end[k] = anchor_to_local[e]
        abs_s = slot_to_abs(s)
        abs_e = slot_to_abs(e)
        event_cache_keys[k] = [abs_s, abs_e, abs_s, abs_e]

    if not unique_anchors:
        # No events fired. Keep one placeholder anchor so the vision tower has
        # something legal to chew on; event_mask is all False so it contributes
        # nothing downstream.
        unique_anchors = [history_steps - 1]

    anchor_rel = [slot_to_rel(slot) for slot in unique_anchors]
    return MamEventAnchors(
        unique_anchors=unique_anchors,
        anchor_rel=anchor_rel,
        anchor_cache_keys=[history_start_abs + r for r in anchor_rel],
        event_anchor_start=event_anchor_start,
        event_anchor_end=event_anchor_end,
        event_cache_keys=event_cache_keys,
    )


def build_runtime_mam_kwargs(
    model,
    processor,
    repo_id: str,
    history_images: list,
    history_actions: list,
) -> dict[str, torch.Tensor]:
    """Reconstruct the dataset-side MAM tensors from rolling buffers."""

    if not getattr(model.config, "use_mam_memory", False):
        return {}
    if not history_images or not history_actions:
        return {}

    history_steps = int(getattr(model.config, "mam_history_steps", 48) or 48)
    chunk_size = int(getattr(model.config, "chunk_size", 12) or 12)
    m_max = int(getattr(model.config, "mam_m_max", 16))
    tau_percentile = float(getattr(model.config, "mam_tau_percentile", 80.0))
    nms_gap = int(getattr(model.config, "mam_nms_gap", -1))
    if nms_gap < 0:
        nms_gap = max(1, chunk_size // 2)
    chunk_boundary_mode = str(getattr(model.config, "mam_chunk_boundary_mode", "first_only"))

    available = min(len(history_actions), len(history_images), history_steps)
    if available <= 0:
        return {}

    selected_images = list(history_images)[-available:]
    history_start_abs = len(history_actions) - available
    selected_abs_indices = list(range(history_start_abs, len(history_actions)))

    action_norm_cache = _get_runtime_mam_action_norm_cache(model)
    normalized_rows = [None] * available
    missing_actions = []
    missing_positions = []
    missing_abs_indices = []
    for pos, abs_idx in enumerate(selected_abs_indices):
        cache_key = (str(repo_id), int(abs_idx))
        cached = action_norm_cache.get(cache_key)
        if cached is None:
            missing_positions.append(pos)
            missing_abs_indices.append(abs_idx)
            missing_actions.append(_as_1d_float_tensor(history_actions[abs_idx]))
        else:
            normalized_rows[pos] = cached.clone()
    if missing_actions:
        raw_missing = torch.stack(missing_actions, dim=0)
        normalized_missing = normalize_action(raw_missing, repo_id)
        for pos, abs_idx, row in zip(missing_positions, missing_abs_indices, normalized_missing, strict=False):
            row_cpu = row.detach().cpu().clone()
            action_norm_cache[(str(repo_id), int(abs_idx))] = row_cpu
            normalized_rows[pos] = row_cpu
    normalized_actions = torch.stack(normalized_rows, dim=0)
    action_dim = int(normalized_actions.shape[-1])

    actions_full = torch.zeros((history_steps, action_dim), dtype=torch.float32)
    actions_full[-available:] = normalized_actions
    mask_np = np.zeros(history_steps, dtype=bool)
    mask_np[-available:] = True

    if str(getattr(model.config, "mam_event_mode", "window")) == "causal":
        events_out = detect_events_causal_single(
            actions_full.numpy().astype(np.float32),
            mask_np,
            m_max=m_max,
            tau_action=float(getattr(model.config, "mam_tau_action", 0.25)),
            max_seg_steps=int(getattr(model.config, "mam_max_seg_steps", 40)),
            min_gap=int(getattr(model.config, "mam_min_gap", 4)),
            live_tail=bool(getattr(model.config, "mam_live_tail", True)),
        )
    else:
        events_out = detect_events_single(
            actions_full.numpy().astype(np.float32),
            mask_np,
            chunk_size=chunk_size,
            m_max=m_max,
            nms_gap=nms_gap,
            tau_percentile=tau_percentile,
            chunk_boundary_mode=chunk_boundary_mode,
        )
    ev_idx_list = list(events_out["event_indices"])
    while len(ev_idx_list) < m_max:
        ev_idx_list.append(-1)
    ev_idx_list = ev_idx_list[:m_max]
    event_mask_list = list(events_out["event_mask"])[:m_max]
    seg_start_list = list(events_out["seg_start"])[:m_max]
    seg_end_list = list(events_out["seg_end"])[:m_max]

    anchors = build_mam_event_anchors(
        event_mask_list=event_mask_list,
        seg_start_list=seg_start_list,
        seg_end_list=seg_end_list,
        m_max=m_max,
        history_steps=history_steps,
        available=available,
        history_start_abs=history_start_abs,
    )

    unique_anchors = anchors.unique_anchors
    anchor_cache_keys = anchors.anchor_cache_keys
    event_anchor_start = anchors.event_anchor_start
    event_anchor_end = anchors.event_anchor_end
    event_cache_keys = anchors.event_cache_keys

    size = getattr(processor.image_processor, "size", None)
    if size is not None:
        min_pixel = (
            getattr(size, "shortest_edge", None)
            if not isinstance(size, dict)
            else size.get("shortest_edge")
        )
        max_pixel = (
            getattr(size, "longest_edge", None)
            if not isinstance(size, dict)
            else size.get("longest_edge")
        )
    else:
        min_pixel = None
        max_pixel = None
    if not min_pixel or not max_pixel:
        min_pixel = 32 * 32 * 32
        max_pixel = 64 * 32 * 32
    image_patch_size = processor.image_processor.patch_size

    processor_cache = _get_runtime_mam_processor_cache(model)
    pixel_values_list = []
    grid_thw_list = []
    for rel, abs_idx in zip(anchors.anchor_rel, anchor_cache_keys, strict=False):
        cache_key = (
            str(repo_id),
            int(abs_idx),
            int(min_pixel),
            int(max_pixel),
            int(image_patch_size),
        )
        cached = processor_cache.get(cache_key)
        if cached is None:
            pil_anchor = _to_mam_pil_anchor(selected_images[rel])
            memory_image = get_image_info(
                pil_anchor, min_pixel, max_pixel, None, None, image_patch_size,
            )
            proc_single = processor(
                text=[f"{VISION_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{VISION_END_TOKEN}"],
                images=[memory_image],
                padding=False,
                return_tensors="pt",
            )
            cached = (
                proc_single["pixel_values"].detach().cpu().clone(),
                proc_single["image_grid_thw"].detach().cpu().clone(),
            )
            processor_cache[cache_key] = cached
        pixel_values_list.append(cached[0].clone())
        grid_thw_list.append(cached[1].clone())

    anchor_pixel_values = torch.cat(pixel_values_list, dim=0)
    anchor_grid_thw = torch.cat(grid_thw_list, dim=0)

    n_anchors = len(unique_anchors)
    return {
        "mam_history_actions": actions_full.unsqueeze(0),
        "mam_history_mask": torch.from_numpy(mask_np).unsqueeze(0),
        "mam_anchor_pixel_values": anchor_pixel_values,
        "mam_anchor_grid_thw": anchor_grid_thw,
        "mam_anchor_n": torch.tensor([n_anchors], dtype=torch.long),
        "mam_anchor_cache_keys": torch.tensor(anchor_cache_keys, dtype=torch.long).unsqueeze(0),
        "mam_event_indices": torch.tensor(ev_idx_list, dtype=torch.long).unsqueeze(0),
        "mam_event_mask": torch.tensor(event_mask_list, dtype=torch.bool).unsqueeze(0),
        "mam_seg_start": torch.tensor(seg_start_list, dtype=torch.long).unsqueeze(0),
        "mam_seg_end": torch.tensor(seg_end_list, dtype=torch.long).unsqueeze(0),
        "mam_event_anchor_start": torch.tensor(event_anchor_start, dtype=torch.long).unsqueeze(0),
        "mam_event_anchor_end": torch.tensor(event_anchor_end, dtype=torch.long).unsqueeze(0),
        "mam_event_cache_keys": torch.tensor(event_cache_keys, dtype=torch.long).unsqueeze(0),
    }


def _sync_special_token_ids(model, processor) -> None:
    tokenizer = processor.tokenizer
    optional_tokens = {
        "history_token_id": "<|history_token|>",
        "vg_token_id": "<|visual_grounding|>",
    }
    vocab = tokenizer.get_vocab()

    required_tokens = {"history_token_id": optional_tokens["history_token_id"]}
    missing = [t for t in required_tokens.values() if t not in vocab]
    if missing:
        raise ValueError(
            "The tokenizer loaded from model_path is missing special tokens required by the "
            f"current eval config: {missing}. Use the tokenizer saved with the checkpoint."
        )

    for attr, token in optional_tokens.items():
        if token in vocab:
            setattr(model.config, attr, tokenizer.convert_tokens_to_ids(token))

    image_token_id = tokenizer.convert_tokens_to_ids(DEFAULT_IMAGE_TOKEN)
    if image_token_id is None or DEFAULT_IMAGE_TOKEN not in vocab:
        raise ValueError(f"The tokenizer is missing image token {DEFAULT_IMAGE_TOKEN!r}.")
    if getattr(model.config, "vlm_config", None) is not None:
        model.config.vlm_config.image_token_id = image_token_id
        model.config.vlm_config.video_token_id = tokenizer.convert_tokens_to_ids(DEFAULT_VIDEO_TOKEN)

    if getattr(model.config, "use_mam_memory", False):
        prompt_ids = list(getattr(model.config, "mam_prompt_token_ids", []) or [])
        prompt_text = (getattr(model.config, "mam_prompt_text", "") or "").strip()
        if not prompt_ids and prompt_text:
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            model.config.mam_prompt_token_ids = list(prompt_ids)


# ----------------------------------------------------------------------
# the Policy itself
# ----------------------------------------------------------------------


def _use_cpu_attention(model):
    # Qwen selects optional CUDA kernels at import time, even for a model placed on CPU.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    for layer in model.modules():
        if isinstance(layer, qwen.Qwen3_5GatedDeltaNet):
            layer.causal_conv1d_fn = None
            layer.causal_conv1d_update = qwen.torch_causal_conv1d_update
            layer.chunk_gated_delta_rule = qwen.torch_chunk_gated_delta_rule
            layer.recurrent_gated_delta_rule = qwen.torch_recurrent_gated_delta_rule
            if not isinstance(layer.norm, qwen.Qwen3_5RMSNormGated):
                norm = qwen.Qwen3_5RMSNormGated(layer.head_v_dim, eps=layer.layer_norm_epsilon)
                norm.weight = layer.norm.weight
                layer.norm = norm


class AeroBrainPolicy:
    """Stateful AeroBrain navigation policy with a Qwen3.5 backbone and action expert."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

        if config.denoise_steps is not None and config.denoise_steps <= 0:
            raise ValueError("denoise_steps must be positive")
        with (Path(config.model_path) / "config.json").open() as stream:
            precision = json.load(stream).get("rl_eval_compute_dtype", "bfloat16")
        if precision not in {"float32", "bfloat16"}:
            raise ValueError(f"Unsupported evaluation dtype: {precision}")
        if precision == "float32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.generator = None
        self.model = AeroBrain.from_pretrained(
            config.model_path, local_files_only=True, dtype=getattr(torch, precision),
        )
        self.processor = AutoProcessor.from_pretrained(
            config.model_path, local_files_only=True, fix_mistral_regex=True,
        )
        self._apply_overrides()
        self._resolve_auto_args()
        _sync_special_token_ids(self.model, self.processor)
        self.model.to(config.device)
        if self.model.device.type == "cpu":
            _use_cpu_attention(self.model)
        if config.calibration:
            from model.msp.template_prior_calibration import load_template_calibration
            load_template_calibration(self.model, config.calibration)
        self.model.eval()

        print(
            "[AeroBrainPolicy] settings: "
            f"use_history={getattr(self.model.config, 'use_history', False)}, "
            f"use_mam_memory={getattr(self.model.config, 'use_mam_memory', False)}, "
            f"chunk_size={getattr(self.model.config, 'chunk_size', None)}, "
            f"history_size={self.config.history_size}, "
            f"denoise_steps={self.config.denoise_steps}"
        )

        # per-episode buffers
        self._image_history: list[np.ndarray] = []
        self._action_history: list[np.ndarray] = []
        self._action_queue: list[np.ndarray] = []
        self._normalized_action_queue: list[np.ndarray] = []
        self._steps_since_plan: int = 0

    # ------------------------------------------------------------------
    # overrides / auto-arg resolution — replicates test_full_his behaviour
    # ------------------------------------------------------------------

    def _apply_overrides(self) -> None:
        m = self.model
        if self.config.chunk_size is not None:
            m.config.chunk_size = self.config.chunk_size
        if self.config.use_history is not None:
            m.config.use_history = self.config.use_history

    def _resolve_auto_args(self) -> None:
        m = self.model
        if self.config.chunk_size is None:
            self.config.chunk_size = int(getattr(m.config, "chunk_size", 12) or 12)
        if self.config.denoise_steps is None:
            self.config.denoise_steps = 5
        if self.config.history_size is None:
            hs = getattr(m.config, "history_size", None)
            self.config.history_size = 5 if hs is None else int(hs)
        if self.config.use_history is None:
            m.config.use_history = bool(self.config.history_size and self.config.history_size > 0)
        m.config.history_size = int(self.config.history_size or 0)

    # ------------------------------------------------------------------
    # Policy protocol
    # ------------------------------------------------------------------

    def reset(self, sample_info: dict[str, Any]) -> None:
        if self.config.source_seed is not None:
            env = sample_info["env_name"]
            path = os.path.normpath(sample_info["path"]).split(f"/{env}/", 1)[-1]
            suffix = (f"source_index:{sample_info['source_index']}"
                      if sample_info.get("source_index") is not None else path)
            key = f"{self.config.source_seed}:{env}:{suffix}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63 - 1)
            self.generator = torch.Generator(device=self.model.device).manual_seed(seed)
        self._image_history.clear()
        self._action_history.clear()
        self._action_queue.clear()
        self._normalized_action_queue.clear()
        self._steps_since_plan = 0

        clear_mam_cache = getattr(self.model, "clear_mam_event_cache", None)
        if clear_mam_cache is None and hasattr(self.model, "module"):
            clear_mam_cache = getattr(self.model.module, "clear_mam_event_cache", None)
        if clear_mam_cache is not None:
            clear_mam_cache()

    def _unwrapped_model(self):
        m = self.model
        return getattr(m, "module", m)

    def _rtc_enabled(self) -> bool:
        """RTC replanning is on only when a horizon is set AND the loaded model
        was fine-tuned with action-prefix conditioning (else the frozen prefix
        would be silently ignored, giving wasteful early replans, not smoothing)."""
        s = self.config.rtc_execute_horizon
        if s is None:
            return False
        cs = int(getattr(self.model.config, "chunk_size", 12) or 12)
        if not (0 < int(s) < cs):
            return False
        return bool(getattr(self._unwrapped_model().config, "use_action_prefix_conditioning", False))

    @torch.inference_mode()
    def act(self, obs: Observation) -> PolicyAction:
        rtc_on = self._rtc_enabled()
        replan = not self._action_queue
        if not replan and rtc_on and self._steps_since_plan >= int(self.config.rtc_execute_horizon):
            replan = True

        if not replan:
            model_action = np.asarray(self._action_queue.pop(0))
            normalized_action = np.asarray(self._normalized_action_queue.pop(0))
        else:
            # RTC: freeze the still-unexecuted tail of the current chunk (in
            # normalized space) as the committed prefix of the next chunk.
            frozen_actions = None
            if rtc_on and self._normalized_action_queue:
                frozen_actions = np.stack(
                    [np.asarray(a, dtype=np.float32) for a in self._normalized_action_queue]
                )
            raw_action, raw_normalized_action = self._sample_action(obs, frozen_actions=frozen_actions)
            action_chunks = raw_action.squeeze(0).cpu().numpy()
            normalized_chunks = raw_normalized_action.squeeze(0).to(dtype=torch.float32).cpu().numpy()
            # replace (not extend): the new chunk's pinned prefix already equals
            # the discarded tail, so execution stays seamless.
            self._action_queue = [np.asarray(a) for a in action_chunks.tolist()]
            self._normalized_action_queue = [np.asarray(a) for a in normalized_chunks.tolist()]
            self._steps_since_plan = 0
            model_action = self._action_queue.pop(0)
            normalized_action = self._normalized_action_queue.pop(0)

        self._steps_since_plan += 1

        # bookkeeping: append what the sim will actually see this step
        self._image_history.append(obs.image)
        self._action_history.append(model_action.copy())

        delta_xyz = np.asarray(model_action[:3], dtype=np.float32)
        stop = bool(np.all(delta_xyz == 0))
        debug_texts = [
            f"Action: [{', '.join(f'{v:.2f}' for v in np.asarray(model_action).reshape(-1))}]",
            f"Norm Action: [{', '.join(f'{v:.2f}' for v in np.asarray(normalized_action).reshape(-1))}]",
        ]
        return PolicyAction(delta_xyz=delta_xyz, stop=stop, debug_texts=debug_texts)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _sample_action(self, obs: Observation, frozen_actions: Optional[np.ndarray] = None):
        model = self.model
        processor = self.processor
        cfg = model.config
        history_size = self.config.history_size

        use_history = getattr(cfg, "use_history", False)
        if use_history and history_size and history_size > 0 and len(self._image_history) > 0:
            history_sampling = getattr(cfg, "history_sampling", "memory_curve")
            selected_history = sample_history(
                self._image_history, N=history_size, mode=history_sampling
            )
        else:
            selected_history = []

        prompt_history_images = selected_history if use_history else []
        prompt_images = prompt_history_images + [obs.image]
        current_text = f"Instruction:{obs.instruction}; <|history_token|>"
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_MESSAGE}]},
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": img} for img in prompt_images],
                    {"type": "text", "text": current_text},
                ],
            },
        ]
        processor.image_processor.size = {"longest_edge": 64 * 32 * 32, "shortest_edge": 32 * 32 * 32}
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=False,
            enable_thinking=False,
        ).to(model.device)

        # state normalization
        raw_state = torch.from_numpy(obs.relative_state).reshape(1, 1, -1)
        states = normalize_state(raw_state, obs.repo_id, None, None)
        template_prior = getattr(getattr(model, 'motion_prior', None), 'template_conditioned', False)
        state_dtype = (torch.float32 if template_prior or getattr(model.config, "conditional_source_config", None) is not None
                       else self.model.dtype)
        states = states.to(dtype=state_dtype, device=model.device)
        if not torch.isfinite(states).all():
            raise RuntimeError(f"NaN/Inf in normalized state for repo_id={obs.repo_id}.")

        sample_kwargs = dict(
            **inputs,
            states=states,
            denoise_steps=self.config.denoise_steps,
            generator=self.generator,
        )
        if template_prior:
            sample_kwargs['motion_environment'] = model.motion_prior.environment_ids(obs.repo_id, device=model.device)
        sample_kwargs.update(
            build_runtime_mam_kwargs(
                model,
                processor,
                obs.repo_id,
                self._image_history,
                self._action_history,
            )
        )

        if frozen_actions is not None and frozen_actions.size > 0:
            sample_kwargs["frozen_actions"] = (
                torch.as_tensor(frozen_actions, dtype=torch.float32)
                .unsqueeze(0)
                .to(model.device)
            )

        context = torch.inference_mode() if getattr(model.config, "runtime_inference_mode", False) else nullcontext()
        with context:
            actions, _ = model.sample_actions(**sample_kwargs)
        normalized_actions = actions.detach().cpu()

        actions = decode_action_prediction(
            actions, model.config, lambda value: unnormalize_action(value, obs.repo_id)
        )
        if not torch.isfinite(actions).all():
            raise RuntimeError(f"NaN/Inf in unnormalized actions for repo_id={obs.repo_id}.")
        # "stop" gating: last-dim > 0.7 → zero first 3 dims (dataset convention)
        mask = actions[..., -1] > 0.7
        actions[..., :3][mask] = 0
        return actions.cpu(), normalized_actions
