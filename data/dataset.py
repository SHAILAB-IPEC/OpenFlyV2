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

from __future__ import annotations

import os
import random
import bisect
from typing import TYPE_CHECKING

import torch
import transformers

from data.lerobot_compat import ACTION, OBS_IMAGE, OBS_STATE

from PIL import Image
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset
from transformers.data.data_collator import DefaultDataCollator
import numpy as np
from model.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_VIDEO_TOKEN,
    IGNORE_INDEX,
    SYSTEM_MESSAGE,
    VISION_END_TOKEN,
    VISION_START_TOKEN,
)
from data.lerobot_dataset import MultiLeRobotDataset
from data.multim_dataset import MultimodaDataset
from data.schema import DataConfig, LerobotConfig
from data.transforms import ImageTransforms, ImageTransformsConfig

if TYPE_CHECKING:
    from training.pipeline_config import TrainPipelineConfig

"""multimodal lerobot datasets"""


class MultimodaLeRobotDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
        self,
        args: TrainPipelineConfig,
        processor: transformers.ProcessorMixin,
        padding=True,
        data_configs: DataConfig | None = None,
    ):
        super().__init__()
        self.args = args
        self.processor = processor
        self.image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.video_token_id = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
        mm_dataset = []
        lerobot_dataset = []
        if data_configs is None:
            if args.data_path.endswith(".yaml"):
                data_configs = DataConfig.from_yaml(args.data_path)
                if args.train_lerobot_only:
                    data_configs.mm_datasets = []
            else:
                data_configs = DataConfig(
                    lerobot_datasets=[LerobotConfig(repo_id=args.data_path)],
                    mm_datasets=[],
                )

        # load lerobot datasets
        if len(data_configs.lerobot_datasets) > 0:
            lerobot_dataset = MultiLeRobotDataset(
                data_configs=data_configs.lerobot_datasets,
                image_transforms=ImageTransforms(ImageTransformsConfig()),
                video_backend=args.lerobot_data_video_backend,
                state_mode=args.state_mode,
                chunk_size=args.chunk_size,
                history_size=args.history_size,
                history_sampling=getattr(args, "history_sampling", "memory_curve"),
                include_history_actions=getattr(args, "include_history_actions", False),
                reset_sample_rate=args.reset_sample_rate,
            )

        # load mm datasets
        if len(data_configs.mm_datasets) > 0:
            mm_dataset = MultimodaDataset(
                data_configs=data_configs.mm_datasets,
                # max_packed_length=args.max_packed_length,
                max_action_dim=args.max_action_dim,
                meta_dataset=lerobot_dataset,
                chunk_size=args.chunk_size,
            )

        # multi-modal datasets
        self.mm_dataset = mm_dataset
        self.lerobot_dataset = lerobot_dataset
        target_config = getattr(args, "action_target_config", None)
        if target_config is not None:
            for dataset in getattr(lerobot_dataset, "_datasets", []):
                dataset.action_target_config = target_config
        self.fps = args.fps
        self.padding = padding
        self.image_min_pixel = args.image_min_pixels
        self.image_max_pixel = args.image_max_pixels
        self.video_min_pixel = args.video_min_pixels
        self.video_max_pixel = args.video_max_pixels
        self.image_resized_w = args.image_resized_width
        self.image_resized_h = args.image_resized_height
        self.video_resized_w = args.video_resized_width
        self.video_resized_h = args.video_resized_height
        self.vision_base_paths = self.mm_dataset.vision_base_paths if mm_dataset else None
        self.image_patch_size = self.processor.image_processor.patch_size
        self._use_mam_memory = bool(getattr(args, "use_mam_memory", False)) and len(self.lerobot_dataset) > 0
        self._fallback_index = None
        # Per-dataset caches used by the MAM builder. Populated eagerly below
        # (in the MAIN process) so DataLoader workers see them via fork/COW and
        # never pay the O(num_frames) precompute at first sample.
        # Layout:
        #   _mam_norm_cache[ds_idx]  = (norm_actions[N,A], norm_states[N,S]) tensors
        #   _mam_episode_to_cache[ds_idx] = list[int] sorted episode "to" bounds
        self._mam_norm_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._mam_episode_to_cache: dict[int, list[int]] = {}
        if self._use_mam_memory:
            self._warmup_mam_caches()

    @property
    def lengths(self):
        """group the lengths of the datasets, we set sample_actions to False \
            to avoid action sampling damaging the length of the dataset
            After the length is calculated, reset it back to True
        """
        if getattr(self, "cached_lengths", None):
            return self.cached_lengths
        return []

    def __len__(self):
        if self.args.train_mm_only:
            return len(self.mm_dataset)
        action_length = len(self.lerobot_dataset)
        return len(self.mm_dataset) + action_length

    def _build_vqa_labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        根据 token 标记构建 VQA labels：assistant 回复内容标记为 LEARN，其余 IGNORE。
        扫描 <|im_start|>assistant 块，跳过 <think>...</think> 前缀，
        将实际回复内容（含 <|im_end|> 和尾部换行）标记为可学习。
        """
        IM_START_ID = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        IM_END_ID = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        ASSISTANT_ID = self.processor.tokenizer.convert_tokens_to_ids("assistant")
        THINK_END_ID = self.processor.tokenizer.convert_tokens_to_ids("</think>")

        ids = input_ids.tolist()
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        n = len(ids)
        i = 0
        while i < n - 1:
            # 找 <|im_start|> assistant 模式
            if ids[i] == IM_START_ID and ids[i + 1] == ASSISTANT_ID:
                # 跳过 <|im_start|> assistant \n
                j = i + 2
                if j < n and ids[j] == 198:  # \n
                    j += 1
                # 如果有 <think>...\n\n</think>\n\n，跳过
                if j < n and ids[j] == self.processor.tokenizer.convert_tokens_to_ids("<think>"):
                    # 找到 </think> 之后的 \n\n
                    while j < n and ids[j] != THINK_END_ID:
                        j += 1
                    if j < n:
                        j += 1  # 跳过 </think>
                    if j < n and ids[j] == 271:  # \n\n
                        j += 1
                # j 现在指向回复内容的起始位置
                # 找到对应的 <|im_end|>\n
                k = j
                while k < n and ids[k] != IM_END_ID:
                    k += 1
                # 标记 [j, k] 为 LEARN（包含 <|im_end|>）
                end = min(k + 1, n)  # +1 包含 <|im_end|>
                labels[j:end] = input_ids[j:end]
                i = end
            else:
                i += 1
        return labels

    @staticmethod
    def _as_flat_tensor(value) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        return value.reshape(-1).to(torch.float32)

    def _warmup_mam_caches(self) -> None:
        """Pre-materialize the per-dataset MAM caches in the main process.

        DataLoader workers then inherit these tensors via ``fork`` copy-on-write
        so the very first training step doesn't pay the O(num_frames) normalize
        pass in a worker (which would show up as a large latency spike).
        """
        import time as _time

        for ds in self.lerobot_dataset._datasets:
            if not getattr(ds, "select_video_keys", None):
                continue
            t0 = _time.time()
            self._ensure_norm_cache(ds)
            # Prime the episode-to list cache in the same pass.
            self._mam_episode_to_cache.setdefault(
                id(ds), ds.episode_data_index["to"].to(torch.long).tolist()
            )
            n_actions, _ = self._mam_norm_cache[id(ds)]
            print(
                f"* MAM caches ready for {ds.repo_id}: "
                f"{n_actions.shape[0]} frames, "
                f"action_dim={n_actions.shape[1]}, "
                f"took {_time.time() - t0:.1f}s"
            )

    def _episode_bounds_for_sample(self, dataset, sample_idx: int) -> tuple[int, int]:
        ds_idx = id(dataset)
        episode_to_list = self._mam_episode_to_cache.get(ds_idx)
        if episode_to_list is None:
            # ``episode_data_index["to"]`` is a torch tensor. Convert once — the
            # per-call ``[int(x.item()) for x in ...]`` is O(num_episodes) and
            # dominates ``_build_mam_memory`` when there are 30k+ episodes.
            episode_to_list = dataset.episode_data_index["to"].to(torch.long).tolist()
            self._mam_episode_to_cache[ds_idx] = episode_to_list
        episode_pos = bisect.bisect_right(episode_to_list, int(sample_idx))
        episode_from = dataset.episode_data_index["from"]
        return int(episode_from[episode_pos].item()), int(episode_to_list[episode_pos])

    def _ensure_norm_cache(self, dataset) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute normalized action/state arrays once per (worker, dataset).

        The uncached path costs ``2 * mam_history_steps + 1`` normalizer forwards
        + hf_dataset lookups per sample (240+ calls for a 120-step window). With
        this cache each history slot is a single O(1) tensor slice.
        """
        ds_idx = id(dataset)
        cached = self._mam_norm_cache.get(ds_idx)
        if cached is not None:
            return cached

        # Pull the full column tensors once. ``_stack_hf_values`` matches the
        # helper used by ``set_delta_action`` and returns a [num_frames, dim]
        # torch tensor (or [num_frames] which we unsqueeze).
        from data.lerobot_dataset import _stack_hf_values  # local import to avoid cycles

        item_to_normalize: dict[str, torch.Tensor] = {}
        for key in dataset.select_state_keys + dataset.select_action_keys:
            column = _stack_hf_values(dataset.hf_dataset[key])
            if column.dim() == 1:
                column = column.unsqueeze(-1)
            item_to_normalize[key] = column.to(torch.float32)

        # ``dataset.normalizer`` (lerobot ``Normalize``) is a nn.Module that
        # broadcasts stats over the leading dim, so calling it once on the full
        # [N, dim] column tensors is equivalent to N per-sample calls but ~N×
        # faster because the module dispatch + tensor allocation is amortized.
        normalized = dataset.normalize_conditions(item_to_normalize)

        action_parts = [normalized[key].to(torch.float32) for key in dataset.select_action_keys]
        state_parts = [normalized[key].to(torch.float32) for key in dataset.select_state_keys]
        for i, t in enumerate(action_parts):
            if t.dim() == 1:
                action_parts[i] = t.unsqueeze(-1)
        for i, t in enumerate(state_parts):
            if t.dim() == 1:
                state_parts[i] = t.unsqueeze(-1)
        norm_actions = torch.cat(action_parts, dim=-1).contiguous()
        norm_states = torch.cat(state_parts, dim=-1).contiguous()
        self._mam_norm_cache[ds_idx] = (norm_actions, norm_states)
        return norm_actions, norm_states

    def _normalized_action_state_at(self, dataset, sample_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        norm_actions, norm_states = self._ensure_norm_cache(dataset)
        idx = int(sample_idx)
        return norm_actions[idx], norm_states[idx]

    @staticmethod
    def _tensor_to_pil_image(image_tensor: torch.Tensor) -> Image.Image:
        if not isinstance(image_tensor, torch.Tensor):
            image_tensor = torch.as_tensor(image_tensor)
        image_tensor = image_tensor.detach().cpu()
        if image_tensor.dim() != 3:
            raise ValueError(f"Expected image tensor [C,H,W] or [H,W,C], got {tuple(image_tensor.shape)}.")
        if image_tensor.shape[0] in {1, 3, 4}:
            image_tensor = image_tensor.permute(1, 2, 0)
        if image_tensor.dtype.is_floating_point:
            image_tensor = (image_tensor.clamp(0, 1) * 255).to(torch.uint8)
        else:
            image_tensor = image_tensor.to(torch.uint8)
        # HWC after CHW permutation is strided. PIL's implicit NumPy tobytes
        # walks it element by element; materialize the same pixels once here.
        return Image.fromarray(image_tensor.contiguous().numpy())

    def _select_mam_events(self, local_index: int) -> dict | None:
        """Phase 1: event selection + anchor-index computation (no video I/O).

        Runs saliency + NMS on the cached history actions and returns everything
        needed to (a) fetch the anchor frames and (b) later package the MAM
        memory. All heavy work here is bounded by ``mam_history_steps`` action
        lookups (each is a single indexed tensor read thanks to the norm cache).
        """
        history_steps = int(getattr(self.args, "mam_history_steps", 48) or 48)
        if history_steps <= 0:
            return None

        dataset_idx, sample_idx = self._resolve_lerobot_local_index(local_index)
        dataset = self.lerobot_dataset._datasets[dataset_idx]
        if not getattr(dataset, "select_video_keys", None):
            return None

        ep_start, ep_end = self._episode_bounds_for_sample(dataset, sample_idx)
        ep_start_int = int(ep_start)
        ep_end_int = int(ep_end)
        sample_idx_int = int(sample_idx)

        chunk_size = int(getattr(self.args, "chunk_size", 12) or 12)
        m_max = int(getattr(self.args, "mam_m_max", 16))
        tau_percentile = float(getattr(self.args, "mam_tau_percentile", 80.0))
        nms_gap = int(getattr(self.args, "mam_nms_gap", -1))
        if nms_gap < 0:
            nms_gap = max(1, chunk_size // 2)
        chunk_boundary_mode = str(getattr(self.args, "mam_chunk_boundary_mode", "first_only"))
        event_mode = str(getattr(self.args, "mam_event_mode", "window"))

        deltas = list(range(-history_steps, 0))
        clamped_indices = [
            max(ep_start_int, min(ep_end_int - 1, sample_idx_int + d)) for d in deltas
        ]
        mask = torch.tensor(
            [(sample_idx_int + d) >= ep_start_int for d in deltas], dtype=torch.bool
        )

        # Cache-backed lookup — O(1) each (norm cache is pre-warmed at __init__).
        current_action, current_state = self._normalized_action_state_at(dataset, sample_idx_int)
        action_dim = int(current_action.numel())
        state_dim = int(current_state.numel())

        actions = current_action.new_zeros((history_steps, action_dim))
        states = current_state.new_zeros((history_steps, state_dim))
        delta_states = current_state.new_zeros((history_steps, state_dim))

        if getattr(self, "vectorized_mam_history", False):
            norm_actions, norm_states = self._ensure_norm_cache(dataset)
            indices = torch.tensor(clamped_indices, dtype=torch.long)
            actions = norm_actions.index_select(0, indices)
            states = norm_states.index_select(0, indices)
            next_indices = (indices + 1).clamp_max(ep_end_int - 1)
            delta_states = norm_states.index_select(0, next_indices) - states
        else:
            for slot, hist_idx in enumerate(clamped_indices):
                hist_action, hist_state = self._normalized_action_state_at(dataset, hist_idx)
                next_state_idx = min(int(hist_idx) + 1, ep_end_int - 1)
                _, next_state = self._normalized_action_state_at(dataset, next_state_idx)
                actions[slot] = hist_action
                states[slot] = hist_state
                delta_states[slot] = next_state - hist_state

        from model.mam.saliency import (
            detect_events_causal_single,
            detect_events_single,
        )

        if event_mode == "causal":
            events_out = detect_events_causal_single(
                actions.cpu().numpy(),
                mask.cpu().numpy(),
                m_max=m_max,
                tau_action=float(getattr(self.args, "mam_tau_action", 0.30)),
                max_seg_steps=int(getattr(self.args, "mam_max_seg_steps", 40)),
                min_gap=int(getattr(self.args, "mam_min_gap", 4)),
                live_tail=bool(getattr(self.args, "mam_live_tail", False)),
            )
        else:
            events_out = detect_events_single(
                actions.cpu().numpy(),
                mask.cpu().numpy(),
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

        unique_anchors: list[int] = []
        anchor_to_local: dict[int, int] = {}
        event_anchor_start = [-1] * m_max
        event_anchor_end = [-1] * m_max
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

        if not unique_anchors:
            unique_anchors = [history_steps - 1]

        anchor_global_indices = [clamped_indices[s] for s in unique_anchors]
        # Deltas relative to the current sample; these will be prepended to the
        # video-key delta list in ``LeRobotDataset.reset_vision_indices``.
        anchor_deltas = [g - sample_idx_int for g in anchor_global_indices]

        return {
            "dataset": dataset,
            "sample_idx": sample_idx_int,
            "unique_anchors": unique_anchors,
            "anchor_global_indices": anchor_global_indices,
            "anchor_deltas": anchor_deltas,
            "history_actions": actions,
            "history_states": states,
            "history_delta_states": delta_states,
            "history_mask": mask,
            "event_indices": ev_idx_list,
            "event_mask": event_mask_list,
            "seg_start": seg_start_list,
            "seg_end": seg_end_list,
            "event_anchor_start": event_anchor_start,
            "event_anchor_end": event_anchor_end,
            "history_steps": history_steps,
        }

    def _finalize_mam_memory(
        self,
        events_meta: dict,
        anchor_frames: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Phase 2: package MAM tensors using already-decoded anchor frames."""
        if not isinstance(anchor_frames, torch.Tensor):
            anchor_frames = torch.as_tensor(anchor_frames)
        if anchor_frames.dim() == 3:
            anchor_frames = anchor_frames.unsqueeze(0)
        expected = len(events_meta["unique_anchors"])
        if anchor_frames.shape[0] != expected:
            raise ValueError(
                f"MAM anchor frame count mismatch: expected {expected} got "
                f"{anchor_frames.shape[0]} for sample={events_meta['sample_idx']}."
            )

        reuse_keys = {}
        if getattr(self, "cache_mam_preprocessing", False) or getattr(self, "cache_mam_vision", False):
            if len(self.lerobot_dataset._datasets) != 1:
                raise ValueError('Offline frame reuse requires one dataset per process')
            reuse_keys['_mam_frame_indices'] = torch.tensor(events_meta['anchor_global_indices'], dtype=torch.long)
        return {
            **reuse_keys,
            "mam_history_actions": events_meta["history_actions"],
            "mam_history_states": events_meta["history_states"],
            "mam_history_delta_states": events_meta["history_delta_states"],
            "mam_history_mask": events_meta["history_mask"],
            "mam_event_indices": torch.tensor(events_meta["event_indices"], dtype=torch.long),
            "mam_event_mask": torch.tensor(events_meta["event_mask"], dtype=torch.bool),
            "mam_seg_start": torch.tensor(events_meta["seg_start"], dtype=torch.long),
            "mam_seg_end": torch.tensor(events_meta["seg_end"], dtype=torch.long),
            "mam_event_anchor_start": torch.tensor(events_meta["event_anchor_start"], dtype=torch.long),
            "mam_event_anchor_end": torch.tensor(events_meta["event_anchor_end"], dtype=torch.long),
            "mam_anchor_frames": anchor_frames,
            "mam_anchor_n": torch.tensor(anchor_frames.shape[0], dtype=torch.long),
        }

    def _build_mam_memory(self, local_index: int) -> dict[str, torch.Tensor] | None:
        """Legacy path: separate video-decode call for anchors.

        Only used when the merged flow in ``_getitem_single`` cannot fire — e.g.
        ``mam_history_steps <= 0`` or the dataset has no video keys.  The
        merged flow is preferred because it avoids a second ``_query_videos``
        pyav pass per sample.
        """
        events_meta = self._select_mam_events(local_index)
        if events_meta is None:
            return None

        dataset = events_meta["dataset"]
        anchor_global_indices = events_meta["anchor_global_indices"]
        video_key = dataset.select_video_keys[0]

        if video_key in getattr(dataset.meta, "video_keys", []):
            timestamps = dataset.hf_dataset[anchor_global_indices]["timestamp"]
            if isinstance(timestamps, torch.Tensor):
                ts_list = timestamps.reshape(-1).tolist()
            else:
                ts_list = [
                    float(t.item() if isinstance(t, torch.Tensor) else t)
                    for t in timestamps
                ]
            raw_item = dataset.hf_dataset[events_meta["sample_idx"]]
            ep_idx_value = raw_item["episode_index"]
            ep_idx = int(ep_idx_value.item() if isinstance(ep_idx_value, torch.Tensor) else ep_idx_value)
            anchor_frames = dataset._query_videos({video_key: ts_list}, ep_idx)[video_key]
        else:
            frame_values = dataset.hf_dataset[anchor_global_indices][video_key]
            anchor_frames = (
                frame_values
                if isinstance(frame_values, torch.Tensor)
                else torch.stack(frame_values)
            )

        return self._finalize_mam_memory(events_meta, anchor_frames)

    def _process_mam_memory(
        self,
        mam_memory: dict[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor] | None:
        """Run VLM processor on ONLY the anchor frames (≤ 2·M_max per sample)."""
        if mam_memory is None:
            return None
        anchor_frames = mam_memory.get("mam_anchor_frames")
        if anchor_frames is None or anchor_frames.shape[0] == 0:
            return None

        if getattr(self, 'cache_mam_preprocessing', False):
            from data.feature_reuse import TensorLRU
            if not hasattr(self, '_mam_preprocess_cache'):
                self._mam_preprocess_cache = TensorLRU(256 * 2**20)
            values = []
            for key, frame in zip(mam_memory['_mam_frame_indices'].tolist(), anchor_frames, strict=True):
                value = self._mam_preprocess_cache.get(key)
                if value is None:
                    encoded = self._encode_mam_frames(frame.unsqueeze(0))
                    value = (encoded['pixel_values'], encoded['image_grid_thw'])
                    self._mam_preprocess_cache[key] = value
                values.append(value)
            inputs = dict(pixel_values=torch.cat([v[0] for v in values]),
                          image_grid_thw=torch.cat([v[1] for v in values]))
        else:
            inputs = self._encode_mam_frames(anchor_frames)
        output = {
            'mam_anchor_pixel_values': inputs['pixel_values'],
            'mam_anchor_grid_thw': inputs['image_grid_thw'],
            **{k:v for k,v in mam_memory.items() if k not in ('mam_anchor_frames', '_mam_frame_indices')},
        }
        if getattr(self, 'cache_mam_vision', False):
            output['mam_anchor_cache_keys'] = mam_memory['_mam_frame_indices']
        return output

    def _encode_mam_frames(self, anchor_frames):
        memory_images = []
        for image_tensor in anchor_frames:
            image_file = self._tensor_to_pil_image(image_tensor)
            memory_images.append(
                get_image_info(
                    image_file,
                    self.image_min_pixel,
                    self.image_max_pixel,
                    self.image_resized_w,
                    self.image_resized_h,
                    self.image_patch_size,
                )
            )
        if not memory_images:
            return None

        image_replacement = f"{VISION_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{VISION_END_TOKEN}" * len(memory_images)
        inputs = self.processor(
            text=[image_replacement],
            images=memory_images,
            padding=False,
            return_tensors="pt",
        )
        return inputs

    def _find_fallback_index(self) -> int:
        for idx in range(len(self)):
            try:
                self.__getitem__(idx, _allow_fallback=False, _log_errors=False)
                return idx
            except Exception:
                continue
        raise RuntimeError("No valid samples found for fallback.")

    def _getitem_single(self, i, _allow_fallback: bool = True, _log_errors: bool = True) -> dict[str, torch.Tensor]:
        if i < len(self.mm_dataset):
            sources = self.mm_dataset[i]
            mam_memory = None
        else:
            local_index = i - len(self.mm_dataset)

            # Fix C: fuse anchor-frame decode into the main video-decode pass.
            # Phase 1 (cheap, action-only) computes the anchor deltas from
            # cached actions; we hand those to LeRobotDataset so a single pyav
            # pass fetches (anchors + optional history + current). Phase 2
            # extracts the anchor frames back out and finalizes MAM tensors.
            # Fallback: if the dataset can't merge (no video keys / fallback
            # sample from a different subset), we hit the legacy separate-decode
            # path below via _build_mam_memory.
            events_meta = None
            _anchor_ds = None
            if self._use_mam_memory:
                events_meta = self._select_mam_events(local_index)
                if events_meta is not None:
                    _anchor_ds = events_meta["dataset"]
                    _anchor_ds._mam_extra_video_deltas = events_meta["anchor_deltas"]
            try:
                item = self.lerobot_dataset[local_index]
            finally:
                if _anchor_ds is not None:
                    _anchor_ds._mam_extra_video_deltas = None

            mam_memory = None
            if self._use_mam_memory:
                anchor_frames = item.pop("__mam_anchor_frames", None)
                if events_meta is not None and anchor_frames is not None:
                    mam_memory = self._finalize_mam_memory(events_meta, anchor_frames)
                else:
                    # Merge didn't fire (e.g. events_meta None, or dataset used
                    # non-video frames and __mam_anchor_frames wasn't populated).
                    # Fall back to the separate-decode path.
                    mam_memory = self._build_mam_memory(local_index)

            images, actions, states = [], [], []
            for k, v in item.items():
                if k.startswith(OBS_IMAGE) and "is_pad" not in k:
                    if len(v.shape) == 4:
                        for t in range(v.shape[0]):
                            images.append(v[t])   # 每次 append: [3,H,W]
                    else:
                        images.append(v)
                elif k.startswith(ACTION) and "is_pad" not in k:
                    actions.append(v.unsqueeze(-1) if v.dim() == 1 else v)
                elif k.startswith(OBS_STATE):
                    states.append(v)
                elif k.startswith(ACTION) and "is_pad" in k:
                    action_is_pad = v

            states = torch.cat(states, dim=-1)
            actions = torch.cat(actions, dim=-1)
            action_is_pads = action_is_pad.clone()

            history_images = item.get("observation.history_images")
            if history_images is not None:
                if isinstance(history_images, torch.Tensor) and history_images.dim() == 3:
                    history_iter = [history_images]
                else:
                    history_iter = list(history_images)

                history_images_is_pad = item.get("observation.history_images_is_pad")
                valid_history_images = []
                for hist_idx, history_image in enumerate(history_iter):
                    is_pad = False
                    if history_images_is_pad is not None:
                        pad_value = history_images_is_pad[hist_idx]
                        if isinstance(pad_value, torch.Tensor):
                            is_pad = bool(pad_value.any().item())
                        else:
                            is_pad = bool(pad_value)
                    if not is_pad:
                        valid_history_images.append(history_image)
                if valid_history_images:
                    images = valid_history_images + images

            image_replacement = f"{VISION_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{VISION_END_TOKEN}" * len(images)
            user_content = f"{image_replacement}{item['task']}"
            
            sources = {
                "conversations": [
                    {
                        "role": "user",
                        "content": user_content,
                    },
                ],
                "actions": [actions],
                "states": [states],
                "image": images,
                "action_is_pad": [action_is_pads],
            }

        if "image" in sources:
            videos = None
            grid_key = "image_grid_thw"
            pixel_key = "pixel_values"

            image_files = sources["image"]
            if isinstance(image_files, str):
                image_files = [image_files]
            images = []
            for image_file in image_files:
                if isinstance(image_file, str) and not image_file.startswith("http"):
                    image_folder = self.vision_base_paths[sources["vision_base_idx"]]
                    image_file = os.path.join(image_folder, image_file)
                elif isinstance(image_file, torch.Tensor):  # lerobot dataset
                    image_file = Image.fromarray((image_file * 255).to(torch.uint8).permute(1, 2, 0).numpy())
                
                images.append(
                    get_image_info(
                        image_file,
                        self.image_min_pixel,
                        self.image_max_pixel,
                        self.image_resized_w,
                        self.image_resized_h,
                        self.image_patch_size,
                    )
                    )

        elif "video" in sources:
            images = None
            grid_key = "video_grid_thw"
            pixel_key = "pixel_values_videos"
            video_files = sources["video"]
            video_folder = self.vision_base_paths[sources["vision_base_idx"]]
            if isinstance(video_files, str):
                video_files = [video_files]
            videos = []
            for video_file in video_files:
                if isinstance(video_file, str) and not video_file.startswith("http"):
                    video_file = os.path.join(video_folder, video_file)
                video_input, video_kwargs = get_video_info(
                    video_file,
                    self.video_min_pixels,
                    self.video_max_pixel,
                    self.video_resized_w,
                    self.video_resized_h,
                    self.args.fps,
                )
                videos.append(video_input)
        else:
            grid_key = pixel_key = images = videos = None

        actions = sources.get("actions", [])
        states = sources.get("states")

        action_is_pad = sources.get("action_is_pad")
        conversations = sources["conversations"]
        has_actions = len(actions) > 0

        all_input_ids = []
        all_labels = []
        all_pixel_values = []
        all_image_grid_thw = []
        all_second_gird = []
        mam_memory_inputs = None

        # 为 assistant 消息添加空 think 块前缀，确保训练格式与 Qwen3.5 推理一致
        NO_THINK_PREFIX = "<think>\n\n</think>\n\n"

        if has_actions:
            chat_messages = []
            if len(SYSTEM_MESSAGE) > 0:
                chat_messages.append({"role": "system", "content": SYSTEM_MESSAGE})
            for user_input in conversations:
                chat_messages.append(user_input)

            full_text = self.processor.tokenizer.apply_chat_template(
                chat_messages, tokenize=False, add_generation_prompt=False
            )

            # 使用 processor 统一处理文本和图片/视频，确保 image token 正确展开
            extra_kwargs = {}
            if videos is not None:
                extra_kwargs["do_resize"] = False
                extra_kwargs.update(video_kwargs)

            inputs = self.processor(
                text=[full_text],
                images=images if images else None,
                videos=videos if videos else None,
                padding=False,
                return_tensors="pt",
                **extra_kwargs,
            )
            full_input_ids = inputs["input_ids"].squeeze(0)
            full_labels = torch.full_like(full_input_ids, IGNORE_INDEX)
            # Action samples are user-only prompts, so the action suffix should
            # attend to the whole processor-expanded prefix, including all
            # visual patch tokens and the instruction/history token.
            action_attention_mask = torch.ones_like(full_input_ids, dtype=torch.long)
            all_input_ids.append(full_input_ids)
            all_labels.append(full_labels)

            # DEBUG ACTION
            _img_tid = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            _n_img = (full_input_ids == _img_tid).sum().item()
            _has_pv = pixel_key and pixel_key in inputs
            _pv_shape = inputs[pixel_key].shape if _has_pv else None
            _n_images = len(images) if images else 0
            _has_img_in_text = "<|image_pad|>" in full_text
            if _n_img == 0 and _has_pv:
                print(f"[ACTION BUG] img_tokens=0 but has pixel_values! pv={_pv_shape}, "
                      f"n_images={_n_images}, img_in_text={_has_img_in_text}, "
                      f"text[:200]={full_text[:200]}")

            if pixel_key and pixel_key in inputs:
                all_pixel_values.append(inputs[pixel_key])
                all_image_grid_thw.append(inputs[grid_key])
            if "second_per_grid_ts" in inputs:
                all_second_gird.extend(inputs["second_per_grid_ts"])
            mam_memory_inputs = self._process_mam_memory(mam_memory)

        else:
            # --- VQA 分支：用 apply_chat_template 统一处理 ---
            chat_messages = []
            if len(SYSTEM_MESSAGE) > 0:
                chat_messages.append({"role": "system", "content": SYSTEM_MESSAGE})
            for msg in conversations:
                # 给每个 assistant 回复手动加上空 think 块
                if msg["role"] == "assistant":
                    chat_messages.append({
                        "role": "assistant",
                        "content": NO_THINK_PREFIX + msg["content"],
                    })
                else:
                    chat_messages.append(msg)

            full_text = self.processor.tokenizer.apply_chat_template(
                chat_messages, tokenize=False, add_generation_prompt=False
            )

            # 使用 processor 统一处理文本和图片/视频，确保 image token 正确展开
            extra_kwargs = {}
            if videos is not None:
                extra_kwargs["do_resize"] = False
                extra_kwargs.update(video_kwargs)

            inputs = self.processor(
                text=[full_text],
                images=images if images else None,
                videos=videos if videos else None,
                padding=False,
                return_tensors="pt",
                **extra_kwargs,
            )
            full_ids = inputs["input_ids"].squeeze(0)

            # DEBUG VQA
            _img_tid = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            _n_img = (full_ids == _img_tid).sum().item()
            _has_pv = pixel_key and pixel_key in inputs
            _pv_shape = inputs[pixel_key].shape if _has_pv else None
            _n_images = len(images) if images else 0
            if _n_img == 0 and _has_pv:
                _has_img_in_text = "<|image_pad|>" in full_text
                print(f"[VQA BUG] img_tokens=0 but has pixel_values! pv={_pv_shape}, "
                      f"n_images={_n_images}, img_in_text={_has_img_in_text}, "
                      f"text[:300]={full_text[:300]}")

            # 用 token 标记法构建 labels：找到所有 assistant 回复内容区间标记为 LEARN
            labels = self._build_vqa_labels(full_ids)

            if pixel_key and pixel_key in inputs:
                all_pixel_values.append(inputs[pixel_key])
                all_image_grid_thw.append(inputs[grid_key])
            if "second_per_grid_ts" in inputs:
                all_second_gird.extend(inputs["second_per_grid_ts"])

            all_input_ids.append(full_ids)
            all_labels.append(labels)
        
        input_ids = torch.cat(all_input_ids, dim=0).to(torch.long)
        labels = torch.cat(all_labels, dim=0).to(torch.long)
        attention_mask = (input_ids > -1000000).to(torch.long)

        # Build mm_token_type_ids: 0=text, 1=image, 2=video
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == self.image_token_id] = 1
        mm_token_type_ids[input_ids == self.video_token_id] = 2

        data_dict = {
            "input_ids": input_ids,
            "seq_length": input_ids.shape[0],
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
        }


        if not self.args.train_lerobot_only:
            data_dict["labels"] = labels

        if pixel_key and grid_key:
            pixel_values = torch.cat(all_pixel_values, dim=0)
            image_thw = torch.cat(all_image_grid_thw, dim=0)
            data_dict[pixel_key] = pixel_values
            data_dict[grid_key] = image_thw

        if len(all_second_gird) > 0:
            second_gird = all_second_gird
            data_dict["second_per_grid_ts"] = second_gird

        if len(actions) > 0:
            states = torch.stack(states, dim=0).unsqueeze(1)
            actions = torch.stack(actions, dim=0)
            action_is_pad = torch.stack(action_is_pad, dim=0)
            data_dict["states"] = states
            data_dict["actions"] = actions
            data_dict["action_is_pad"] = action_is_pad
            data_dict["action_attention_mask"] = action_attention_mask
            if mam_memory_inputs is not None:
                data_dict.update(mam_memory_inputs)
            names = getattr(getattr(self.args, 'action_target_config', None), 'motion_environments', None)
            if names is not None:
                dataset_idx, _ = self._resolve_lerobot_local_index(local_index)
                repo_id = self.lerobot_dataset._datasets[dataset_idx].repo_id
                if repo_id not in names:
                    raise ValueError(f'Unknown template-prior training environment: {repo_id}')
                data_dict['motion_environment'] = torch.tensor(names.index(repo_id), dtype=torch.long)

        return data_dict

    def _resolve_lerobot_local_index(self, local_index: int) -> tuple[int, int]:
        if local_index >= len(self.lerobot_dataset):
            raise IndexError(f"LeRobot index {local_index} out of bounds.")
        dataset_idx = bisect.bisect_right(self.lerobot_dataset.cumulative_sizes, local_index)
        if dataset_idx == 0:
            sample_idx = local_index
        else:
            sample_idx = local_index - self.lerobot_dataset.cumulative_sizes[dataset_idx - 1]
        return dataset_idx, sample_idx

    def __getitem__(self, i, _allow_fallback: bool = True, _log_errors: bool = True) -> dict[str, torch.Tensor]:
        try:
            return self._getitem_single(i, _allow_fallback=_allow_fallback, _log_errors=_log_errors)
        except Exception as exc:
            if not _allow_fallback:
                raise
            if _log_errors:
                print(f"[DATASET WARN] failed to read sample {i}: {exc}")
            if self._fallback_index is None:
                self._fallback_index = self._find_fallback_index()
            return self.__getitem__(self._fallback_index, _allow_fallback=False, _log_errors=False)

    def info_qwen_vision_fetch(self):
        from qwen_vl_utils import smart_resize

        if not self.lerobot_dataset:
            return

        print(f"Qwen3.5 VL min pixel {self.args.image_min_pixels}, max pixel {self.args.image_max_pixels}")
        # for dataset in self.lerobot_dataset._datasets:
        #     meta_features, video_key = dataset.meta.features, dataset.select_video_keys
        #     for k in video_key:
        #         h, w = meta_features[k]["shape"][0], meta_features[k]["shape"][1]
        #         h_bar, w_bar = smart_resize(
        #             h, w, min_pixels=self.args.image_min_pixels, max_pixels=self.args.image_max_pixels
        #         )
        #         print(f"{dataset.repo_id:<40} | {k:<40} | resize from {h, w} to {h_bar, w_bar} |")


class PackedDataset(Dataset):
    """
    Performs greedy sample packing on a provided dataset. This is done as a single
    preprocessing step before training begins. Shuffling is done outside of this
    class on packed samples as part of the dataloader.

    We may randomly sample some examples from the mini action set to avoid parameter
    tracking issue(lm_head and flow head) during training.
    """

    def __init__(
        self,
        dataset: Dataset,
        pack_length: int = 8192,
        mini_action_set_length: int = 512,
    ) -> None:
        self.dataset = dataset
        self.pack_length = pack_length
        self.packed_indices = []
        self.packed_lengths = []

        self.mini_action_set = []
        self.mini_action_set_length = mini_action_set_length

    def _pack(self) -> None:
        import binpacking

        lengths = self.dataset.lengths
        print(f"packing data with length {len(lengths)} ...")
        grouped_indices = binpacking.to_constant_volume(
            list(enumerate(lengths)),
            self.pack_length,
            weight_pos=1,
        )

        for group in grouped_indices:
            indices = [idx for idx, _ in group]
            length = sum(length for _, length in group)
            self.packed_indices.append(indices)
            self.packed_lengths.append(length)

        mini_action_set = [
            idx
            for idx in range(len(self.dataset.mm_dataset), len(lengths))
            if lengths[idx] < self.mini_action_set_length
        ]
        self.mini_action_set.extend(mini_action_set)
        print(f"* mini action set: {len(self.mini_action_set)}")

    def __len__(self):
        return len(self.packed_indices)

    def __getitem__(self, index: int):
        indices = self.packed_indices[index]
        items = []
        no_actions = True

        for i in indices:
            data = self.dataset[i]
            items.append(data)
            if "actions" in data:
                no_actions = False

        if no_actions and len(self.mini_action_set) > 0:
            select_data = self.dataset[random.choice(self.mini_action_set)]
            select_data["pad_action_example"] = True
            items.append(select_data)
        return items

    @property
    def lerobot_dataset(self):
        return self.dataset.lerobot_dataset

    def info_qwen_vision_fetch(self):
        self.dataset.info_qwen_vision_fetch()


""" Data Collators """


class MultimodaDataCollator(DefaultDataCollator):
    """Collate examples for supervised fine-tuning."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        batch_input_ids = []
        batch_label_ids = []
        batch_pixel_values = []
        batch_pixel_video_values = []
        batch_video_thw = []
        batch_image_thw = []
        batch_second_per_grid_ts = []
        batch_mam_anchor_pixel_values = []
        batch_mam_anchor_grid_thw = []
        batch_mam_anchor_n = []
        batch_mam_anchor_cache_keys = []
        batch_mam_actions = []
        batch_mam_states = []
        batch_mam_delta_states = []
        batch_mam_mask = []
        batch_mam_event_indices = []
        batch_mam_event_mask = []
        batch_mam_seg_start = []
        batch_mam_seg_end = []
        batch_mam_event_anchor_start = []
        batch_mam_event_anchor_end = []

        batch_actions = []
        batch_states = []
        batch_action_is_pad = []
        batch_action_attention_mask = []

        batch_mm_token_type_ids = []
        has_actions_flags = [("actions" in ex) for ex in examples]
        has_labels_flags = [("labels" in ex) for ex in examples]
        if any(has_actions_flags) and not all(has_actions_flags):
            raise ValueError(
                "Mixed batch detected: some examples have actions and some do not. "
                "This breaks branch alignment across ranks."
            )
        if any(has_labels_flags) and not all(has_labels_flags):
            raise ValueError(
                "Mixed batch detected: some examples have labels and some do not. "
                "This breaks label handling and may desync ranks."
            )
        has_mam_memory_flags = [("mam_anchor_pixel_values" in ex) for ex in examples]
        if any(has_mam_memory_flags) and not all(has_mam_memory_flags):
            raise ValueError("Mixed batch detected: only some examples provide MAM memory.")

        is_labels_provided = has_labels_flags[0]
        has_actions = has_actions_flags[0]
        if has_actions:
            examples = [ex for ex in examples if "actions" in ex]

        for example in examples:
            
            keys = example.keys()

            if "pixel_values_videos" in keys:
                batch_pixel_video_values.append(example["pixel_values_videos"])
                batch_video_thw.append(example["video_grid_thw"])
            elif "pixel_values" in keys:
                batch_pixel_values.append(example["pixel_values"])
                batch_image_thw.append(example["image_grid_thw"])
            batch_input_ids.append(example["input_ids"])
            if "mm_token_type_ids" in keys:
                batch_mm_token_type_ids.append(example["mm_token_type_ids"])
            if "action_attention_mask" in keys:
                batch_action_attention_mask.append(example["action_attention_mask"])
            if is_labels_provided:
                batch_label_ids.append(example["labels"])

            if "second_per_grid_ts" in keys:
                batch_second_per_grid_ts.extend(example["second_per_grid_ts"])

            if "actions" in keys:
                batch_actions.append(example["actions"])
                batch_states.append(example["states"])
                batch_action_is_pad.append(example["action_is_pad"])
            if "mam_anchor_pixel_values" in keys:
                batch_mam_anchor_pixel_values.append(example["mam_anchor_pixel_values"])
                batch_mam_anchor_grid_thw.append(example["mam_anchor_grid_thw"])
                batch_mam_anchor_n.append(example["mam_anchor_n"])
                if 'mam_anchor_cache_keys' in example:
                    batch_mam_anchor_cache_keys.append(example['mam_anchor_cache_keys'])
                batch_mam_actions.append(example["mam_history_actions"])
                batch_mam_states.append(example["mam_history_states"])
                batch_mam_delta_states.append(example["mam_history_delta_states"])
                batch_mam_mask.append(example["mam_history_mask"])
                batch_mam_event_indices.append(example["mam_event_indices"])
                batch_mam_event_mask.append(example["mam_event_mask"])
                batch_mam_seg_start.append(example["mam_seg_start"])
                batch_mam_seg_end.append(example["mam_seg_end"])
                batch_mam_event_anchor_start.append(example["mam_event_anchor_start"])
                batch_mam_event_anchor_end.append(example["mam_event_anchor_end"])

        input_ids = pad_sequence(batch_input_ids, padding_side="right", padding_value=self.pad_token_id)
        attention_mask = input_ids != self.pad_token_id

        data_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if len(batch_mm_token_type_ids) > 0:
            data_dict["mm_token_type_ids"] = pad_sequence(
                batch_mm_token_type_ids, padding_side="right", padding_value=0
            )

        if len(batch_action_attention_mask) > 0:
            data_dict["action_attention_mask"] = pad_sequence(
                batch_action_attention_mask, padding_side="right", padding_value=0
            )

        if is_labels_provided:
            labels = pad_sequence(batch_label_ids, padding_side="right", padding_value=IGNORE_INDEX)
            data_dict["labels"] = labels

        if len(batch_pixel_values) > 0:
            pixel_values = torch.cat(batch_pixel_values, dim=0)
            image_thw = torch.cat(batch_image_thw, dim=0)
            data_dict["pixel_values"] = pixel_values
            data_dict["image_grid_thw"] = image_thw

        if len(batch_pixel_video_values) > 0:
            pixel_video_values = torch.cat(batch_pixel_video_values, dim=0)
            video_thw = torch.cat(batch_video_thw, dim=0)
            data_dict["pixel_values_videos"] = pixel_video_values
            data_dict["video_grid_thw"] = video_thw

        if len(batch_mam_anchor_pixel_values) > 0:
            # Anchor frames vary per sample (≤ 2·M_max). Concatenate the flat
            # patch dim like the main pixel_values; per-sample anchor count is
            # tracked in mam_anchor_n so the model can split features per sample.
            data_dict["mam_anchor_pixel_values"] = torch.cat(batch_mam_anchor_pixel_values, dim=0)
            data_dict["mam_anchor_grid_thw"] = torch.cat(batch_mam_anchor_grid_thw, dim=0)
            data_dict["mam_anchor_n"] = torch.stack(batch_mam_anchor_n, dim=0)
            if batch_mam_anchor_cache_keys:
                if len(batch_mam_anchor_cache_keys) != len(examples):
                    raise ValueError('Mixed cached/noncached anchor samples')
                data_dict['mam_anchor_cache_keys'] = pad_sequence(batch_mam_anchor_cache_keys,
                    padding_side='right', padding_value=-1)
            data_dict["mam_history_actions"] = torch.stack(batch_mam_actions, dim=0)
            data_dict["mam_history_states"] = torch.stack(batch_mam_states, dim=0)
            data_dict["mam_history_delta_states"] = torch.stack(batch_mam_delta_states, dim=0)
            data_dict["mam_history_mask"] = torch.stack(batch_mam_mask, dim=0)
            data_dict["mam_event_indices"] = torch.stack(batch_mam_event_indices, dim=0)
            data_dict["mam_event_mask"] = torch.stack(batch_mam_event_mask, dim=0)
            data_dict["mam_seg_start"] = torch.stack(batch_mam_seg_start, dim=0)
            data_dict["mam_seg_end"] = torch.stack(batch_mam_seg_end, dim=0)
            data_dict["mam_event_anchor_start"] = torch.stack(batch_mam_event_anchor_start, dim=0)
            data_dict["mam_event_anchor_end"] = torch.stack(batch_mam_event_anchor_end, dim=0)

        if len(batch_second_per_grid_ts) > 0:
            data_dict["second_per_grid_ts"] = batch_second_per_grid_ts

        if len(batch_actions) > 0:
            actions = torch.cat(batch_actions, dim=0)
            states = torch.cat(batch_states, dim=0)
            action_is_pad = torch.cat(batch_action_is_pad, dim=0)  # (b s)

            data_dict["actions"] = actions
            data_dict["states"] = states
            data_dict["action_is_pad"] = action_is_pad
            environments = [ex.get('motion_environment') for ex in examples]
            if any(value is not None for value in environments):
                if any(value is None for value in environments):
                    raise ValueError('Mixed template-prior environment metadata in batch')
                data_dict['motion_environment'] = torch.stack(environments)
        return data_dict


class MultimodaPackedDataCollator(DefaultDataCollator):
    """Collate features for supervised fine-tuning."""

    def __init__(
        self,
        *args,
        return_position_ids=True,
        separator_id=-100,
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )
        self.return_position_ids = return_position_ids
        self.separator_id = separator_id

    def __call__(self, features, return_tensors=None, separator_id=None):
        return_tensors = return_tensors or self.return_tensors
        separator_id = separator_id or self.separator_id
        is_labels_provided = "labels" in features[0][0]

        batch_input_ids = []
        batch_label_ids = []
        batch_pixel_values = []
        batch_pixel_video_values = []
        batch_video_thw = []
        batch_image_thw = []
        batch_second_per_grid_ts = []

        batch_actions = []
        batch_states = []
        batch_action_is_pad = []
        batch_action_attention_mask = []

        batch_position_ids = []
        padded_action_example = False

        for examples in features:
            if examples[-1].get("pad_action_example"):
                if padded_action_example:  # only add one action example to avoid OOM
                    examples.pop(-1)
                padded_action_example = True

            for example in examples:
                keys = example.keys()
                batch_input_ids.append(example["input_ids"])
                batch_position_ids.append(torch.arange(len(example["input_ids"])))

                if "pixel_values_videos" in keys:
                    batch_pixel_video_values.append(example["pixel_values_videos"])
                    batch_video_thw.append(example["video_grid_thw"])

                elif "pixel_values" in keys:
                    batch_pixel_values.append(example["pixel_values"])
                    batch_image_thw.append(example["image_grid_thw"])

                if is_labels_provided:
                    batch_label_ids.append(example["labels"])
                if "action_attention_mask" in keys:
                    batch_action_attention_mask.append(example["action_attention_mask"])

                if "second_per_grid_ts" in keys:
                    batch_second_per_grid_ts.extend(example["second_per_grid_ts"])

                if "actions" in keys:
                    batch_actions.append(example["actions"])
                    batch_states.append(example["states"])
                    batch_action_is_pad.append(example["action_is_pad"])

        data_dict = {
            "input_ids": torch.cat(batch_input_ids, dim=0).unsqueeze(0),  # (b=1, s)
            "packed_position_ids": batch_position_ids,
        }
        if is_labels_provided:
            data_dict["labels"] = torch.cat(batch_label_ids, dim=0).unsqueeze(0)  # (b=1, s)
        if len(batch_action_attention_mask) > 0:
            data_dict["action_attention_mask"] = torch.cat(batch_action_attention_mask, dim=0).unsqueeze(0)

        if len(batch_pixel_values) > 0:
            pixel_values = torch.cat(batch_pixel_values, dim=0)
            image_thw = torch.cat(batch_image_thw, dim=0)
            data_dict["pixel_values"] = pixel_values
            data_dict["image_grid_thw"] = image_thw

        if len(batch_pixel_video_values) > 0:
            pixel_video_values = torch.cat(batch_pixel_video_values, dim=0)
            video_thw = torch.cat(batch_video_thw, dim=0)
            data_dict["pixel_values_videos"] = pixel_video_values
            data_dict["video_grid_thw"] = video_thw

        if len(batch_second_per_grid_ts) > 0:
            data_dict["second_per_grid_ts"] = batch_second_per_grid_ts

        if len(batch_actions) > 0:
            actions = torch.cat(batch_actions, dim=0)
            states = torch.cat(batch_states, dim=0)
            action_is_pad = torch.cat(batch_action_is_pad, dim=0)  # (b s)

            data_dict["actions"] = actions
            data_dict["states"] = states
            data_dict["action_is_pad"] = action_is_pad
            # del data_dict["labels"]
        return data_dict


def  make_supervised_data_module(processor, args: TrainPipelineConfig):
    """build datasets and collator"""
    dataset = MultimodaLeRobotDataset(args=args, processor=processor)
    if args.pack_dataset:
        dataset = PackedDataset(dataset, args.max_packed_length, args.mini_action_set_length)
        data_collator = MultimodaPackedDataCollator()
    else:
        data_collator = MultimodaDataCollator(pad_token_id=processor.tokenizer.pad_token_id)

    # eval dataset: read eval_lerobot_datasets from yaml (if any)
    eval_dataset = None
    if args.data_path and args.data_path.endswith(".yaml"):
        eval_configs = DataConfig.from_yaml(args.data_path)
        if eval_configs.eval_lerobot_datasets:
            eval_data_configs = DataConfig(
                lerobot_datasets=eval_configs.eval_lerobot_datasets,
                mm_datasets=[],
            )
            eval_dataset = MultimodaLeRobotDataset(
                args=args, processor=processor, data_configs=eval_data_configs
            )

    return {"train_dataset": dataset, "eval_dataset": eval_dataset, "data_collator": data_collator}



""" Helper Functions """


def pad_sequence(sequences, padding_side="right", padding_value=0):
    assert padding_side in ["right", "left"]
    max_size = sequences[0].size()
    trailing_dims = max_size[1:]
    max_len = max(len(seq) for seq in sequences)
    batch_size = len(sequences)
    output = sequences[0].new_full((batch_size, max_len) + trailing_dims, padding_value)
    for i, seq in enumerate(sequences):
        length = seq.size(0)
        if padding_side == "right":
            output.data[i, :length] = seq
        else:
            output.data[i, -length:] = seq
    return output


def get_image_info(image_path, min_pixel, max_pixel, width, height,image_patch_size):
    content = {"type": "image", "image": image_path, "min_pixels": min_pixel, "max_pixels": max_pixel}

    if width is not None and height is not None:
        content["resized_width"] = width
        content["resized_height"] = height

    messages = [{"role": "user", "content": [content]}]

    image_input, _ = process_vision_info(messages, image_patch_size=image_patch_size)
    return image_input[0]


def get_video_info(video_path, min_pixels, max_pixels, width, height, fps):
    content = {
        "type": "video",
        "video": video_path,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "min_frames": 30,
        "max_frames": 60,
        "fps": fps,
    }

    if width is not None and height is not None:
        content["resized_width"] = width
        content["resized_height"] = height
    messages = [{"role": "user", "content": [content]}]

    _, video_input, video_kwargs = process_vision_info(messages, return_video_kwargs=True)

    return video_input[0], video_kwargs
