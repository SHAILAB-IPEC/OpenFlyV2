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

"""This module provides custom LeRobot dataset implementations that extend the v2.1 reader in `data.lerobot_compat`.

The `LeRobotDataset` class adds features such as:
- Subtask training modes.
- Selection of specific video, state, and action keys.
- Dataset weighting for sampling.
- Delta action calculation.
- State and action normalization.

The `MultiLeRobotDataset` class is a wrapper for loading and combining multiple `LeRobotDataset` instances,
potentially from different repositories. It supports parallel data loading to speed up the process.
"""

import bisect
import multiprocessing
import os
import random
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
import json
import datasets
import torch
from datasets import load_dataset
from torch.utils.data import ConcatDataset
from tqdm import tqdm
import numpy as np
from data.lerobot_compat import (
    ACTION,
    HF_LEROBOT_HOME,
    OBS_STATE,
    LeRobotDataset as BaseLeRobotDataset,
    LeRobotDatasetMetadata,
    NormalizationMode,
    Normalize,
    hf_transform_to_torch,
    serialize_dict,
    stack_hf_values as _stack_hf_values,
)
from data.schema import LerobotConfig
from data.transforms import dataset_to_policy_features


"""lerobot datasets"""
def scale_json_boxes(bbox_2d):

    abs_x1 = int(bbox_2d[0]  * 1000)
    abs_y1 = int(bbox_2d[1]  * 1000)
    abs_x2 = int((bbox_2d[0] + bbox_2d[2])  * 1000)
    abs_y2 = int((bbox_2d[1] + bbox_2d[3])  * 1000)
    return f"[{abs_x1}, {abs_y1}, {abs_x2}, {abs_y2}]"

class LeRobotDataset(BaseLeRobotDataset):
    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        episodes_path: str | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        force_cache_sync: bool = False,
        download_videos: bool = True,
        video_backend: str | None = None,
        # custom features
        state_mode: str = "MEAN_STD",
        select_video_keys: list[str] | None = None,
        select_state_keys: list[str] | None = None,
        select_action_keys: list[str] | None = None,
        train_subtask: str | None = None,  # ["cumulate", "mixture:0.5", "true"]
        delta_action: bool = False,
        effector_indices: list[int] | None = None,
        weight: float | None = None,
        chunk_size: int = 32,
        history_size: int = 0,
        history_sampling: str = "memory_curve",
        include_history_actions: bool = False,
        reset_sample_rate: bool = False,
    ):
        # episodes_path is used in load_hf_dataset; store it explicitly
        if episodes_path is not None:
            self.episodes_path = episodes_path
            with open(episodes_path, 'r') as f:
                episodes = json.load(f)
        # Preserve an explicit YAML `episodes` selection when no file overrides
        # it. Resetting it here silently loads the full train/validation corpus.
        self.history_size = history_size
        self.history_sampling = history_sampling
        self.include_history_actions = include_history_actions
        self.chunk_size = chunk_size
        self.reset_sample_rate = reset_sample_rate
        super().__init__(
            repo_id=repo_id,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerance_s=tolerance_s,
            video_backend=video_backend,
        )
        # set weight for the dataset
        self.set_weight(weight)

        # remove unused features for efficiency
        self.set_feature_keys(select_video_keys, select_state_keys, select_action_keys)

        # set delta action mode
        self.set_delta_action(delta_action, effector_indices)

        # set nomalizer for multiple datasets
        self.set_normalization(state_mode)

        # calculate substake indices
        self.set_train_subtask(train_subtask)

        # set episode from index
        self.get_episode_from_index(episodes)

    def set_train_subtask(self, train_subtask: str | None = None):
        """set train subtask mode for lerobot dataset"""
        self.train_subtask = train_subtask
        if train_subtask is None:
            return

        # calculate the start and end indices of each episode
        task_sizes = {}
        try:
            for _, ep in self.meta.episodes.items():
                task_sizes[ep["episode_index"]] = [item["end_frame"] for item in ep["action_config"]]
        except Exception as e:
            print(f"[warn] {self.repo_id} failed to calculate episode subtask cumulate: {e}")
            self.train_subtask = None

        self.task_sizes = task_sizes
        print(f"* set train_subtask {self.train_subtask} for {self.repo_id}")

    def set_feature_keys(self, video_keys=None, state_keys=None, action_keys=None):
        """select video, state and action keys from the dataset"""
        self.select_video_keys = video_keys or self.meta.video_keys
        self.select_state_keys = state_keys or [x for x in self.meta.features if x.startswith(OBS_STATE)]
        self.select_action_keys = action_keys or [x for x in self.meta.features if x.startswith(ACTION)]
        self.select_feature_keys = self.select_video_keys + self.select_state_keys + self.select_action_keys
        self.select_action_is_pad_keys = [f"{k}_is_pad" for k in self.select_action_keys]

    def set_weight(self, weight: float | None):
        """set weight for lerobot dataset"""
        self.weight = weight
        if weight is not None:
            self._num_frames_weight = int(self.num_frames * weight)
            print(
                f"* set weight {weight} for {self.repo_id}, num_frames: {self.num_frames} -> {self._num_frames_weight}"
            )
        else:
            self._num_frames_weight = self.num_frames

    def set_delta_action(self, delta_action: bool, effector_indices: list[int] | None = None):
        """set delta action mode for lerobot dataset"""
        self.delta_action = delta_action
        self.effector_indices = effector_indices or []

        if not delta_action:
            return

        import numpy as np

        print(f"* set delta action mode for {self.repo_id} ...")

        acum_idx = 0
        cumulative_lengths = self.episode_data_index["to"]
        for k in self.select_action_keys:
            action = _stack_hf_values(self.hf_dataset[k]).numpy()
            if action.ndim == 1:
                action = action[:, None]
            delta_action = np.diff(action, axis=0)

            delta_action = np.concatenate([delta_action, delta_action[-1:]], axis=0)
            for end_idx in cumulative_lengths:
                delta_action[end_idx - 1] = delta_action[end_idx - 2]

            # set effector indices
            dim = action.shape[-1]
            mask = np.array([False] * dim)
            for i in self.effector_indices:
                idx = i - acum_idx
                if 0 <= idx < dim:
                    mask[idx] = True
            delta_action[:, mask] = action[:, mask]
            acum_idx += dim

            # update hf dataset, only list with numpy is supported
            self.hf_dataset = self.hf_dataset.remove_columns(k)
            self.hf_dataset = self.hf_dataset.add_column(k, list(delta_action.squeeze()))

            self.meta.stats[k]["min"] = delta_action.min(0)
            self.meta.stats[k]["max"] = delta_action.max(0)
            self.meta.stats[k]["mean"] = delta_action.mean(0)
            self.meta.stats[k]["std"] = delta_action.std(0)

    def set_normalization(self, state_mode: str = "MEAN_STD"):
        """set normalization mode for lerobot dataset"""
        self.state_mode = state_mode
        features = dataset_to_policy_features(self._features)
        mapping = {"STATE": NormalizationMode(state_mode), "ACTION": NormalizationMode(state_mode)}
        self.normalizer = Normalize(features, mapping, self._stats)

    def get_episode_from_index(self, episodes: list[int] | None = None):
        """
        episodes: list of episode indices
        """
        if episodes is None:
            self.episode_from_index = None
        else:
            self.episode_from_index = {ep_idx: i for i, ep_idx in enumerate(episodes)}

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
        if self.episodes is None:
            path = str(self.root / "data")
            hf_dataset = load_dataset("parquet", data_dir=path, split="train", keep_in_memory=False)
        else:
            files = [str(self.root / self.meta.get_data_file_path(ep_idx)) for ep_idx in self.episodes]
            hf_dataset = load_dataset("parquet", data_files=files, split="train", keep_in_memory=False)
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    def _get_query_timestamps(
        self,
        current_ts: float,
        query_indices: dict[str, list[int]] | None = None,
    ) -> dict[str, list[float]]:
        query_timestamps = {}
        for key in self.select_video_keys:
            if query_indices is not None and key in query_indices:
                timestamps = self.hf_dataset[query_indices[key]]["timestamp"]
                query_timestamps[key] = _stack_hf_values(timestamps).tolist()
            else:
                query_timestamps[key] = [current_ts]
        return query_timestamps

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        return {
            key: _stack_hf_values(self.hf_dataset[q_idx][key])
            for key, q_idx in query_indices.items()
            if key not in self.meta.video_keys
        }

    def __len__(self):
        return self._num_frames_weight
    
    def dual_anchor_sampling(self,start_id: int, current_id: int, N: int, decay_scale: float = None):
        """
        双锚点概率采样（相对偏移量版）
        
        Args:
            start_id: 起始帧ID
            current_id: 当前帧ID（必须为0点）
            N: 需要的历史帧数（不包含当前帧）
            decay_scale: 衰减系数，默认为区间长度的1/3
        
        Returns:
            np.ndarray: 相对于current_id的偏移量，已排序（严格小于0）
                    例如: [-100, -77, -54, -30, -16, -10, -2]
                    含义: 起点(-100), 中间历史(-77,-54...), 最近历史(-2)
        """
        if N < 1 or start_id > current_id:
            raise ValueError("参数错误: N>=1 且 start_id <= current_id")
        
        # # 没有历史帧可用时，直接返回 [-N, ..., -1]，后续会被 clamp+pad
        # if start_id == current_id:
        #     return np.arange(-N, 0)
        
        # 只采样历史帧（不包含 current_id）
        total_len = current_id - start_id  # 历史长度
        if N > total_len:
            # 历史长度不足，直接返回 [-N, ..., -1]，后续会被 clamp+pad
            return np.arange(-N, 0)
        
        if decay_scale is None:
            decay_scale = total_len / 3.0
        
        # 历史候选帧 [start_id, current_id)
        middle = np.arange(start_id + 1, current_id)
        weights = np.exp(-(current_id - middle) / decay_scale)
        weights = weights / weights.sum()
        
        # 采样 N-1 个中间帧，再加上起始帧，一共 N 个历史帧（均小于 current_id）
        selected_middle = np.random.choice(middle, size=N-1, replace=False, p=weights)
        result = np.concatenate([[start_id], selected_middle]) - current_id
        
        return np.sort(result)

    def reset_vision_indices(self, idx: int, delta_indices: dict = None, ep_start: int = 0):
        if delta_indices is None:
            delta_indices = self.delta_indices
        if delta_indices is None:
            return None

        delta_indices = {k: list(v) for k, v in delta_indices.items()}

        if self.history_size > 0:
            if self.history_sampling == "recent":
                history_deltas = np.arange(-self.history_size, 0)
            elif self.history_sampling == "random":
                total_len = idx - ep_start
                if self.history_size > total_len:
                    history_deltas = np.arange(-self.history_size, 0)
                else:
                    candidates = np.arange(ep_start, idx)
                    history_deltas = np.sort(
                        np.random.choice(candidates, size=self.history_size, replace=False) - idx
                    )
            else:
                history_deltas = self.dual_anchor_sampling(ep_start, idx, self.history_size)
            history_deltas = [int(d) for d in history_deltas]
            for key in self.select_video_keys:
                delta_indices[key] = history_deltas + [0]

            if self.include_history_actions:
                history_action_deltas = list(range(int(ep_start.item()) - idx, 0))
                if len(history_action_deltas) == 0:
                    history_action_deltas = [-1]
                for key in self.select_action_keys:
                    base = delta_indices.get(key)
                    if base is None:
                        base = list(range(0, self.chunk_size))
                    delta_indices[key] = history_action_deltas + list(base)

        # MAM anchor merge: prepend anchor deltas so a single pyav pass fetches
        # (anchors + optional history + current) in one video decode. The
        # caller sets ``self._mam_extra_video_deltas`` for the duration of one
        # ``__getitem__`` call; ``post_process`` splits the anchors back off.
        mam_extra = getattr(self, "_mam_extra_video_deltas", None)
        if mam_extra:
            mam_extra_list = [int(d) for d in mam_extra]
            for key in self.select_video_keys:
                base = delta_indices.get(key, [0])
                delta_indices[key] = list(mam_extra_list) + list(base)

        return delta_indices
        
        

    def convert2xyxy(self, boxes):
        if len(boxes.shape) == 1:
            boxes = boxes.unsqueeze(0)
        boxes = boxes.clone()
        boxes[:, 2] = boxes[:, 0] + boxes[:, 2]
        boxes[:, 3] = boxes[:, 1] + boxes[:, 3]
        return boxes
    
    def apply_training_noise(self, boxes, boxes_is_pad):
        #  boxes is a tensor of shape (T, 4)
        #  boxes_is_pad is a tensor of shape (T, 1)
        #  we need to apply training noise to the boxes

        return boxes, boxes_is_pad
    
    def _get_query_indices(
        self, idx: int, ep_idx: int, delta_indices: dict = None,
    ) -> tuple[dict[str, list[int | bool]]]:
        if self.episode_from_index is not None:
            ep_idx = self.episode_from_index[ep_idx]
        ep_start = self.episode_data_index["from"][ep_idx]
        ep_end = self.episode_data_index["to"][ep_idx]

        delta_indices = delta_indices or self.delta_indices
        
        delta_indices = self.reset_vision_indices(idx, delta_indices, ep_start)
        query_indices = {
            key: [max(ep_start.item(), min(ep_end.item() - 1, idx + delta)) for delta in delta_idx]
            for key, delta_idx in delta_indices.items()  # {"action": [0-50)}
        }
        padding = {  # Pad values outside of current episode range
            f"{key}_is_pad": torch.BoolTensor(
                [(idx + delta < ep_start.item()) | (idx + delta >= ep_end.item()) for delta in delta_idx]
            )
            for key, delta_idx in delta_indices.items()
        }
        return query_indices, padding

    
    
    
    #
    # def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
    #     """带磁盘缓存的视频解码，首次解码后缓存为 .pt，后续直接读取。"""
    #     import tempfile
    #     from lerobot.datasets.video_utils import decode_video_frames
    #
    #     cache_dir = self.FRAME_CACHE_DIR / self.repo_id.replace("/", "_")
    #     cache_dir.mkdir(parents=True, exist_ok=True)
    #
    #     item = {}
    #     for vid_key, query_ts in query_timestamps.items():
    #         frames = []
    #         missing_indices = []
    #         missing_ts = []
    #
    #         for i, ts in enumerate(query_ts):
    #             cache_path = cache_dir / f"{vid_key}_{ep_idx}_{ts:.4f}.pt"
    #             if cache_path.exists():
    #                 try:
    #                     frames.append(torch.load(cache_path, map_location="cpu", weights_only=True))
    #                     continue
    #                 except Exception:
    #                     cache_path.unlink(missing_ok=True)
    #             frames.append(None)
    #             missing_indices.append(i)
    #             missing_ts.append(ts)
    #
    #         if missing_ts:
    #             video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
    #             decoded = decode_video_frames(video_path, missing_ts, self.tolerance_s, self.video_backend)
    #             if decoded.dim() == 3:
    #                 decoded = decoded.unsqueeze(0)
    #             for j, idx_in_frames in enumerate(missing_indices):
    #                 frame = decoded[j]
    #                 cache_path = cache_dir / f"{vid_key}_{ep_idx}_{query_ts[idx_in_frames]:.4f}.pt"
    #                 fd, tmp_path = tempfile.mkstemp(dir=cache_dir, suffix=".pt.tmp")
    #                 try:
    #                     torch.save(frame, tmp_path)
    #                     os.replace(tmp_path, cache_path)
    #                 except Exception:
    #                     os.unlink(tmp_path)
    #                 finally:
    #                     os.close(fd)
    #                 frames[idx_in_frames] = frame
    #
    #         stacked = torch.stack(frames)
    #         item[vid_key] = stacked.squeeze(0)
    #
    #     return item

    def __getitem__(self, idx, delta_indices: dict = None) -> dict:
        if self.weight is not None:
            idx = random.randint(0, self.num_frames - 1)

        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()
        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx, delta_indices)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val

        if len(self.meta.video_keys) > 0:
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            video_frames = self._query_videos(query_timestamps, ep_idx)
            item = {**video_frames, **item}

        # if self.image_transforms is not None:
        #     # print(self.image_transforms)
        #     for cam in self.select_video_keys:
        #         item[cam] = self.image_transforms(item[cam])

        task_idx = item["task_index"].item()
        if self.train_subtask and len(self.task_sizes[ep_idx]) > 0:
            try:
                if self.train_subtask == "cumulate":
                    task_text = " ".join(
                        [item["action_text"] for item in self.meta.episodes[ep_idx]["action_config"]]
                    )
                else:
                    sub_idx = bisect.bisect_right(self.task_sizes[ep_idx], item["frame_index"])
                    sub_idx = min(sub_idx, len(self.task_sizes[ep_idx]) - 1)
                    task_text = self.meta.episodes[ep_idx]["action_config"][sub_idx]["action_text"]

                    if self.train_subtask.startswith("mixture"):
                        global_text = self.meta.tasks[task_idx]
                        w = float(self.train_subtask.split(":")[-1])
                        # random select from [global_text, subtask_text]
                        task_text = random.choices([task_text, global_text], weights=[w, 1 - w])[0]

            except Exception as e:
                print(f"[warn] {self.repo_id} failed to get subtask {idx} / {len(self.hf_dataset)}: {e}")
                task_text = self.meta.tasks[task_idx]

        else:
            task_text = self.meta.tasks[task_idx]

        item["observation.boxes"] = self.convert2xyxy(item["observation.boxes"])
        # task_text_new = f' Landmark:{item["caption"]} <|visual_grounding|> Instruction:{task_text}; <|history_token|>'
        task_text_new = f'Instruction:{item["caption"]}; <|history_token|>'

        item["task"] = task_text_new

        item['box'] = item["observation.boxes"][-1]
        
        if item['box'].max() > 0.0:
            item['box_conf'] = (1.0 - torch.rand(1) * 0.2).item()  # 转为标量
        else:
            item['box_conf'] = 0.0

        return self.post_process(item)

    @property
    def _stats(self) -> datasets.Features:
        return {k: self.meta.stats[k] for k in (self.select_state_keys + self.select_action_keys)}

    @property
    def _features(self) -> dict[str, dict]:
        return {k: self.meta.features[k] for k in self.select_feature_keys}
    
    
    def normalize_conditions(self, item, normalized=None):
        """Match navigation MIN_MAX for state/history, independently of targets."""
        normalized = self.normalizer(item) if normalized is None else normalized
        config = getattr(self, "action_target_config", None)
        if getattr(config, "conditioning_normalization", "legacy_dataset") != "runtime_env":
            return normalized
        result = dict(normalized)
        for key in self.select_action_keys + self.select_state_keys:
            raw = item[key].float()
            stats = self._stats[key]
            lo = torch.as_tensor(stats['min'], device=raw.device, dtype=torch.float32)
            hi = torch.as_tensor(stats['max'], device=raw.device, dtype=torch.float32)
            span = torch.where(hi > lo, hi - lo, torch.ones_like(hi))
            value = (raw - lo) / span * 2 - 1 if key in self.select_action_keys else 2 * (raw - lo) / span - 1
            result[key] = torch.where(hi > lo, value, torch.zeros_like(raw)).clamp(-1, 1)
        return result

    def post_process(self, item: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        target_config = getattr(self, "action_target_config", None)
        # 选择需要归一化的字段：select_feature_keys 和 select_action_is_pad_keys
        keys_to_normalize = self.select_feature_keys + self.select_action_is_pad_keys 
        # keys_to_keep = ['task', 'history_states', 'history_boxes', 'history_boxes_conf', 'history_mask','box', 'box_conf']
        keys_to_keep = ['task','box', 'box_conf']
        video_pad_keys = [f"{k}_is_pad" for k in self.select_video_keys]

        # 生成一个只包含需要归一化字段的字典
        item_to_normalize = {k: item[k] for k in keys_to_normalize}

        # 对需要归一化的部分进行归一化
        legacy_normalized = self.normalizer(item_to_normalize)
        legacy_targets = None
        if getattr(target_config, "conditioning_normalization", "legacy_dataset") == "runtime_env":
            legacy_targets = {key: legacy_normalized[key][-self.chunk_size:].clone() for key in self.select_action_keys}
        item_to_normalize = self.normalize_conditions(item_to_normalize, normalized=legacy_normalized)

        item_to_return = {**item_to_normalize, **{k: item[k] for k in keys_to_keep}}
        for k in video_pad_keys:
            if k in item:
                item_to_return[k] = item[k]

        # MAM anchor merge: peel the leading N anchor frames off the video
        # tensor(s) before the history split. Number of prepended anchor
        # deltas is stashed on ``self._mam_extra_video_deltas`` by the caller.
        mam_extra = getattr(self, "_mam_extra_video_deltas", None)
        n_anchor = len(mam_extra) if mam_extra else 0
        if n_anchor > 0:
            for key in self.select_video_keys:
                if key in item_to_return and isinstance(item_to_return[key], torch.Tensor):
                    frames = item_to_return[key]
                    if frames.dim() == 4 and frames.shape[0] > n_anchor:
                        item_to_return["__mam_anchor_frames"] = frames[:n_anchor]
                        item_to_return[key] = frames[n_anchor:]
                pad_key = f"{key}_is_pad"
                if pad_key in item_to_return and isinstance(item_to_return[pad_key], torch.Tensor):
                    pad_seq = item_to_return[pad_key]
                    if pad_seq.dim() >= 1 and pad_seq.shape[0] > n_anchor:
                        item_to_return[pad_key] = pad_seq[n_anchor:]

        # Split history sequences after normalization so history_actions reuse action stats.
        if self.history_size > 0:
            for key in self.select_video_keys:
                if key in item_to_return and isinstance(item_to_return[key], torch.Tensor) and item_to_return[key].dim() == 4:
                    item_to_return["observation.history_images"] = item_to_return[key][:-1]
                    item_to_return[key] = item_to_return[key][-1]
                pad_key = f"{key}_is_pad"
                if pad_key in item_to_return and isinstance(item_to_return[pad_key], torch.Tensor):
                    pad_seq = item_to_return[pad_key]
                    if pad_seq.shape[0] >= 1:
                        item_to_return["observation.history_images_is_pad"] = pad_seq[:-1]
                        item_to_return.pop(pad_key, None)

            history_actions_parts = []
            history_pad_parts = []
            for key in self.select_action_keys:
                if key in item_to_return:
                    seq = item_to_return[key]
                    if isinstance(seq, torch.Tensor):
                        history_len = max(int(seq.shape[0]) - self.chunk_size, 0)
                    else:
                        history_len = 0
                    if history_len > 0:
                        history_actions_parts.append(seq[:history_len])
                        item_to_return[key] = seq[history_len:]
                pad_key = f"{key}_is_pad"
                if pad_key in item_to_return:
                    pad_seq = item_to_return[pad_key]
                    if isinstance(pad_seq, torch.Tensor):
                        history_len = max(int(pad_seq.shape[0]) - self.chunk_size, 0)
                    else:
                        history_len = 0
                    if history_len > 0:
                        history_pad_parts.append(pad_seq[:history_len])
                        item_to_return[pad_key] = pad_seq[history_len:]

            if history_actions_parts:
                item_to_return["history_actions"] = torch.cat(history_actions_parts, dim=-1)
            if history_pad_parts:
                item_to_return["history_actions_is_pad"] = torch.stack(history_pad_parts, dim=0).any(dim=0)

        if legacy_targets is not None:
            item_to_return.update(legacy_targets)
        return item_to_return


class MultiLeRobotDataset(torch.utils.data.Dataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`.
    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    def __init__(
        self,
        data_configs: list[LerobotConfig],
        state_mode: str = "MEAN_STD",
        image_transforms: Callable | None = None,
        download_videos: bool = True,
        video_backend: str | None = None,
        chunk_size: int = 32,
        history_size: int = 0,
        history_sampling: str = "memory_curve",
        include_history_actions: bool = False,
        reset_sample_rate: bool = False,
        **kwargs: Any,
    ):
        self.data_configs = data_configs
        self.chunk_size = chunk_size
        self.disabled_features = set()

        # load lerobot datasets
        num_processes = int(os.environ.get("DATASET_NUM_PROCESSES", 8))
        print(f"* load {len(data_configs)} lerobot datasets with {num_processes} processes ...")
        fn = partial(
            _load_single_lerobot_dataset,
            data_configs=self.data_configs,
            image_transforms=image_transforms,
            download_videos=download_videos,
            # video_backend='torchcodec',
            video_backend=video_backend,
            chunk_size=chunk_size,
            history_size=history_size,
            history_sampling=history_sampling,
            include_history_actions=include_history_actions,
            reset_sample_rate=reset_sample_rate,
        )
        if num_processes <= 1:
            datasets = [
                fn(idx)
                for idx in tqdm(
                    range(len(data_configs)),
                    total=len(data_configs),
                    desc="Loading lerobot datasets",
                )
            ]
        else:
            # ``fork`` after CUDA init deadlocks the pool workers on the first
            # torch/CUDA touch (classic PyTorch fork-safety issue). When this
            # code runs under DeepSpeed/DDP the model is already on GPU by the
            # time the dataset is built, so we must use ``spawn``.
            ctx = multiprocessing.get_context("spawn")
            pool = ctx.Pool(processes=num_processes)
            try:
                datasets = list(
                    tqdm(
                        pool.imap(fn, range(len(data_configs))),
                        total=len(data_configs),
                        desc="Loading lerobot datasets",
                    )
                )
            finally:
                pool.close()
                pool.join()

        self._datasets = [ds for ds in datasets if ds is not None]
        if not self._datasets:
            raise RuntimeError(
                f"All {len(data_configs)} lerobot datasets failed to load. "
                f"Check dataset paths and HF_HUB_OFFLINE/network settings."
            )
        self.repo_ids = [ds.repo_id for ds in self._datasets]
        print(f"successfully load dataset {len(self.repo_ids)}/{len(data_configs)}:\n{self.repo_ids} ")
# class MultiLeRobotDataset(BaseMultiLeRobotDataset):
#     """A dataset consisting of multiple underlying `LeRobotDataset`.
#     The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
#     structure of `LeRobotDataset`.
#     """

#     def __init__(
#         self,
#         data_configs: list[LerobotConfig],
#         state_mode: str = "MEAN_STD",
#         image_transforms: Callable | None = None,
#         download_videos: bool = True,
#         video_backend: str | None = None,
#         chunk_size: int = 32,
#         history_size: int = 0,
#         reset_sample_rate: bool = False,
#         **kwargs: Any,
#     ):
#         self.data_configs = data_configs
#         self.chunk_size = chunk_size
#         self.disabled_features = set()

#         # load lerobot datasets (single-threaded version)
#         print(f"* load {len(data_configs)} lerobot datasets ...")
#         datasets = []
#         for i in range(len(data_configs)):
#             fn = _load_single_lerobot_dataset(
#                 idx=i,
#                 data_configs=self.data_configs,
#                 image_transforms=image_transforms,
#                 download_videos=download_videos,
#                 video_backend=video_backend,
#                 chunk_size=chunk_size,
#                 history_size=history_size,
#                 reset_sample_rate=reset_sample_rate,
#             )
#             datasets.append(fn)  # Append the dataset to the list

#         self._datasets = [ds for ds in datasets if ds is not None]
#         self.repo_ids = [ds.repo_id for ds in self._datasets]
#         print(f"successfully load dataset {len(self.repo_ids)}/{len(data_configs)}:\n{self.repo_ids} ")
        self._repo_ids_index = {repo_id: i for i, repo_id in enumerate(self.repo_ids)}
        self.cumulative_sizes = ConcatDataset.cumsum(self._datasets)
        self.image_transforms = image_transforms

        # set select feature keys
        self.state_mode = state_mode
        self._select_video_keys = {
            ds.repo_id.replace("/", "."): ds.select_video_keys for ds in self._datasets
        }
        self._select_state_keys = {
            ds.repo_id.replace("/", "."): ds.select_state_keys for ds in self._datasets
        }
        self._select_action_keys = {
            ds.repo_id.replace("/", "."): ds.select_action_keys for ds in self._datasets
        }

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        item = self._datasets[dataset_idx][sample_idx]
        return self.post_process(item)

    def getitem_by_id(self, repo_id: str, idx: int, chunk_size: int = None) -> dict[str, torch.Tensor]:
        """get an item by repo_id and index."""
        dataset_idx = self._repo_ids_index.get(repo_id)
        if dataset_idx is None:
            raise ValueError(f"invalid dataset: {repo_id}. available dataset: {self.repo_ids}")
        lerobot_dataset = self._datasets[dataset_idx]

        delta_indices = None
        if chunk_size is not None:
            delta_indices = {k: list(range(0, chunk_size)) for k in lerobot_dataset.select_action_keys}

        item = lerobot_dataset.__getitem__(idx, delta_indices=delta_indices)
        return self.post_process(item)

    def post_process(self, item: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """unify video keys across datasets."""
        return item

    @property
    def _features(self) -> datasets.Features:
        features = {}
        for dataset in self._datasets:
            repo_id_suffix = dataset.repo_id.replace("/", ".")
            features[repo_id_suffix] = dataset._features
        return features

    @property
    def _stats(self) -> datasets.Features:
        stats = {}
        for dataset in self._datasets:
            repo_id_suffix = dataset.repo_id.replace("/", ".")
            stats[repo_id_suffix] = dataset._stats
        return stats

    @property
    def configuration(self) -> dict:
        return {
            "features": self._features,
            "stats": serialize_dict(self._stats),
            "state_mode": self.state_mode,
            "select_video_keys": self._select_video_keys,
            "select_state_keys": self._select_state_keys,
            "select_action_keys": self._select_action_keys,
        }


def _load_single_lerobot_dataset(
    idx,
    data_configs: list[LerobotConfig],
    image_transforms: Callable | None = None,
    download_videos: bool = True,
    video_backend: str | None = None,
    chunk_size: int = 32,
    history_size: int = 0,
    history_sampling: str = "memory_curve",
    include_history_actions: bool = False,
    reset_sample_rate: bool = False,
):
    """load a single lerobot dataset"""
    try:
        data_config = data_configs[idx]
        data_path = Path(data_config.root or HF_LEROBOT_HOME) / data_config.repo_id
        meta = LeRobotDatasetMetadata(data_config.repo_id, data_path)
        select_action_keys = data_config.select_action_keys or [
            k for k in meta.features if k.startswith(ACTION)
        ]
        delta_timestamps = {k: [i / meta.fps for i in range(0, chunk_size)] for k in select_action_keys}

        dataset = LeRobotDataset(
            data_config.repo_id,
            root=data_path,
            episodes=data_config.episodes,
            episodes_path=data_config.episodes_path,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            download_videos=download_videos,
            # torchcodec is ~3× faster than pyav on our AV1 videos when the
            # request has multiple scattered timestamps (e.g. MAM anchors
            # across a long episode): pyav must seek+decode forward from the
            # nearest keyframe, torchcodec has a proper random-access path.
            # Measured on a 200-frame AV1 episode with 12 anchor timestamps:
            #   pyav       ~400ms/call  (~33ms/frame)
            #   torchcodec ~140ms/call  (~12ms/frame)
            # Fall back via env var if a new lerobot / torchcodec combo
            # regresses on this data.
            video_backend=(video_backend or os.environ.get("OPENFLY_VIDEO_BACKEND", "torchcodec")),
            select_video_keys=data_config.select_video_keys,
            select_state_keys=data_config.select_state_keys,
            select_action_keys=data_config.select_action_keys,
            state_mode=data_config.state_mode,
            train_subtask=data_config.train_subtask,
            delta_action=data_config.delta_action,
            effector_indices=data_config.effector_indices,
            weight=data_config.weight,
            chunk_size=chunk_size,
            history_size=history_size,
            history_sampling=history_sampling,
            include_history_actions=include_history_actions,
            reset_sample_rate=reset_sample_rate,
        )
    except Exception as e:
        print(f"[warn] read dataset {data_config.repo_id} failed, skipped!")
        print(e)
        return None
    return dataset
