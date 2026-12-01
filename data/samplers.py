import math
from typing import Dict, List

import torch
from torch.utils.data.distributed import DistributedSampler


def _get_mm_len(dataset) -> int:
    mm_dataset = getattr(dataset, "mm_dataset", None)
    if mm_dataset is None:
        return 0
    try:
        return len(mm_dataset)
    except TypeError:
        return 0


class TypeAwareDistributedSampler(DistributedSampler):
    """
    Distributed sampler that keeps sample types (vqa vs action) aligned across ranks.

    Produces a *global* index sequence where every ``block_size`` (= num_replicas *
    batch_size) consecutive indices belong to the same type.  The sampler itself does
    **not** shard by rank -- that is left to accelerate's ``BatchSamplerShard`` which
    assigns every ``num_processes``-th *batch* to each rank.  Because each group of
    ``num_replicas`` consecutive batches comes from the same type-block, all ranks
    receive the same data type at every step.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        self.batch_size = batch_size
        self.block_size = self.num_replicas * self.batch_size

        self.type_indices = self._build_type_indices()
        self.total_size = self._compute_total_size()
        self.num_samples = self.total_size

    def _build_type_indices(self) -> Dict[int, List[int]]:
        if hasattr(self.dataset, "packed_indices"):
            base_dataset = getattr(self.dataset, "dataset", None)
            if base_dataset is None:
                return {0: list(range(len(self.dataset)))}
            mm_len = _get_mm_len(base_dataset)
            type_indices: Dict[int, List[int]] = {0: [], 1: []}
            for pack_idx, pack in enumerate(self.dataset.packed_indices):
                is_action = any(idx >= mm_len for idx in pack) if mm_len > 0 else True
                type_indices[1 if is_action else 0].append(pack_idx)
            return type_indices

        if not hasattr(self.dataset, "mm_dataset"):
            return {0: list(range(len(self.dataset)))}

        mm_len = _get_mm_len(self.dataset)
        total_len = len(self.dataset)
        mm_len = min(mm_len, total_len)
        print(f"mm_len: {mm_len}, total_len: {total_len}")
        return {
            0: list(range(0, mm_len)),
            1: list(range(mm_len, total_len)),
        }

    def _pad_to_block(self, indices: List[int]) -> List[int]:
        if not indices:
            return []
        if self.drop_last:
            end = (len(indices) // self.block_size) * self.block_size
            return indices[:end]
        remainder = len(indices) % self.block_size
        if remainder == 0:
            return indices
        pad_len = self.block_size - remainder
        if pad_len <= len(indices):
            return indices + indices[:pad_len]
        repeats = math.ceil(pad_len / len(indices))
        pad = (indices * repeats)[:pad_len]
        return indices + pad

    def _compute_total_size(self) -> int:
        total = 0
        for indices in self.type_indices.values():
            total += len(self._pad_to_block(list(indices)))
        return total

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        blocks = []
        for indices in self.type_indices.values():
            if not indices:
                continue
            indices = list(indices)
            if self.shuffle:
                perm = torch.randperm(len(indices), generator=g).tolist()
                indices = [indices[i] for i in perm]
            indices = self._pad_to_block(indices)
            for i in range(0, len(indices), self.block_size):
                blocks.append(indices[i : i + self.block_size])

        if self.shuffle and len(blocks) > 1:
            perm = torch.randperm(len(blocks), generator=g).tolist()
            blocks = [blocks[i] for i in perm]

        indices = [idx for block in blocks for idx in block]
        if not hasattr(self, "_debug_printed"):
            self._debug_printed = True
            sample = indices[: self.block_size]
            print(
                f"[sampler-debug] rank={self.rank} epoch={self.epoch} "
                f"block_size={self.block_size} total_indices={len(indices)} "
                f"sample={sample}"
            )
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples
