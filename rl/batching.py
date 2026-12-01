"""Collate raw observations without sharing trajectory-local MAM cache keys."""
import torch
from torch.nn.utils.rnn import pad_sequence


def collate_policy_inputs(rows, *, pad_token_id=0):
    inputs = [r[0] for r in rows]
    pad_token_id = 0 if pad_token_id is None else pad_token_id
    result = {"input_ids": pad_sequence([r["input_ids"][0] for r in inputs], batch_first=True,
                                        padding_value=pad_token_id),
              "attention_mask": pad_sequence([r.get("attention_mask", torch.ones_like(r["input_ids"]))[0]
                                              for r in inputs], batch_first=True),
              "states": torch.cat([r[1] for r in rows], dim=0)}
    if any("mm_token_type_ids" in r for r in inputs):
        result["mm_token_type_ids"] = pad_sequence([
            r.get("mm_token_type_ids", torch.zeros_like(r["input_ids"]))[0] for r in inputs], batch_first=True)
    for key in ("pixel_values", "image_grid_thw"):
        values = [r[key] for r in inputs if r.get(key) is not None]
        if values:
            result[key] = torch.cat(values, dim=0)
    if any(r.get("pixel_values_videos") is not None for r in inputs):
        raise ValueError("RL observations support RGB images, not video inputs")
    memories = [r[2] for r in rows]
    template = next((m for m in memories if m), None)
    if template is None:
        return result
    # n=0 rows carry no anchors/events. No absolute-step cache key is ever
    # reused between batch rows; indices only identify frames within one row.
    for key in ("mam_history_actions", "mam_history_mask", "mam_event_indices", "mam_event_mask",
                "mam_seg_start", "mam_seg_end", "mam_event_anchor_start", "mam_event_anchor_end"):
        empty = torch.zeros_like(template[key])
        if key in {"mam_event_indices", "mam_seg_start", "mam_seg_end", "mam_event_anchor_start", "mam_event_anchor_end"}:
            empty.fill_(-1)
        result[key] = torch.cat([m[key] if m else empty for m in memories], dim=0)
    result["mam_anchor_n"] = torch.cat([m["mam_anchor_n"] if m else torch.zeros_like(template["mam_anchor_n"])
                                       for m in memories], dim=0)
    for key in ("mam_anchor_pixel_values", "mam_anchor_grid_thw"):
        result[key] = torch.cat([m[key] for m in memories if m], dim=0)
    return result
