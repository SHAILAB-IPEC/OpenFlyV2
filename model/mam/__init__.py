"""Motion-Adaptive Memory (MAM) submodule.

A chunk-native, action-saliency-driven memory encoder for VLA models. See
`encoder.MAMMemoryEncoder` for the entry point.
"""

from model.mam.encoder import MAMMemoryEncoder
from model.mam.saliency import (
    EventBudget,
    compute_action_novelty,
    compute_saliency,
    compute_visual_novelty,
    detect_events,
    detect_events_causal_single,
    detect_events_single,
)
from model.mam.segment_encoder import (
    ActionSegmentEncoder,
    SegmentCrossAttention,
)

__all__ = [
    "ActionSegmentEncoder",
    "EventBudget",
    "MAMMemoryEncoder",
    "SegmentCrossAttention",
    "compute_action_novelty",
    "compute_saliency",
    "compute_visual_novelty",
    "detect_events",
    "detect_events_causal_single",
    "detect_events_single",
]
