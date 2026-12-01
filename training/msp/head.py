"""Shared prediction-head layout and offline classification/regression losses."""
from __future__ import annotations

import torch
from torch.nn import functional as F


from model.msp.motion_prediction_head import MotionPredictionHead


def probe_loss(logits, regression, labels, targets, stage="classification"):
    ce = F.cross_entropy(logits, labels)
    if stage == "classification":
        return ce, {"ce": ce.detach(), "regression": ce.detach()*0}
    if stage != "regression":
        raise ValueError("Unknown prediction stage")
    chosen = regression[torch.arange(len(labels), device=labels.device), labels]
    loss = F.smooth_l1_loss(chosen, targets)
    return ce+loss, {"ce": ce.detach(), "regression": loss.detach()}
