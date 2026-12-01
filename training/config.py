"""Translate the public switches to the model and trainer settings."""
import json
from pathlib import Path


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    mam = cfg.pop("use_mam")
    msp = cfg.pop("use_msp")
    if type(mam) is not bool or type(msp) is not bool:
        raise ValueError("use_mam and use_msp must be JSON booleans")
    derived = {"use_mam_memory", "action_mode", "training_objective"}
    if derived.intersection(cfg):
        raise ValueError("Use the public use_mam and use_msp switches to select the training mode")
    checkpoint = cfg.get("model_name_or_path")
    if not checkpoint and not cfg.get("vlm_name_or_path"):
        raise ValueError("Set vlm_name_or_path or model_name_or_path")
    if msp and not checkpoint:
        raise ValueError("MSP training requires an AeroBrain checkpoint for its prediction head")
    if msp and not all(cfg.get(k) for k in ("motion_prior_path", "motion_prediction_head_path")):
        embedded = json.loads((Path(checkpoint) / "config.json").read_text()).get("motion_prior_config")
        if not embedded:
            raise ValueError("Supply motion_prior_path and motion_prediction_head_path from MSP warmup")
    cfg.update(use_mam_memory=mam, use_msp=msp,
               training_objective="full_joint" if msp else "legacy")
    if not msp:
        cfg.update(motion_prior_path=None, motion_prediction_head_path=None)
    if mam:
        cfg["history_size"] = 0
    if not cfg.get("processor_name_or_path"):
        cfg["processor_name_or_path"] = checkpoint or cfg["vlm_name_or_path"]
    return cfg


def configure_msp(settings, args, *, resuming=False):
    from model.msp.motion_prior_config import resolve_motion_prior_config

    settings = dict(settings)
    embedded = settings.get("motion_prior_config")
    if resuming and args.use_msp != (embedded is not None):
        raise ValueError("Cannot change use_msp during resume")
    if args.use_msp:
        spec = json.loads(Path(args.motion_prior_path).read_text()) if args.motion_prior_path else embedded
        if spec is None or settings.get("chunk_size", args.chunk_size) != args.chunk_size:
            raise ValueError("MSP needs a v5 prior matching the training horizon")
        spec = resolve_motion_prior_config(spec, horizon=args.chunk_size, state_dim=settings.get("state_dim", 4))
        if embedded is not None and spec != embedded:
            raise ValueError("The supplied prior differs from the checkpoint's trained MSP")
        settings["motion_prior_config"] = spec
    else:
        settings["motion_prior_config"] = None
    settings.pop("use_msp", None)
    return settings
