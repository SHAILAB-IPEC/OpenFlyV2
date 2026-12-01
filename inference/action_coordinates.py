"""Checkpoint-owned action coordinates; state and MAM history are independent."""
import torch


def _shared_bounds(config, action):
    kind = getattr(config, 'action_normalization', 'legacy_env')
    if kind == 'legacy_env':
        return None
    if kind != 'shared_physical':
        raise ValueError(f'Unknown action normalization: {kind}')
    spec = getattr(config, 'mode_prior_spec', None)
    if not isinstance(spec, dict):
        raise ValueError('Shared action coordinates require checkpoint bounds')
    lo = torch.as_tensor(spec['action_min'], device=action.device, dtype=torch.float32)
    hi = torch.as_tensor(spec['action_max'], device=action.device, dtype=torch.float32)
    if (lo.shape != (4,) or hi.shape != (4,) or action.shape[-1] != 4
            or not torch.isfinite(lo).all() or not torch.isfinite(hi).all()
            or not (hi > lo).all()):
        raise ValueError('Invalid shared action bounds')
    return lo, hi


def encode_action_target(raw, config, legacy_encode):
    """Encode physical targets without clipping held-out values to fitting bounds."""
    bounds = _shared_bounds(config, raw)
    if bounds is None:
        return legacy_encode(raw)
    lo, hi = bounds
    return 2 * (raw.float() - lo) / (hi - lo) - 1


def decode_action_prediction(normalized, config, legacy_decode):
    """Apply the same output clamp as navigation, then restore physical units."""
    bounds = _shared_bounds(config, normalized)
    if bounds is None:
        return legacy_decode(normalized)
    lo, hi = bounds
    return (normalized.float().clamp(-1, 1) + 1) * .5 * (hi - lo) + lo
