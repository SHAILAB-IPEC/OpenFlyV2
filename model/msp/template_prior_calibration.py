"""Append calibrated environment buffers after loading the original checkpoint."""
import copy
import hashlib
import json
from pathlib import Path

import torch

from .motion_prior_config import resolve_motion_prior_config


def extend_template_environments(model, spec):
    prior = model.motion_prior
    if prior is None or not getattr(prior, 'template_conditioned', False):
        raise ValueError('Environment calibration requires a template motion prior')
    original = prior.spec
    extended = resolve_motion_prior_config(copy.deepcopy(spec), horizon=prior.horizon,
                                           state_dim=original['state_dim'])
    rows = ('environments', 'length_scale', 'action_min', 'action_max')
    count = len(original['environments'])
    if len(extended['environments']) <= count:
        raise ValueError('Calibration must append environment rows')
    if any(extended[k][:count] != original[k] for k in rows):
        raise ValueError('Calibration changes existing environment rows')
    if any(original.get(k) != extended.get(k)
           for k in original.keys() | extended.keys() if k not in (*rows, 'provenance')):
        raise ValueError('Calibration changes shared prior parameters')
    if any(extended['provenance'].get(k) != v for k, v in original['provenance'].items()):
        raise ValueError('Calibration changes original provenance')
    evidence = extended['provenance'].get('unseen_calibration')
    if (not isinstance(evidence, dict) or evidence.get('checkpoint_weights_modified') is not False
            or not isinstance(evidence.get('scope'), str) or not evidence['scope']):
        raise ValueError('Missing train-calibration provenance')
    buffers = {}
    for key in rows[1:]:
        current = getattr(prior, key)
        expected = torch.tensor(original[key], dtype=current.dtype, device=current.device)
        if not torch.equal(current, expected):
            raise ValueError(f'Checkpoint buffer differs from its configuration: {key}')
        extra = torch.tensor(extended[key][count:], dtype=current.dtype, device=current.device)
        buffers[key] = torch.cat((current, extra), dim=0)
    for key, value in buffers.items():
        setattr(prior, key, value)
    prior.spec = extended
    model.config.motion_prior_config = copy.deepcopy(extended)
    return evidence


def load_template_calibration(model, path, expected_sha256=None):
    data = Path(path).read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if expected_sha256 and expected_sha256 != sha256:
        raise ValueError('Template calibration changed after submission planning')
    evidence = extend_template_environments(model, json.loads(data))
    return sha256, evidence
