"""Strict conversion of an offline regression head into a MAM checkpoint."""
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def load_prediction_head(model, directory, base_checkpoint, *, resuming=False, has_embedded_head=False, training_objective="expert_adapt"):
    prior = model.motion_prior
    if resuming or has_embedded_head:
        # Saved full checkpoints already contain the head: never overwrite on resume.
        return
    if directory is None or base_checkpoint is None:
        raise ValueError('New template prior requires pretrained motion_prediction_head_path and a MAM checkpoint')
    directory, base = Path(directory).resolve(), Path(base_checkpoint).resolve()
    provenance = prior.spec['provenance']
    if sha256(base/'config.json') != provenance['base_config_sha256']:
        raise ValueError('Base checkpoint configuration differs from MSP warmup')
    expected_weights = provenance.get('model_sha256')
    if expected_weights:
        if {p.name: sha256(p) for p in base.glob('*.safetensors')} != expected_weights:
            raise ValueError('Base checkpoint weights differ from MSP warmup')
    elif str(base) != provenance['base_checkpoint']:
        raise ValueError('Motion head was extracted from a different MAM checkpoint')
    metadata = json.loads((directory/'metadata.json').read_text())
    if (not metadata.get('complete') or metadata.get('stage') not in (('classification', 'regression') if training_objective == 'full_joint' else ('regression',)) or metadata.get('arm') != 'token'
            or metadata['settings'] != prior.spec['head_settings']
            or metadata['feature_fingerprint'] != provenance['feature_fingerprint']
            or sha256(directory/'head.safetensors') != provenance['head_sha256']
            or metadata['logit_shift'] != prior.spec['logit_shift']):
        raise ValueError('Imported template head/checksum/provenance differs from prior config')
    # Avoid rounding imported FP32 probe weights through the base's BF16 dtype.
    prior.float()
    prior.reset_basis()
    prior.prediction_head.load_state_dict(load_file(str(directory/'head.safetensors')), strict=True)
