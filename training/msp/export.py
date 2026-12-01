"""Build an MSP v5 prior from fitted templates and a trained token head."""
import json
from pathlib import Path

import numpy as np

from .common import atomic_json, digest
from model.msp.motion_prior_config import resolve_motion_prior_config


def action_bounds(environment):
    entry, root = environment['entry'], Path(environment['root'])
    if (entry['state_mode'] != 'MIN_MAX' or entry['select_action_keys'] != ['actions']
            or entry.get('delta_action') or entry.get('episodes') is not None or entry.get('episodes_path')):
        raise ValueError('Template prior currently requires complete MIN_MAX body-action datasets')
    stats = root/'meta/episodes_stats.jsonl'
    if digest(stats) != environment['meta_sha256'][stats.name]:
        raise ValueError('Normalization metadata changed since feature extraction')
    records = [json.loads(line)['stats']['actions'] for line in stats.read_text().splitlines() if line]
    low = np.min([record['min'] for record in records], axis=0).astype(np.float32)
    high = np.max([record['max'] for record in records], axis=0).astype(np.float32)
    return low[:3].tolist(), high[:3].tolist()


def export(bundle, head, output, noise_scale=.25):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    manifest = json.loads((bundle/'manifest.json').read_text())
    head = Path(head).resolve()
    metadata = json.loads((head/'metadata.json').read_text())
    if (not metadata['complete'] or metadata['arm'] != 'token' or metadata['stage'] not in ('classification', 'regression')
            or metadata['feature_fingerprint'].split(':')[0] != digest(bundle/'manifest.json')):
        raise ValueError('Selected head does not belong to this completed warmup')
    base = Path(manifest['config']['checkpoint']).resolve()
    if digest(base/'config.json') != manifest['checkpoint_config_sha256']:
        raise ValueError('Base MAM checkpoint config changed')
    identities = [json.loads(p.read_text())['identity'] for p in sorted((bundle/'features').glob('env-*/part-*/manifest.json'))]
    if not identities or any(i['model_sha256'] != identities[0]['model_sha256'] for i in identities):
        raise ValueError('Feature cache has inconsistent model provenance')
    weights = {p.name: digest(p) for p in sorted(base.glob('*.safetensors'))}
    if weights != identities[0]['model_sha256']:
        raise ValueError('Base MAM weights differ from those used to fit the head')
    components = Path(manifest['config']['components'])
    if digest(components) != manifest['components_sha256']:
        raise ValueError('Motion shape centers changed')
    fitted = np.load(components, allow_pickle=False)
    horizon = manifest['horizon']
    centers = fitted['shape_centers'].reshape(4, horizon, 3).astype(np.float64)
    delta = np.diff(centers, axis=1, prepend=np.zeros((4, 1, 3)))
    distance = np.linalg.norm(delta[..., :2], axis=-1)
    total = distance.sum(-1, keepdims=True)
    heading = np.unwrap(np.arctan2(delta[..., 1], delta[..., 0]), axis=1)
    yaw = np.diff(heading, axis=1, prepend=np.zeros((4, 1)))
    bounds = [action_bounds(env) for env in manifest['environments']]
    spec = dict(version=5, horizon=horizon, state_dim=metadata['settings']['state_dim'],
        head_settings=metadata['settings'],
        environments=[env['entry']['repo_id'] for env in manifest['environments']],
        length_scale=manifest['statistics']['length_scale'],
        action_min=[low for low, _ in bounds], action_max=[high for _, high in bounds],
        template_distance=(distance/total).tolist(), template_yaw=yaw.tolist(),
        template_z=(delta[..., 2]/total).tolist(), noise_cholesky=fitted['cholesky'].tolist(),
        logit_shift=metadata['logit_shift'], noise_scale=noise_scale,
        provenance=dict(shape_centers=centers.tolist(), base_checkpoint=str(base), base_config_sha256=digest(base/'config.json'),
                        model_sha256=weights, head_sha256=digest(head/'head.safetensors'),
                        feature_fingerprint=metadata['feature_fingerprint'], head_directory=str(head),
                        class_names=['straight', 'negative_turn', 'negative_z_forward', 'positive_turn'],
                        template_source='frozen K4 train-fitted shape centers',
                        head_stage=metadata['stage'],
                        noise_source='full-train normalized class covariance; noise_scale is a tunable heuristic'))
    spec = resolve_motion_prior_config(spec, horizon=horizon, state_dim=metadata['settings']['state_dim'])
    atomic_json(output, spec)
