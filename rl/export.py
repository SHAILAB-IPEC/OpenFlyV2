"""Merge trusted native RL exports with their verified base for AeroBrain inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


import torch
from safetensors.torch import load_file, save_file
from rl.train import checkpoint_identity
from rl.contracts import NATIVE_ACTION_SPEC


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def merge_state(base, trainable):
    prefix = 'backend.model.'
    if not trainable or any(not key.startswith(prefix) for key in trainable):
        raise ValueError('Unsupported RL parameter names')
    updates = {key[len(prefix):]: value for key, value in trainable.items()}
    expected = {key for key in base if key.startswith('qwen3_5_with_expert.expert.')}
    if set(updates) != expected:
        raise ValueError('RL weights must cover exactly the base action expert')
    for key, value in updates.items():
        if value.shape != base[key].shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f'Invalid RL tensor: {key}')
    return {**base, **updates}


def export_many(exports, output_root):
    torch.set_num_threads(4)
    output_root.mkdir(parents=True, exist_ok=True)
    verified_bases = {}
    for source in exports:
        source = source.resolve()
        payload = torch.load(source, map_location='cpu', weights_only=False, mmap=True)
        meta = payload['metadata']
        if (payload['format'] != 'airbrain_flow_grpo_ode_v2_native'
                or payload['action_spec'] != NATIVE_ACTION_SPEC or payload['eta'] != 0
                or payload['ode_steps'] != meta['sde']['steps']
                or meta.get('compute_dtype') != 'float32'
                or meta.get('numerical_policy') != 'fp32_no_tf32_sampled_prefix_v1'):
            raise ValueError('Unsupported RL export contract')
        base_path = Path(meta['base_checkpoint']).resolve()
        if base_path not in verified_bases:
            identity = checkpoint_identity(base_path)
            if identity != meta['base_identity']:
                raise ValueError('Base weights differ from training provenance')
            verified_bases[base_path] = (identity, load_file(str(base_path / 'model.safetensors')))
        identity, base = verified_bases[base_path]
        if identity != meta['base_identity']:
            raise ValueError('Exports disagree on base identity')
        checkpoint = source.with_name(source.name.replace('policy-', 'checkpoint-'))
        full = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        if (full['format'] != 'airbrain_flow_grpo_checkpoint_v2_native'
                or full['metadata'] != meta or set(full['trainable']) != set(payload['trainable'])
                or any(not torch.equal(value, full['trainable'][key]) for key, value in payload['trainable'].items())):
            raise ValueError('Policy export differs from its committed checkpoint')
        merged = merge_state(base, payload['trainable'])
        target = output_root / f"checkpoint-{full['iteration']:06d}"
        provenance = {'source_export': str(source), 'source_sha256': sha256(source),
                      'source_checkpoint': str(checkpoint), 'iteration': full['iteration'],
                      'base_identity': identity, 'metadata': meta,
                      'ode_steps': payload['ode_steps'], 'stop_threshold': payload['stop_threshold']}
        if target.exists():
            if json.loads((target / 'rl_export.json').read_text()) != provenance:
                raise ValueError(f'Existing export differs: {target}')
            print(f'Already exported: {target}', flush=True)
            continue
        with tempfile.TemporaryDirectory(prefix='.rl-eval-', dir=output_root) as temporary:
            stage = Path(temporary) / target.name
            stage.mkdir()
            for file in base_path.iterdir():
                if file.suffix in {'.json', '.jinja'} and file.name != 'model.safetensors.index.json':
                    shutil.copy2(file, stage / file.name)
            config = json.loads((stage / 'config.json').read_text())
            config['rl_eval_compute_dtype'] = 'float32'
            config['rl_export_provenance'] = provenance
            (stage / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
            save_file(merged, str(stage / 'model.safetensors'), metadata={'format': 'pt'})
            restored = load_file(str(stage / 'model.safetensors'))
            if set(restored) != set(merged) or any(not torch.equal(value, restored[key]) for key, value in merged.items()):
                raise ValueError('Merged safetensors failed exact tensor verification')
            (stage / 'rl_export.json').write_text(json.dumps(provenance, indent=2) + '\n')
            stage.rename(target)
        print(f'Exported and verified {len(merged)} tensors: {target}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', dest='exports', type=Path, action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    export_many(args.exports, args.output_root.resolve())
