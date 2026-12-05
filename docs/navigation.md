# Navigation inference and evaluation

Start in the repository root in the training environment described in the README. Use a local Base, MAM-only or MAM + MSP checkpoint directory containing the weights, config, tokenizer and processor.

## Predict an action

```bash
python -m inference --checkpoint outputs/AeroBrain --image frame.png \
  --instruction "Stop by the tower." --environment env_airsim_18 --denoise-steps 1
```

Use `--device` to select the inference device (default `cuda`). For an unseen MSP environment, pass the matching `--calibration` file to either the single-image or evaluation command. This example treats the frame as the first observation of an episode. The JSON output contains a three-coordinate body-frame displacement in dataset units and a stop decision. For an episode, construct one `inference.policy.AeroBrainPolicy`, call `reset(sample)` once at its start, then call `act(observation)` at each step. Supply uint8 BGR frames and four-component relative states in `inference.types.Observation`. The policy maintains image and action history and consumes the predicted chunk before replanning. Environment IDs select normalization statistics and the MSP environment row.

## Run a simulator evaluation

Install the additional simulator dependencies in the training environment. The AirSim source distribution imports its runtime dependencies during package setup.

```bash
uv pip install -r environment/requirements-evaluation.txt setuptools
uv pip install --no-build-isolation airsim==1.8.1
```

From the repository root, provide the runnable Linux scene under `envs/airsim/<environment>`, `envs/gs_airsim/<environment>` or `envs/ue/<environment>`. Supply that scene's PLY/PCD files under `dataset/dense_ins_data/<environment>` or `dataset/dense_ins_data0/<environment>`. The GS geometry scales are in `configs/scenes/`. GS installations with a custom UE5 client can install their matching `airsim_ue5` package. The simulator needs a working graphics runtime, and AirSim/GS use the RPC port configured in their scene settings.

The [fixed test manifest](../configs/eval/fixed_test_1100.json) lists 1,100 episodes in benchmark order. Episode paths are relative to the working directory. Download the pose annotations from the AeroBrain dataset and extract them from the repository root:

```bash
hf download IPEC-COMMUNITY/AeroBrain eval/fixed_test_1100_poses.tar.gz --repo-type dataset --local-dir downloads
tar -xzf downloads/eval/fixed_test_1100_poses.tar.gz
```

Each entry points to `dataset/<trajectory-directory>/<environment>/<trajectory>/<run>/` and reads `pose_bbox_updated.json` from that run. The manifest supplies the navigation instruction. When using a remote SimEnv service, make the same relative paths available from the service's working directory.

```bash
python -m evaluation --checkpoint outputs/AeroBrain --environment env_airsim_18 \
  --manifest configs/eval/fixed_test_1100.json --output results/aerobrain-airsim18.jsonl --denoise-steps 1
```

Each invocation runs one environment. Use a fresh output file for each checkpoint/environment combination. Every completed episode produces a JSONL record with success, path-length-weighted success (SPL), oracle success (OSR), collision and distance. The final summary averages the episode scores. Set `--limit` for a subset and `--max-steps` for the episode budget. An existing compatible SimEnv HTTP service can supply observations and metrics via `--server URL`. Scene binaries and trajectory assets are external inputs.

For MSP evaluation on an environment absent from the checkpoint, supply `--calibration extended-prior.json` with the original shared parameters and the additional per-environment rows. Report the calibration data source when comparing seen and unseen environments.

## Flow-GRPO

The learner in `rl/train.py` samples groups of four trajectories, computes group-relative advantages and updates the action expert against a frozen reference. The synchronous entry point supports a CPU synthetic test and online workers. Install `jsonschema` for worker message validation.

```bash
uv pip install 'jsonschema>=4.18,<5'
python -m rl.train --config configs/rl.yaml --mock-dry-run --device cpu \
  --updates 1 --output outputs/rl-smoke
```

For online training, supply a supervised checkpoint, a task manifest and an AeroLoop RL worker registry. The example config selects one GS scene. Each registry entry under `workers` identifies its `env_id`, `worker_id`, `endpoint`, `config_sha256` and `asset_sha256` from the worker's capabilities. The task manifest must satisfy the provenance, split and trajectory checks in `rl/task_sampler.py`. The RL HTTP protocol is specified in `rl/protocol/rl_env_v1.schema.json`; the evaluation SimEnv HTTP interface serves a different protocol.

```bash
python -m rl.train --config configs/rl.yaml --base-checkpoint outputs/base-epoch1 \
  --manifest rl-tasks.json --workers rl-workers.yaml --device cuda \
  --updates 1 --output outputs/rl-online
```

The learner writes metrics and committed checkpoint state under the output directory. Use `--resume` with a trusted RL checkpoint for continuation.

To merge a trusted online policy export with its verified supervised base, keep the matching training checkpoint next to the policy file and run:

```bash
python -m rl.export --export outputs/rl-online/policy-000001.pt --output-root outputs/rl-eval
```

Use the resulting `outputs/rl-eval/checkpoint-000001` directory with the inference or evaluation CLI.
