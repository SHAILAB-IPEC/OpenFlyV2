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

Use a JSON array of evaluation episodes. Each episode needs a trajectory directory containing `pose_bbox_updated.json` and a navigation instruction, for example:

```json
[{"env_name": "env_airsim_18", "path": "episodes/env_airsim_18/traj_1/run_01", "gpt_instruction": "Stop by the tower."}]
```

```bash
python -m evaluation --checkpoint outputs/AeroBrain --environment env_airsim_18 \
  --manifest episodes.json --output results/aerobrain-airsim18.jsonl --denoise-steps 1
```

Each invocation runs one environment. Use a fresh output file for each checkpoint/environment combination. Every completed episode produces a JSONL record with success, path-length-weighted success (SPL), oracle success (OSR), collision and distance. The final summary averages the episode scores. Set `--limit` for a subset and `--max-steps` for the episode budget. An existing compatible SimEnv HTTP service can supply observations and metrics via `--server URL`. Scene binaries and trajectory assets are external inputs.

For MSP evaluation on an environment absent from the checkpoint, supply `--calibration extended-prior.json` with the original shared parameters and the additional per-environment rows. Report the calibration data source when comparing seen and unseen environments.
