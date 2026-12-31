# OpenFlyV2: An onboard vision-language-action model for aerial perception and navigation

<p align="center">
  <a href="https://arxiv.org/pdf/2610.39287"><img src="assets/buttons/paper-title-only.svg" alt="Read the Paper" width="192" height="58"></a>&nbsp;
  <a href="https://shailab-ipec.github.io/OpenFlyV2/"><img src="assets/buttons/project-title-only.svg" alt="Project Page" width="192" height="58"></a>&nbsp;
  <a href="https://huggingface.co/datasets/IPEC-COMMUNITY/AeroBrain"><img src="assets/buttons/dataset-title-only.svg" alt="Get the Dataset" width="192" height="58"></a>
</p>

OpenFlyV2 unifies aerial perception and navigation in a single onboard vision-language-action model, supporting semantic understanding, language-grounded perception, spatial reasoning, and continuous aerial control.

[![OpenFlyV2 overview](assets/overview.webp)](assets/overview.webp)

## Highlights

- **Unified perception and action.** A shared vision-language representation supports semantic understanding, language-grounded perception, spatial reasoning, and continuous aerial control.
- **Efficient closed-loop execution.** A compact action expert, motion-aware temporal memory, and action priors enable onboard generation of 12-waypoint action chunks at 10 Hz on an NVIDIA Jetson Orin NX.
- **Simulation-based training.** OpenFlyV2-130K comprises approximately 70,000 navigation trajectories and 60,000 vision-language instruction–response pairs.
- **Zero-shot real-world transfer.** OpenFlyV2 achieves a 53% navigation success rate in 300 real-world flight trials across 10 environments, including 8 unseen sites, without training on real-world flight trajectories. The evaluation comprises 150 single-landmark and 150 two-landmark trials.

## Model checkpoint

Download the released [AeroBrain checkpoint](https://huggingface.co/IPEC-COMMUNITY/AeroBrain) from the repository root:

```bash
hf download IPEC-COMMUNITY/AeroBrain --local-dir outputs/AeroBrain
```

## Dataset

The **OpenFlyV2-130K** dataset is available on Hugging Face: **[🤗 IPEC-COMMUNITY/AeroBrain](https://huggingface.co/datasets/IPEC-COMMUNITY/AeroBrain)**. See [docs/dataset.md](docs/dataset.md) for the expected directory layout and feature schema.

> **Data availability:** The dataset described in the paper spans 13 environments. Two GS Ruins environments are currently excluded from the public release due to privacy concerns.

## Training environment

The training runtime uses Linux x86-64, Python 3.10, and the CUDA 12.4 builds of PyTorch 2.6.0 and torchvision 0.21.0. The example configs enable BF16 and TF32. Use an NVIDIA GPU with BF16 support and a CUDA 12.4-compatible driver. Run the commands below from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed.

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install --default-index https://pypi.org/simple -r environment/requirements.txt
uv pip install --default-index https://pypi.org/simple --no-deps lerobot==0.3.3
python -c "import train, torch; from training.msp import prepare, extract, train as warmup, export; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
```

The separate LeRobot install supplies its v2.1 dataset types and video decoder. Its full robotics distribution declares an older `datasets` constraint. AeroBrain uses its own v2.1 reader with `datasets==4.1.1` and the PyAV backend. The [direct dependencies](environment/requirements.in) and [pinned installation list](environment/requirements.txt) cover Base training, component fitting, MSP warm-up and joint training.

## Training

Set `vlm_name_or_path` in [configs/train.json](configs/train.json) to the local directory containing the Qwen3.5-0.8B weights and processor. In [configs/data.yaml](configs/data.yaml), set the shared navigation `root` to the directory containing the eight configured LeRobot v2.1 environment directories, and set the instruction JSON (LLaVA conversation format) and image root under `mm_datasets` (or set `train_lerobot_only: true` in the training JSON to train on navigation trajectories only).

From the repository root, run the three stages in order. The example uses eight GPUs for Base and joint training and one GPU for MSP warm-up (set `NPROC_PER_NODE=1` for a single GPU):

```bash
source .venv/bin/activate
export NPROC_PER_NODE=8
./scripts/train_base.sh && \
  ./scripts/warmup_msp.sh && \
  ./scripts/train_mam_msp.sh
```

The same Base and joint training launchers support multi-node `torchrun`: with shared data and checkpoint storage, set `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` (default `29500`) on each node when running `./scripts/train_base.sh` and `./scripts/train_mam_msp.sh`, and run `./scripts/warmup_msp.sh` once on a single node between them.

| Stage | Default config | Training and outputs |
| --- | --- | --- |
| 1. Base | [train.json](configs/train.json) | Train from Qwen3.5-0.8B for **1 epoch** with **four history images** and both MAM and MSP off. The launcher links `outputs/base-epoch1` to this run’s final checkpoint. |
| 2. MSP v5 warm-up | [msp_head.json](configs/msp_head.json) | Freeze that Base, extract history-token features and train the classifier for **1,000 steps** with seed 42. The launcher fits the four motion templates if the configured components file is missing. It writes `head.safetensors`, `metadata.json` and `prior.json` to `outputs/msp_head/classification/token-seed42/`. |
| 3. MAM + MSP | [mam_msp.json](configs/mam_msp.json) | Load the **same Base** and the warmed MSP head, initialize MAM and train jointly for **5 epochs**. MAM supplies event memory in place of the four explicit history images. Checkpoints are saved after each epoch under `outputs/mam_msp/`. |

### Custom configs

Each launcher accepts its JSON config as the first argument, for example `./scripts/train_base.sh configs/train.json`. For a separate experiment, give each stage its own output directory. Keep these paths aligned when editing the configs:

- Set `BASE_LINK` for the Base launcher to choose the final checkpoint alias. Use that path for warm-up’s `checkpoint` and joint training’s `model_name_or_path`. Set warm-up’s `training_config` to the JSON used for this Base run.
- Use the same navigation environments and action normalization across stages. Choose a new `components` path when changing the data or normalization so the warm-up launcher fits matching motion templates.
- Set joint training’s `motion_prediction_head_path` to the exported head directory and `motion_prior_path` to its `prior.json`. The loader verifies the Base and prediction-head checksums.

## Inference and evaluation

[**AeroBrain simulation results**](docs/evaluation_results.md) include per-environment metrics and episode-level scores for the 600 public episodes, plus seen and unseen totals for the full 1,100-episode benchmark. The paper used two denoising steps. The example below uses one.

The [fixed test manifest](configs/eval/fixed_test_1100.json) contains 100 episodes for each of 11 environments. After setting up the checkpoint, simulator and scene point clouds as described in the [evaluation setup](docs/navigation.md#run-a-simulator-evaluation), run the following from the repository root. Extraction puts every episode’s pose annotation at the path used by the manifest.

```bash
hf download IPEC-COMMUNITY/AeroBrain eval/fixed_test_1100_poses.tar.gz --repo-type dataset --local-dir downloads
tar -xzf downloads/eval/fixed_test_1100_poses.tar.gz

python -m evaluation --checkpoint outputs/AeroBrain --environment env_airsim_18 \
  --manifest configs/eval/fixed_test_1100.json --output results/aerobrain-airsim18.jsonl --denoise-steps 1
```

See the [navigation runtime guide](docs/navigation.md) for single-image action prediction and closed-loop simulator evaluation.

## Reinforcement learning (RL)

[Flow-GRPO](rl/) trains the action expert from groups of four simulator rollouts. To run one online update, start the AeroLoop workers and supply a supervised checkpoint, a training task manifest and the worker registry.

```bash
uv pip install 'jsonschema>=4.18,<5'
python -m rl.train --config configs/rl.yaml --base-checkpoint outputs/base-epoch1 \
  --manifest rl-tasks.json --workers rl-workers.yaml --device cuda \
  --updates 1 --output outputs/rl-online
```

The [example config](configs/rl.yaml) uses one simulator world per render GPU (`worlds_per_gpu: 1`) and one active rollout per world (`parallel_members: 1`). Increase one setting at a time on hardware with spare memory and compare throughput and retries. See the [concurrency guide](rl/README.md#rollout-concurrency) for worker setup and the [training guide](docs/navigation.md#flow-grpo) for a CPU smoke test, checkpoint recovery and policy export.

## Citation

If you find OpenFlyV2 or the OpenFlyV2-130K dataset useful, please cite:

```bibtex
@article{liu2026openflyv2,
  title   = {OpenFlyV2: An Onboard Vision-Language-Action Model for Aerial Perception and Navigation},
  author  = {Liu, Junli and You, Zhongrui and Li, Chenhui and Li, Zhen and Tian, Yuyang and Chen, Qizhen and Qu, Delin and Song, Haoming and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2610.39287},
  year    = {2026}
}
```

## License

Commercial use of the AeroBrain weights or OpenFlyV2-130K dataset requires separate authorization from the rights holders.

| Resource | License | Permitted uses |
| --- | --- | --- |
| OpenFlyV2 source code | [Apache-2.0](LICENSE) | Use, modify, redistribute, and deploy commercially. |
| [AeroBrain model weights](https://huggingface.co/IPEC-COMMUNITY/AeroBrain) | [CC BY-NC 4.0](https://huggingface.co/IPEC-COMMUNITY/AeroBrain/blob/main/LICENSE) | Noncommercial deployment, quantization, and hardware adaptation with attribution. |
| [OpenFlyV2-130K dataset](https://huggingface.co/datasets/IPEC-COMMUNITY/AeroBrain) | [CC BY-NC 4.0](https://huggingface.co/datasets/IPEC-COMMUNITY/AeroBrain/blob/main/LICENSE) | Noncommercial use, including research, with attribution. |

When sharing the weights, dataset, or adaptations, credit the OpenFlyV2 authors, link to the source and license, and indicate any changes.

See [NOTICE](NOTICE) for third-party code attributions. Previously granted Apache-2.0 rights for model weights remain in effect.
