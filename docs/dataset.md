# OpenFlyV2-130K dataset

Dataset: [IPEC-COMMUNITY/AeroBrain](https://huggingface.co/datasets/IPEC-COMMUNITY/AeroBrain).

> **Data availability:** The full dataset described in the paper spans 13 environments. Two GS Ruins environments are excluded from the public release due to privacy concerns.

## Training environments

The default training configuration in [configs/data.yaml](../configs/data.yaml) uses the following eight LeRobot v2.1 navigation environments:

| Environment | Source |
| --- | --- |
| `env_airsim_18` | AirSim |
| `env_airsim_26` | AirSim |
| `env_airsim_sh` | AirSim |
| `env_ue_smallcity` | Unreal Engine |
| `env_gs_ecust` | 3D Gaussian Splatting |
| `env_gs_nwpu02` | 3D Gaussian Splatting |
| `env_gs_sjtu01` | 3D Gaussian Splatting |
| `env_gs_sjtu02` | 3D Gaussian Splatting |

## Navigation layout

Each environment directory follows the LeRobot v2.1 layout:

```text
<environment>/
├── data/chunk-XXX/episode_XXXXXX.parquet
├── videos/chunk-XXX/observation.images.image/episode_XXXXXX.mp4
└── meta/
    ├── info.json
    ├── episodes.jsonl
    ├── episodes_stats.jsonl
    ├── tasks.jsonl
    ├── modality.json
    ├── stats_gr00t.json
    └── steps_data_index.pkl
```

Use `meta/info.json` for environment-specific feature metadata, paths, and splits. Episode identifiers are local to each environment.

## Navigation schema

| Field | Type / shape | Components |
| --- | --- | --- |
| `observation.images.image` | AV1 video, 896 × 896 × 3, 20 FPS | RGB |
| `observation.states` | float32, 4 | x, y, z, yaw |
| `observation.boxes` | float32, 4 | x, y, w, h |
| `actions` | float32, 4 | x, y, z, s |
| `caption` | string | Text |
| `env` | string | Environment |
| `timestamp` | float32 | Timestamp |
| `frame_index`, `episode_index`, `index`, `task_index` | int64 | Indices |

## Vision-language instruction data

Multimodal VQA entries under `mm_datasets` in [configs/data.yaml](../configs/data.yaml) accept JSON or JSONL files in LLaVA conversation format (`conversations` with `human`/`gpt` roles and `<image>` placeholders), with image paths resolved relative to `vision_base_path`. To train on navigation trajectories only, set `train_lerobot_only: true` in the training JSON config.
