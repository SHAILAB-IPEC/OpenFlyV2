# AeroBrain reinforcement learning

Run commands from the OpenFlyV2 repository root. The [navigation guide](../docs/navigation.md#flow-grpo) describes the worker registry, task manifest, online training command and policy export.

To check the learner and checkpoint writer on CPU, use a fresh output directory.

```bash
python -m rl.train --config configs/rl.yaml --mock-dry-run --device cpu \
  --updates 1 --output outputs/rl-smoke
```

## Rollout concurrency

A simulator world is a running scene process. A worker endpoint controls a vehicle in that world. Each active rollout leases one vehicle session. A four-member group can run sequentially on one vehicle or concurrently on multiple independently configured vehicles.

Start with the defaults in [configs/rl.yaml](../configs/rl.yaml).

```yaml
worlds_per_gpu: 1
parallel_members: 1
```

`worlds_per_gpu` caps the active worlds on each render GPU. `parallel_members` caps the vehicle sessions per world (1–4). Provision the corresponding scene processes and isolated vehicle endpoints on the simulator host. The learner selects registered workers in registry order and reports actual sessions in each group's `metadata.parallel_sessions`. Stop unused scene processes on the host to reclaim their GPU memory.

On a single GPU the registry defaults to GPU 0. For multi-GPU runs with the cap enabled, add `render_gpu` to each worker entry, for example `render_gpu: node0/gpu2`. Give all vehicles in the same world the same GPU identifier and actor owner. The example schedules one group per active world per iteration by default. An explicit `smoke_groups_per_iteration` overrides that default. Raise one limit at a time and compare complete updates on your hardware.

- For UE SmallCity with the single-camera UnrealCV worker, use one active rollout per world. For multi-vehicle AirSim scenes, verify camera isolation and matching reset observations before comparing throughput.

Use complete training iterations to compare layouts. Record trajectories per hour, retries, dropped groups and per-GPU peak memory alongside the scene types and GPU model.
