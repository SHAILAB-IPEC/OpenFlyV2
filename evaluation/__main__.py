"""Evaluate a checkpoint on a fixed manifest for one simulator environment."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
from uuid import uuid4

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", help="Optional URL of a running SimEnv HTTP service")
    parser.add_argument("--denoise-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", help="Extended MSP prior JSON for calibrated environments")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.denoise_steps, args.max_steps) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("step counts and sample limits must be positive")
    rows = json.loads(args.manifest.read_text())
    samples = [r for r in rows if args.environment == r.get("env_name", Path(r["path"]).parent.parent.name)]
    samples = samples[:args.limit]
    if not samples:
        parser.error("manifest has no samples for the requested environment")
    import torch
    from inference.policy import AeroBrainPolicy, PolicyConfig
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = AeroBrainPolicy(PolicyConfig(
        args.checkpoint, denoise_steps=args.denoise_steps, source_seed=args.seed,
        device=args.device, calibration=args.calibration,
    ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        if args.server:
            from .client import SimClient
            env = SimClient(args.server, args.environment, args.max_steps, session_id=uuid4().hex)
        else:
            from .env import SimEnv
            env = SimEnv(args.environment, args.max_steps, capture_collision_images=False)
        summaries = []
        try:
            for index, sample in enumerate(samples):
                policy_sample = {**sample, "env_name": args.environment}
                if args.server:
                    obs = env.reset(sample)
                    policy.reset(policy_sample)
                    for _ in range(args.max_steps):
                        action = policy.act(obs)
                        result = env.step(action.delta_xyz, action.stop)
                        if result.done:
                            break
                        obs = result.obs
                else:
                    env.start_episode(sample)
                    policy.reset(policy_sample)
                    # Render once immediately before each decision, as in the reference rollout.
                    for _ in range(args.max_steps):
                        action = policy.act(env.observe())
                        done, _ = env.advance(action.delta_xyz, action.stop)
                        if done:
                            break
                summary = env.finalize_episode(sample_idx=index)
                stream.write(json.dumps(asdict(summary)) + "\n")
                stream.flush()
                summaries.append(summary)
        finally:
            env.close()
    print(json.dumps({"completed": len(summaries), **{
        key: sum(getattr(s, key) for s in summaries) / len(summaries)
        for key in ("success", "spl", "osr")}}))


if __name__ == "__main__":
    main()
