"""Predict the first navigation action for an image at the episode origin."""
import argparse
import json

import numpy as np
from PIL import Image

from .types import Observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--denoise-steps", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--calibration", help="Extended MSP prior JSON for calibrated environments")
    args = parser.parse_args()
    from .policy import AeroBrainPolicy, PolicyConfig
    policy = AeroBrainPolicy(PolicyConfig(args.checkpoint, denoise_steps=args.denoise_steps,
                                         device=args.device, calibration=args.calibration))
    with Image.open(args.image) as image:
        frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    policy.reset({})
    obs = Observation(0, frame, (0., 0., 0., 0.), np.zeros(4, dtype=np.float32),
                      args.instruction, args.environment)
    action = policy.act(obs)
    print(json.dumps({"delta_xyz": action.delta_xyz.tolist(), "stop": action.stop}))


if __name__ == "__main__":
    main()
