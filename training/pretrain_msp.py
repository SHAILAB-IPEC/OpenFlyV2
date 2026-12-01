"""Extract frozen AeroBrain history-token features and train the MSP v5 token prediction head."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def _bundle_matches(bundle: Path, config_path: Path, cfg: dict) -> bool:
    manifest_path = bundle / "manifest.json"
    samples_path = bundle / "samples.npz"
    if not manifest_path.is_file() or not samples_path.is_file():
        return False
    from training.msp.common import digest
    manifest = json.loads(manifest_path.read_text())
    expected = {
        "config_sha256": digest(config_path),
        "checkpoint_config_sha256": digest(Path(cfg["checkpoint"]) / "config.json"),
        "components_sha256": digest(cfg["components"]),
        "training_config_sha256": digest(cfg["training_config"]),
        "data_config_sha256": digest(cfg["data_config"]),
        "samples_sha256": digest(samples_path),
    }
    return all(manifest.get(k) == v for k, v in expected.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--fit-components", action="store_true",
                        help="Fit the motion templates when the configured components file is absent.")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    workers = cfg.get("extract_num_workers", 2)
    if type(workers) is not int or workers < 0:
        parser.error("extract_num_workers must be a nonnegative integer")
    root = Path(cfg["output_dir"])
    bundle = root / "features_bundle"
    classification = root / "classification"

    def run(module, *options):
        subprocess.run(
            [sys.executable, "-m", f"training.msp.{module}",
             *map(str, options)], check=True,
        )

    components = Path(cfg["components"])
    if args.fit_components and not components.is_file():
        components.parent.mkdir(parents=True, exist_ok=True)
        scripts = Path(__file__).parent / "msp" / "components"
        with TemporaryDirectory(dir=components.parent) as tmp:
            shapes = Path(tmp) / "shapes"
            fitted = Path(tmp) / "fitted"
            subprocess.run([sys.executable, scripts / "analyze_motion_shapes.py",
                            cfg["data_config"], shapes], check=True)
            subprocess.run([sys.executable, scripts / "estimate_full_motion_components.py",
                            cfg["data_config"], shapes, fitted], check=True)
            (fitted / "components.npz").replace(components)

    if not _bundle_matches(bundle, args.config, cfg):
        run("prepare", "--config", args.config, "--output", bundle)
    run("extract", "--bundle", bundle, "--device", cfg["device"],
        "--batch-size", cfg["extract_batch_size"], "--workers", workers)
    common = ["--bundle", bundle, "--arms", "token", "--device", cfg["device"],
              "--batch-size", cfg["batch_size"], "--steps", cfg["steps"],
              "--lr", cfg["learning_rate"], "--seeds", *cfg["seeds"]]
    run("train", *common, "--stage", "classification", "--output", classification)
    selected_stage = classification
    if not cfg.get("classification_only", False):
        selected_stage = root / "regression"
        run("train", *common, "--stage", "regression", "--output", selected_stage,
            "--classification-runs", classification)
    from training.msp.export import export
    for seed in cfg["seeds"]:
        head = selected_stage / f"token-seed{seed}"
        export(bundle, head, head / "prior.json")


if __name__ == "__main__":
    main()
