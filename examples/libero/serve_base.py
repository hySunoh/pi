"""Serve pi05_base with LIBERO transforms and explicit single-task statistics."""

import argparse
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("/home/hysun/models/openpi/pi05_base"))
    parser.add_argument("--norm-stats-dir", type=Path,
                        default=Path("/home/hysun/datasets/libero_spatial_black_bowl/openpi_assets"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not (args.checkpoint_dir / "params").is_dir():
        parser.error("Missing JAX params directory in " + str(args.checkpoint_dir))
    if not (args.norm_stats_dir / "norm_stats.json").is_file():
        parser.error("Missing norm_stats.json in the directory given by --norm-stats-dir")

    import jax
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.shared import normalize
    from openpi.training import config

    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("No GPU visible to JAX; run inside your Slurm GPU allocation")
    logging.info("Checkpoint: %s", args.checkpoint_dir.resolve())
    logging.info("Normalization: %s", args.norm_stats_dir.resolve())
    policy = policy_config.create_trained_policy(
        config.get_config("pi05_libero"), args.checkpoint_dir,
        norm_stats=normalize.load(args.norm_stats_dir),
    )
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=args.port, metadata=policy.metadata,
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
