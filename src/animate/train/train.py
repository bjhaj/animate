"""LoRA training on Wan 2.1 I2V via musubi-tuner.

    python -m animate.train.train --config configs/train_main.yaml [--steps dataset,cache,train,convert] [--dry-run]

Steps:
    dataset   build warped clips + musubi dataset TOML      (animate.data_prep.build_dataset)
    cache     musubi: cache VAE latents (+CLIP-vision for I2V), cache T5 text-encoder outputs
    train     musubi: accelerate launch wan_train_network.py
    convert   musubi LoRA -> ComfyUI-loadable, copied to models/loras/<run_id>/

Everything for a run lands in runs/<run_id>/: config.yaml, commands.sh, dataset/, cache/, checkpoints/, logs/.
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import subprocess
from pathlib import Path

import yaml

from animate.common.config import load_config, parse_overrides
from animate.data_prep.build_dataset import build as build_dataset
from animate.data_prep.build_dataset import run_dir

log = logging.getLogger("train")
STEPS = ("dataset", "cache", "train", "convert")
# Our own accelerate config, so a stray $HF_HOME/accelerate/default_config.yaml can't force CPU training.
ACCELERATE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "accelerate.yaml"


def musubi_script(musubi: Path, name: str) -> Path:
    """musubi-tuner moved its scripts into src/musubi_tuner/; support both layouts."""
    for cand in (musubi / "src" / "musubi_tuner" / name, musubi / name):
        if cand.exists():
            return cand
    return musubi / "src" / "musubi_tuner" / name  # for dry-runs without an install


def cache_commands(cfg: dict) -> list[list[str]]:
    m, t = cfg["model"], cfg["train"]
    musubi = Path(cfg["tools"]["musubi"])
    toml = str(run_dir(cfg) / "dataset" / "dataset.toml")
    lat = ["python", str(musubi_script(musubi, "wan_cache_latents.py")),
           "--dataset_config", toml, "--vae", m["vae"]]
    if m["task"].startswith("i2v"):
        lat.append("--i2v")  # musubi docs/wan.md: I2V needs --i2v
        if m.get("clip"):  # Wan 2.1 I2V also needs the CLIP image encoder; Wan 2.2 (i2v-A14B) doesn't
            lat += ["--clip", m["clip"]]
    lat += [str(a) for a in cfg.get("extra_cache_args", [])]
    te = ["python", str(musubi_script(musubi, "wan_cache_text_encoder_outputs.py")),
          "--dataset_config", toml, "--t5", m["t5"], "--batch_size", str(t.get("te_cache_batch_size", 16))]
    return [lat, te]


def train_command(cfg: dict) -> list[str]:
    m, t = cfg["model"], cfg["train"]
    musubi = Path(cfg["tools"]["musubi"])
    rd = run_dir(cfg)
    n = int(t.get("num_processes", 1))
    cmd = ["accelerate", "launch", "--config_file", str(ACCELERATE_CONFIG),
           "--num_cpu_threads_per_process", "1", "--mixed_precision", t["mixed_precision"]]
    if n > 1:
        cmd += ["--multi_gpu", "--num_processes", str(n)]
    cmd += [
        str(musubi_script(musubi, "wan_train_network.py")),
        "--task", m["task"],
        "--dit", m["dit"],
        "--dataset_config", str(rd / "dataset" / "dataset.toml"),
        f"--{t.get('attention', 'sdpa')}",
        "--mixed_precision", t["mixed_precision"],
        "--optimizer_type", t["optimizer_type"],
        "--learning_rate", str(t["learning_rate"]),
        "--network_module", t.get("network_module", "networks.lora_wan"),
        "--network_dim", str(t["network_dim"]),
        "--network_alpha", str(t["network_alpha"]),
        "--timestep_sampling", t["timestep_sampling"],
        "--discrete_flow_shift", str(t["discrete_flow_shift"]),
        "--max_train_steps", str(t["max_train_steps"]),
        "--save_every_n_steps", str(t["save_every_n_steps"]),
        "--seed", str(t["seed"]),
        "--max_data_loader_n_workers", "2",
        "--persistent_data_loader_workers",
        "--output_dir", str(rd / "checkpoints"),
        "--output_name", cfg["run_id"],
        "--log_with", "tensorboard",
        "--logging_dir", str(rd / "logs"),
    ]
    if t.get("fp8_base"):
        cmd.append("--fp8_base")
    if t.get("gradient_checkpointing"):
        cmd.append("--gradient_checkpointing")
    # Timestep range (0 = clean, 1000 = pure noise). A style-only LoRA trains on the low-noise end so it
    # learns line texture but never the high-noise steps where motion/layout are decided.
    if t.get("min_timestep") is not None:
        cmd += ["--min_timestep", str(int(t["min_timestep"]))]
    if t.get("max_timestep") is not None:
        cmd += ["--max_timestep", str(int(t["max_timestep"]))]
    if t.get("preserve_distribution_shape"):
        cmd.append("--preserve_distribution_shape")
    if int(t.get("blocks_to_swap", 0)) > 0:
        cmd += ["--blocks_to_swap", str(t["blocks_to_swap"])]
    cmd += [str(a) for a in cfg.get("extra_train_args", [])]
    return cmd


def convert_commands(cfg: dict) -> list[list[str]]:
    rd = run_dir(cfg)
    dst_dir = Path(cfg["comfy"]["lora_dir"]) / cfg["run_id"]
    musubi = Path(cfg["tools"]["musubi"])
    cmds = []
    for ck in sorted((rd / "checkpoints").glob("*.safetensors")):
        dst = dst_dir / ck.name
        if dst.exists() and dst.stat().st_mtime >= ck.stat().st_mtime:
            continue
        if cfg["comfy"].get("convert_lora", True):
            cmds.append(["python", str(musubi_script(musubi, "convert_lora.py")),
                         "--input", str(ck), "--output", str(dst), "--target", "other"])
        else:
            cmds.append(["cp", str(ck), str(dst)])
    return cmds


def _run(cmd: list[str], cwd: Path, log_file: Path, dry: bool) -> None:
    line = shlex.join(cmd)
    with open(log_file.parent / "commands.sh", "a") as f:
        f.write(f"cd {shlex.quote(str(cwd))} && {line}\n")
    print(("[dry-run] " if dry else "") + line, flush=True)
    if dry:
        return
    with open(log_file, "a") as lf:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        assert proc.stdout is not None
        for out in proc.stdout:
            print(out, end="", flush=True)
            lf.write(out)
        if proc.wait() != 0:
            raise SystemExit(f"command failed ({proc.returncode}); see {log_file}")


def check_inputs(cfg: dict) -> list[str]:
    missing = [f"{k}: {v}" for k, v in cfg["model"].items() if k != "task" and v and not Path(v).exists()]
    if not Path(cfg["tools"]["musubi"]).exists():
        missing.append(f"musubi-tuner: {cfg['tools']['musubi']}")
    return missing


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--dry-run", action="store_true", help="print commands, run nothing (dataset step still skipped)")
    ap.add_argument("--force-dataset", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.network_dim=16")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, parse_overrides(args.set))
    if cfg["run_id"] == "CHANGE_ME":
        raise SystemExit("set run_id in the config")
    steps = [s for s in args.steps.split(",") if s]
    rd = run_dir(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    musubi = Path(cfg["tools"]["musubi"])
    log_file = rd / "train.log"

    if not args.dry_run:
        missing = check_inputs(cfg)
        if missing and set(steps) & {"cache", "train", "convert"}:
            raise SystemExit("missing inputs (run slurm/download_models.sh / setup_env.sh):\n  " + "\n  ".join(missing))
    if "dataset" in steps and not args.dry_run:
        build_dataset(cfg, force=args.force_dataset)
    if "cache" in steps:
        for c in cache_commands(cfg):
            _run(c, musubi, log_file, args.dry_run)
    if "train" in steps:
        (rd / "checkpoints").mkdir(exist_ok=True)
        _run(train_command(cfg), musubi, log_file, args.dry_run)
    if "convert" in steps:
        (Path(cfg["comfy"]["lora_dir"]) / cfg["run_id"]).mkdir(parents=True, exist_ok=True)
        for c in convert_commands(cfg):
            _run(c, musubi, log_file, args.dry_run)
    log.info("run dir: %s", rd)


if __name__ == "__main__":
    main()
