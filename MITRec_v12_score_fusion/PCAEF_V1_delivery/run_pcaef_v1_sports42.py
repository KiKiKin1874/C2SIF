#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate dependencies or run the single Sports/seed42 PCAEF-V1 experiment."""

from __future__ import annotations

import argparse
import importlib
import re
import subprocess
import sys
from pathlib import Path


def parse_embedding_paths(log_path: Path):
    text = log_path.read_text(encoding="utf-8", errors="replace")
    paths = {}
    for key in ("a0_path", "a3_path"):
        matches = re.findall(r"^{}\s*=\s*(.+?)\s*$".format(key), text, re.MULTILINE)
        if matches:
            paths[key] = matches[-1].strip().strip("'\"")
    if len(paths) != 2:
        raise RuntimeError(
            "Could not recover a0_path/a3_path from {}. Pass --a0_path and --a3_path.".format(log_path)
        )
    return paths["a0_path"], paths["a3_path"]


def run_and_tee(command, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("$ {}".format(" ".join(command)), flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
        code = process.wait()
    if code != 0:
        raise subprocess.CalledProcessError(code, command)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("check", "formal"), default="check")
    parser.add_argument("--dataset", default="sports", choices=("sports",))
    parser.add_argument("--seed", type=int, default=42, choices=(42,))
    parser.add_argument("--base_module", default="formal_dynamic_gate_fusion_v4_complementary")
    parser.add_argument("--a0_path")
    parser.add_argument("--a3_path")
    parser.add_argument(
        "--v4b_log",
        default="formal_gate_closed_loop_v4b_logs/sports/seed42_v4b_closed_loop.log",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    required = [
        Path("formal_pcaef_v1.py"),
        Path("pcaef_v1_losses.py"),
        Path("gate_closed_loop_analysis.py"),
        Path(args.base_module + ".py"),
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files: {}".format(missing))

    importlib.import_module(args.base_module)

    if bool(args.a0_path) != bool(args.a3_path):
        parser.error("--a0_path and --a3_path must be supplied together")
    if args.a0_path:
        a0_path, a3_path = args.a0_path, args.a3_path
    else:
        log_path = Path(args.v4b_log)
        if not log_path.exists():
            raise FileNotFoundError(
                "Missing V4B log {}. Pass explicit --a0_path and --a3_path.".format(log_path)
            )
        a0_path, a3_path = parse_embedding_paths(log_path)

    for label, path in (("A0", a0_path), ("A3", a3_path)):
        if not Path(path).exists():
            raise FileNotFoundError("{} embedding not found: {}".format(label, path))

    print("PCAEF_CHECK_BASE_MODULE = {}".format(args.base_module))
    print("PCAEF_CHECK_A0_PATH = {}".format(a0_path))
    print("PCAEF_CHECK_A3_PATH = {}".format(a3_path))
    print("PCAEF_CHECK_STATUS = READY")
    if args.mode == "check":
        return

    train_output = "formal_pcaef_v1_results"
    train_log = Path("formal_pcaef_v1_logs/sports/seed42_pcaef_v1.log")
    command = [
        sys.executable,
        "formal_pcaef_v1.py",
        "--base_module",
        args.base_module,
        "--dataset",
        args.dataset,
        "--seed",
        str(args.seed),
        "--a0_path",
        a0_path,
        "--a3_path",
        a3_path,
        "--output_dir",
        train_output,
        "--epochs",
        "50",
        "--patience",
        "5",
        "--negatives_per_positive",
        "20",
        "--alpha_scale",
        "0.20",
        "--alpha_reg",
        "0.05",
        "--preference_beta",
        "0.25",
        "--negative_preference_weight",
        "0.25",
        "--head_anchor_boost",
        "4.0",
        "--consensus_anchor_boost",
        "2.0",
        "--head_preference_weight",
        "0.25",
        "--rank_conf_scale",
        "0.10",
        "--confidence_floor",
        "0.25",
        "--a0_protect_beta",
        "0.20",
        "--device",
        args.device,
    ]
    run_and_tee(command, train_log)

    run_dir = Path(train_output) / args.dataset / "seed{}".format(args.seed)
    model_path = run_dir / "pcaef_v1_model.pt"
    result_path = run_dir / "pcaef_v1_results.json"
    if not model_path.exists() or not result_path.exists():
        raise RuntimeError("Expected PCAEF outputs were not created")

    analysis_log = Path("formal_pcaef_v1_closed_loop_logs/sports/seed42_closed_loop.log")
    analysis_command = [
        sys.executable,
        "gate_closed_loop_analysis.py",
        "--dataset",
        args.dataset,
        "--seed",
        str(args.seed),
        "--a0_path",
        a0_path,
        "--a3_path",
        a3_path,
        "--model_path",
        str(model_path),
        "--result_json",
        str(result_path),
        "--output_dir",
        "formal_pcaef_v1_closed_loop_results",
        "--device",
        args.device,
    ]
    run_and_tee(analysis_command, analysis_log)
    print("PCAEF_V1_PIPELINE_COMPLETE = True")


if __name__ == "__main__":
    main()
