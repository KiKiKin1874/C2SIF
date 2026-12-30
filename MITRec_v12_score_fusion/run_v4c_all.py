#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Train and closed-loop evaluate CAGate-V4C.

The runner recovers A0/A3 embedding paths from the already-generated V4B
closed-loop logs, so the same fixed experts and test protocol are reused.
"""

from __future__ import print_function

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


DATASETS = ("sports", "clothing", "baby")
SEEDS = (42, 2024, 999)


def parse_embedding_paths(log_path):
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    out = {}
    for key in ("a0_path", "a3_path"):
        matches = re.findall(r"^{}\s*=\s*(.+?)\s*$".format(key), text, flags=re.MULTILINE)
        if matches:
            out[key] = matches[-1].strip().strip("'\"")
    if "a0_path" not in out or "a3_path" not in out:
        raise RuntimeError(
            "Could not recover a0_path/a3_path from {}. "
            "Use --a0_template and --a3_template instead.".format(log_path)
        )
    return out["a0_path"], out["a3_path"]


def resolve_paths(args, dataset, seed):
    if args.a0_template and args.a3_template:
        a0_path = args.a0_template.format(dataset=dataset, seed=seed)
        a3_path = args.a3_template.format(dataset=dataset, seed=seed)
    else:
        log_path = Path(args.v4b_closed_loop_log_root) / dataset / "seed{}_v4b_closed_loop.log".format(seed)
        if not log_path.exists():
            raise FileNotFoundError(
                "Missing V4B closed-loop log: {}. Provide --a0_template and --a3_template, "
                "or place the old logs under --v4b_closed_loop_log_root.".format(log_path)
            )
        a0_path, a3_path = parse_embedding_paths(log_path)

    for label, path in (("A0", a0_path), ("A3", a3_path)):
        if not Path(path).exists():
            raise FileNotFoundError("{} embedding file does not exist: {}".format(label, path))
    return a0_path, a3_path


def run_and_tee(command, log_path, env=None):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n$ {}".format(" ".join(command)), flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--base_module", default=os.environ.get("V4B_BASE_MODULE", "formal_dynamic_gate_fusion_v4_complementary"))
    parser.add_argument("--trainer", default="formal_dynamic_gate_fusion_v4c_symmetric.py")
    parser.add_argument("--analysis_script", default="gate_closed_loop_analysis.py")
    parser.add_argument("--v4b_closed_loop_log_root", default="formal_gate_closed_loop_v4b_logs")
    parser.add_argument("--a0_template", default=None, help="Optional, e.g. path/{dataset}/seed{seed}/A0.npz")
    parser.add_argument("--a3_template", default=None, help="Optional, e.g. path/{dataset}/seed{seed}/A3.npz")
    parser.add_argument("--train_output_root", default="formal_dynamic_gate_v4c_results")
    parser.add_argument("--train_log_root", default="formal_dynamic_gate_v4c_logs")
    parser.add_argument("--closed_loop_output_root", default="formal_gate_closed_loop_v4c_results")
    parser.add_argument("--closed_loop_log_root", default="formal_gate_closed_loop_v4c_logs")
    parser.add_argument("--skip_analysis", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--direction_beta", type=float, default=0.10)
    parser.add_argument("--direction_margin_a0", type=float, default=0.40)
    parser.add_argument("--direction_margin_a3", type=float, default=0.60)
    parser.add_argument("--direction_a0_weight", type=float, default=0.50)
    parser.add_argument("--direction_a3_weight", type=float, default=0.50)
    parser.add_argument("--alpha_reg", type=float, default=0.01)
    parser.add_argument("--preference_beta", type=float, default=0.50)
    args = parser.parse_args()

    if bool(args.a0_template) != bool(args.a3_template):
        parser.error("--a0_template and --a3_template must be supplied together")

    if args.datasets is None:
        datasets = ["sports"] if args.mode == "smoke" else list(DATASETS)
    else:
        datasets = args.datasets
    if args.seeds is None:
        seeds = [42] if args.mode == "smoke" else list(SEEDS)
    else:
        seeds = args.seeds

    trainer = Path(args.trainer)
    if not trainer.exists():
        raise FileNotFoundError("Missing V4C trainer: {}".format(trainer))
    if not args.skip_analysis and not Path(args.analysis_script).exists():
        raise FileNotFoundError("Missing closed-loop analysis script: {}".format(args.analysis_script))

    if args.mode == "smoke":
        epochs, patience, negatives = 3, 2, 5
    else:
        epochs, patience, negatives = 50, 5, 20

    total = len(datasets) * len(seeds)
    finished = 0
    for dataset in datasets:
        for seed in seeds:
            finished += 1
            print("\n" + "=" * 120)
            print("V4C RUN {}/{}: {} seed{} ({})".format(finished, total, dataset, seed, args.mode))
            print("=" * 120)

            a0_path, a3_path = resolve_paths(args, dataset, seed)
            print("A0 = {}".format(a0_path))
            print("A3 = {}".format(a3_path))

            train_command = [
                sys.executable,
                str(trainer),
                "--base_module",
                args.base_module,
                "--dataset",
                dataset,
                "--seed",
                str(seed),
                "--a0_path",
                a0_path,
                "--a3_path",
                a3_path,
                "--output_dir",
                args.train_output_root,
                "--epochs",
                str(epochs),
                "--patience",
                str(patience),
                "--negatives_per_positive",
                str(negatives),
                "--alpha_reg",
                str(args.alpha_reg),
                "--preference_beta",
                str(args.preference_beta),
                "--direction_beta",
                str(args.direction_beta),
                "--direction_margin_a0",
                str(args.direction_margin_a0),
                "--direction_margin_a3",
                str(args.direction_margin_a3),
                "--direction_a0_weight",
                str(args.direction_a0_weight),
                "--direction_a3_weight",
                str(args.direction_a3_weight),
                "--device",
                args.device,
            ]
            train_log = Path(args.train_log_root) / dataset / "seed{}_v4c_train.log".format(seed)
            run_and_tee(train_command, train_log)

            run_dir = Path(args.train_output_root) / dataset / "seed{}".format(seed)
            model_path = run_dir / "cagate_v4_model.pt"
            result_json = run_dir / "cagate_v4_results.json"
            if not model_path.exists() or not result_json.exists():
                raise RuntimeError(
                    "Training finished but expected V4-compatible outputs were not found: {} and {}".format(
                        model_path, result_json
                    )
                )

            if not args.skip_analysis:
                analysis_command = [
                    sys.executable,
                    args.analysis_script,
                    "--dataset",
                    dataset,
                    "--seed",
                    str(seed),
                    "--a0_path",
                    a0_path,
                    "--a3_path",
                    a3_path,
                    "--model_path",
                    str(model_path),
                    "--result_json",
                    str(result_json),
                    "--output_dir",
                    args.closed_loop_output_root,
                    "--device",
                    args.device,
                ]
                analysis_log = Path(args.closed_loop_log_root) / dataset / "seed{}_v4c_closed_loop.log".format(seed)
                run_and_tee(analysis_command, analysis_log)

    print("\nAll requested V4C runs completed.")
    if not args.skip_analysis:
        print("Next: python summarize_v4c_closed_loop.py")


if __name__ == "__main__":
    main()
