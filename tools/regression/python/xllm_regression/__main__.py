import argparse
import json
import subprocess
import sys
from pathlib import Path

from xllm_regression import baseline
from xllm_regression.assets import register_dataset, register_model
from xllm_regression.comparator import compare
from xllm_regression.executor import register_bundle, run
from xllm_regression.io import json_lines, load, require, write
from xllm_regression.planner import plan


def main() -> int:
    parser = argparse.ArgumentParser(description="xLLM standalone regression")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "plan", "run"):
        command = commands.add_parser(name)
        command.add_argument("--suite", type=Path, required=True)
        if name == "run":
            command.add_argument("--bundle", type=Path, required=True)
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--device", type=int, required=True)
            command.add_argument("--lock-root", type=Path, required=True)
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument("--baseline", type=Path)
            mode.add_argument("--capture", action="store_true")
    command = commands.add_parser("bundle-register")
    for name in ("library", "runner", "headers", "out"):
        command.add_argument("--" + name, type=Path, required=True)
    command.add_argument("--environment-id", required=True)
    command.add_argument("--runner-kind", choices=("rec", "fixed_prefix"), default="rec")
    command = commands.add_parser("baseline-create")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command = commands.add_parser("baseline-approve")
    for name in ("draft", "out"):
        command.add_argument("--" + name, type=Path, required=True)
    for name in ("reviewer", "note"):
        command.add_argument("--" + name, required=True)
    command = commands.add_parser("compare")
    for name in ("case", "expected", "actual", "out"):
        command.add_argument("--" + name, type=Path, required=True)
    command = commands.add_parser("model-register")
    for name in ("root", "inputs", "out"):
        command.add_argument("--" + name, type=Path, required=True)
    for name in ("vocab", "model-id"):
        command.add_argument("--" + name, required=True)
    command = commands.add_parser("dataset-register")
    command.add_argument("--spec", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    try:
        if options.command in ("validate", "plan", "run"):
            suite = plan(options.suite.resolve())
            if options.command == "run":
                result = run(
                    suite,
                    options.bundle.resolve(),
                    options.out.resolve(),
                    options.device,
                    options.lock_root.resolve(),
                    options.baseline.resolve() if options.baseline else None,
                )
            elif options.command == "validate":
                result = {"status": "VALID", "case_count": len(suite["cases"])}
            else:
                result = suite
        elif options.command == "bundle-register":
            result = register_bundle(
                options.library,
                options.runner,
                options.headers,
                options.environment_id,
                options.out,
                options.runner_kind,
            )
        elif options.command == "baseline-create":
            result = baseline.create(options.run, options.out)
        elif options.command == "baseline-approve":
            result = baseline.approve(options.draft, options.out, options.reviewer, options.note)
        elif options.command == "model-register":
            result = register_model(options.root, options.vocab, options.model_id, options.inputs, options.out)
        elif options.command == "dataset-register":
            result = register_dataset(options.spec.resolve(), options.out.resolve())
        else:
            require(not options.out.exists(), "Comparison output already exists")
            result = compare(json_lines(options.expected), json_lines(options.actual), load(options.case))
            write(options.out, result)
        sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 1 if result.get("status") in ("FAIL", "DIAGNOSTIC") else 0
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        sys.stdout.write(json.dumps({"status": "ERROR", "detail": str(error)}) + "\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
