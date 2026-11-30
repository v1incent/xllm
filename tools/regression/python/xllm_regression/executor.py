import fcntl
import os
import re
import signal
import socket
import subprocess
from pathlib import Path

from xllm_regression import fixed_prefix
from xllm_regression.baseline import verify
from xllm_regression.comparator import compare, validate_outputs
from xllm_regression.device import inspect_idle
from xllm_regression.io import (
    ValidationError,
    digest,
    file_digest,
    json_lines,
    load,
    require,
    verify_file,
    write,
)
from xllm_regression.report import report


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _ports() -> tuple[int, int]:
    with socket.socket() as master, socket.socket() as transfer:
        master.bind(("127.0.0.1", 0))
        transfer.bind(("127.0.0.1", 0))
        return master.getsockname()[1], transfer.getsockname()[1]


def register_bundle(
    library: Path, runner: Path, headers: Path, environment_id: str, destination: Path, runner_kind: str = "rec"
) -> dict:
    require(not destination.exists(), "Bundle manifest already exists")
    library = library.resolve()
    runner = runner.resolve()
    output = subprocess.check_output(["ldd", str(runner)], text=True)
    require("not found" not in output, "Missing runtime dependency")
    dependencies = {}
    for line in output.splitlines():
        tokens = line.split()
        for token in tokens:
            if token.startswith("/") and Path(token).is_file():
                dependencies[str(Path(token).resolve())] = file_digest(Path(token))
    require(str(library) in dependencies, "Runner does not load selected libxllm.so")
    require(runner_kind in ("rec", "fixed_prefix"), "Invalid runner kind")
    abi = re.search(r"^#define XLLM_C_ABI_VERSION_MAJOR\s+(\d+)", (headers / "types.h").read_text(), re.MULTILINE)
    abi_major = int(abi[1]) if abi else 1
    vendor = os.environ.get("ASCEND_CUSTOM_OPP_PATH")
    opp_assets = {}
    if vendor:
        vendor_root = Path(vendor).resolve()
        require(vendor_root.is_dir(), "Missing private OPP")
        opp_assets = {
            str(path.resolve()): file_digest(path) for path in sorted(vendor_root.rglob("*")) if path.is_file()
        }
    if runner_kind == "fixed_prefix":
        require(abi_major == 2 and bool(opp_assets), "Fixed runner requires ABI 2 and private OPP")
        require(
            str((Path(vendor) / "op_api/lib/libcust_opapi.so").resolve()) in dependencies,
            "Fixed runner does not load selected private opapi",
        )
    value = {
        "schema_version": 1,
        "environment_id": environment_id,
        "library": str(library),
        "library_sha256": file_digest(library),
        "runner": str(runner),
        "runner_sha256": file_digest(runner),
        "headers": {name: file_digest(headers / name) for name in ("types.h", "rec.h", "default.h")},
        "runner_kind": runner_kind,
        "supported_adapters": [fixed_prefix.ADAPTER if runner_kind == "fixed_prefix" else "rec_tensors_v1"],
        "c_abi_major": abi_major,
        "adapter_source_sha256": file_digest(Path(__file__).resolve().parents[2] / "cpp" / f"{runner_kind}_runner.cpp"),
        "opp_assets": opp_assets,
        "dependencies": dependencies,
        "ldd": output,
        "environment": {
            key: value
            for key, value in os.environ.items()
            if key == "LD_LIBRARY_PATH"
            or key == "ASCEND_CUSTOM_OPP_PATH"
            or key.startswith("XLLM_")
            or key
            in (
                "ATB_HOME_PATH",
                "ASCEND_OPP_PATH",
                "TASK_QUEUE_ENABLE",
                "PER_STREAM_QUEUE",
                "PYTHONPATH",
                "PYTHONHOME",
                "ASCEND_HOME_PATH",
                "PYTORCH_NPU_INSTALL_PATH",
            )
        },
    }
    value["bundle_id"] = digest(value)
    write(destination, value)
    return value


def run(
    suite: dict, bundle_path: Path, output: Path, device: int, lock_root: Path, baseline: Path | None = None
) -> dict:
    require(type(device) is int and device >= 0, "Invalid physical device")
    require(not output.exists(), "Run destination already exists")
    bundle = load(bundle_path)
    identity = {key: value for key, value in bundle.items() if key != "bundle_id"}
    require(digest(identity) == bundle["bundle_id"], "Bundle manifest changed")
    require(bundle["environment_id"] == suite["environment_id"], "Environment mismatch")
    supported = bundle.get("supported_adapters", ["rec_tensors_v1"])
    require(all(case["identity"]["adapter"] in supported for case in suite["cases"]), "Bundle/adapter mismatch")
    for path, checksum in bundle.get("opp_assets", {}).items():
        verify_file(Path(path), checksum)
    for path, checksum in bundle["dependencies"].items():
        verify_file(Path(path), checksum)
    verify_file(Path(bundle["library"]), bundle["library_sha256"])
    verify_file(Path(bundle["runner"]), bundle["runner_sha256"])
    reference_cases = {}
    if baseline:
        reference = verify(baseline)
        require(reference["environment_id"] == suite["environment_id"], "Baseline environment mismatch")
        reference_cases = {case["case_id"]: case for case in reference["cases"]}
        for case in suite["cases"]:
            require(case["case_id"] in reference_cases, "MISSING_BASELINE")
            require(
                case["policy_digest"] == reference_cases[case["case_id"]]["policy_digest"], "Baseline policy mismatch"
            )
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parent
    manifest = suite | {
        "bundle": bundle,
        "physical_device": device,
        "framework_sha256": {path.name: file_digest(path) for path in sorted(package.glob("*.py"))},
        "baseline": str(baseline) if baseline else None,
    }
    write(output / "manifest.json", manifest)
    lock_root.mkdir(parents=True, exist_ok=True)
    summary = {"status": "RUNNING", "cases": []}
    with (lock_root / f"npu-{device}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        environment = dict(os.environ)
        environment.update(bundle["environment"])
        environment["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
        environment["XLLM_REGRESSION_RUN_ID"] = str(output)
        snapshot = subprocess.run(["npu-smi", "info"], capture_output=True, text=True)
        (output / "device_before.txt").write_text(snapshot.stdout + snapshot.stderr)
        require(snapshot.returncode == 0, "Cannot inspect NPU")
        try:
            for case in suite["cases"]:
                directory = output / "cases" / case["case_id"]
                directory.mkdir(parents=True)
                master_port, transfer_port = _ports()
                config = case | {
                    "runtime": {
                        "device": "npu:0",
                        "master_port": master_port,
                        "transfer_port": transfer_port,
                        "log_dir": "./xllm_logs",
                    }
                }
                write(directory / "resolved_case.json", config)
                item = {"case_id": case["case_id"], "status": "RUNNING"}
                process = None
                returncode = None
                try:
                    write(directory / "device.json", inspect_idle(device))
                    with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
                        process = subprocess.Popen(
                            [bundle["runner"], str(directory / "resolved_case.json")],
                            cwd=directory,
                            env=environment,
                            stdout=stdout,
                            stderr=stderr,
                            start_new_session=True,
                        )
                        write(directory / "process.json", {"pid": process.pid})
                        returncode = process.wait(timeout=case["workload"]["case_timeout_s"])
                    require(returncode == 0, f"Runner exited {returncode}")
                    events = json_lines(directory / "events.jsonl")
                    require(events[-1]["stage"] == "COMPLETE", "Missing completion event")
                    records = json_lines(directory / "actual.jsonl")
                    validate_outputs(records, case)
                    if case["identity"]["adapter"] == fixed_prefix.ADAPTER:
                        runner_summary = load(directory / "runner_summary.json")
                        expected_count = len(case["samples"]) * case["workload"]["repeat"]
                        require(
                            runner_summary["attempted"] == runner_summary["success"] == expected_count
                            and runner_summary["failed"] == 0,
                            "Incomplete fixed runner summary",
                        )
                        item["requests"] = runner_summary
                    loaded = (directory / "loaded_libraries.txt").read_text()
                    require(bundle["library"] in loaded, "Unexpected loaded library")
                    verify_file(Path(bundle["library"]), bundle["library_sha256"])
                    if baseline:
                        expected = json_lines(baseline / "cases" / case["case_id"] / "outputs.jsonl")
                        comparison = compare(expected, records, case)
                        write(directory / "diff.json", comparison)
                        item["status"] = comparison["status"]
                    else:
                        item["status"] = "CAPTURED"
                except subprocess.TimeoutExpired:
                    item.update(status="TIMEOUT", detail="Whole-case watchdog expired")
                except (ValidationError, ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
                    item.update(status="FAIL", detail=str(error))
                finally:
                    if process:
                        _stop(process)
                        returncode = process.returncode
                    outputs = directory / "actual.jsonl"
                    write(
                        directory / "exit.json",
                        {
                            "returncode": returncode,
                            "status": item["status"],
                            "outputs_sha256": file_digest(outputs) if outputs.exists() else None,
                            "events_sha256": file_digest(directory / "events.jsonl")
                            if (directory / "events.jsonl").exists()
                            else None,
                        },
                    )
                    summary["cases"].append(item)
                    report(output, summary)
        except BaseException:
            summary["status"] = "INCOMPLETE"
            report(output, summary)
            raise
    valid_status = "PASS" if baseline else "CAPTURED"
    summary["status"] = valid_status if all(item["status"] == valid_status for item in summary["cases"]) else "FAIL"
    report(output, summary)
    return summary
