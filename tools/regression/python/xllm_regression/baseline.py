import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from xllm_regression.comparator import validate_outputs
from xllm_regression.io import (
    file_digest,
    json_lines,
    load,
    require,
    verify_file,
    write,
)


def _checksums(root: Path) -> dict:
    return {
        str(path.relative_to(root)): file_digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "checksums.json"
    }


def verify(root: Path, approved: bool = True) -> dict:
    checksums = load(root / "checksums.json")
    require(checksums == _checksums(root), "Baseline content changed")
    if approved:
        approval = load(root / "approval.json")
        require(bool(approval["reviewer"]) and bool(approval["note"]), "Missing approval")
    manifest = load(root / "manifest.json")
    require(manifest["schema_version"] == 1, "Unsupported baseline schema")
    for case in manifest["cases"]:
        rows = json_lines(root / "cases" / case["case_id"] / "outputs.jsonl")
        validate_outputs(rows, case)
    return manifest


def create(run: Path, destination: Path) -> dict:
    manifest = load(run / "manifest.json")
    summary = load(run / "summary.json")
    require(summary["status"] in ("CAPTURED", "PASS"), "Cannot baseline a failed run")
    require(all(item["status"] in ("CAPTURED", "PASS") for item in summary["cases"]), "Incomplete baseline run")
    require(len(summary["cases"]) == len(manifest["cases"]), "Missing cases")
    require(not destination.exists(), "Draft destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp-" + uuid.uuid4().hex)
    temporary.mkdir()
    try:
        for case in manifest["cases"]:
            source = run / "cases" / case["case_id"]
            exit_info = load(source / "exit.json")
            require(exit_info["returncode"] == 0, "Nonzero runner exit")
            require(exit_info["status"] in ("CAPTURED", "PASS"), "Unsuccessful case")
            verify_file(source / "events.jsonl", exit_info["events_sha256"])
            events = json_lines(source / "events.jsonl")
            require(events[-1]["stage"] == "COMPLETE", "Incomplete lifecycle")
            outputs = source / "actual.jsonl"
            verify_file(outputs, exit_info["outputs_sha256"])
            validate_outputs(json_lines(outputs), case)
            target = temporary / "cases" / case["case_id"]
            target.mkdir(parents=True)
            shutil.copyfile(outputs, target / "outputs.jsonl")
        write(temporary / "manifest.json", manifest)
        write(temporary / "checksums.json", _checksums(temporary))
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return {"status": "DRAFT", "path": str(destination)}


def approve(draft: Path, destination: Path, reviewer: str, note: str) -> dict:
    require(bool(reviewer.strip()) and bool(note.strip()), "Reviewer and note required")
    manifest = verify(draft, approved=False)
    require(
        all(case["identity"]["dataset"]["source_kind"] == "real" for case in manifest["cases"]),
        "Synthetic runs cannot become official baselines",
    )
    require(
        all(case["policy"]["item_mode"] == "exact" for case in manifest["cases"]),
        "Diagnostic cases cannot become official baselines",
    )
    require(not destination.exists(), "Approved baseline already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp-" + uuid.uuid4().hex)
    shutil.copytree(draft, temporary)
    try:
        write(
            temporary / "approval.json",
            {
                "reviewer": reviewer,
                "note": note,
                "approved_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        write(temporary / "checksums.json", _checksums(temporary))
        for path in temporary.rglob("*"):
            if path.is_file():
                os.chmod(path, 0o444)
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return {"status": "APPROVED", "path": str(destination)}
