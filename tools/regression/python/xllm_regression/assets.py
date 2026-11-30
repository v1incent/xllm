import shutil
from pathlib import Path

from xllm_regression.io import contained, file_digest, load, require, write
from xllm_regression.planner import load_dataset


def register_model(root: Path, vocab: str, model_id: str, inputs: Path, output: Path) -> dict:
    require(not output.exists(), "Model manifest already exists")
    root = root.resolve()
    files = set(root.rglob("*.safetensors")) | set(root.glob("*.json"))
    files.add(contained(root, vocab))
    document = {
        "schema_version": 1,
        "id": model_id,
        "path": str(root),
        "vocab": vocab,
        "inputs": load(inputs),
        "files": {str(path.relative_to(root)): file_digest(path) for path in sorted(files)},
    }
    write(output, document)
    return {"status": "REGISTERED", "path": str(output), "files": len(files)}


def register_dataset(spec_path: Path, output: Path) -> dict:
    require(not output.exists(), "Dataset destination already exists")
    spec = load(spec_path)
    require(spec.get("source_kind") in ("real", "synthetic"), "Source kind is required")
    output.mkdir(parents=True)
    try:
        for sample in spec["samples"]:
            for tensor in sample["tensors"]:
                source = (spec_path.parent / tensor["file"]).resolve()
                checksum = file_digest(source)
                target = output / "blobs" / (checksum + ".f32")
                target.parent.mkdir(exist_ok=True)
                if not target.exists():
                    shutil.copyfile(source, target)
                tensor["file"] = str(target.relative_to(output))
                tensor["sha256"] = checksum
        write(output / "dataset.json", spec)
        load_dataset(output / "dataset.json")
    except BaseException:
        shutil.rmtree(output)
        raise
    return {"status": "REGISTERED", "path": str(output / "dataset.json")}
