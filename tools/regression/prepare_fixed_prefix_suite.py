# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Register existing graph3 JSON replay data without generating new inputs."""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))
from xllm_regression.assets import register_dataset, register_model
from xllm_regression.fixed_prefix import ADAPTER, VOCAB_FORMAT, vocabulary
from xllm_regression.io import file_digest, load, require, write
from xllm_regression.planner import plan


def prepare(data_dir: Path, model: Path, vocab: str, output: Path, limit: int) -> dict:
    require(not output.exists(), "Fixture destination already exists")
    files = sorted(data_dir.glob("*.json"))[:limit]
    require(bool(files) and limit > 0, "Missing input JSON files")
    output.mkdir(parents=True)
    source = output / "source_blobs"
    source.mkdir()
    samples = []
    identities = []
    api_model_id = None
    input_shapes = None
    for path in files:
        document = load(path)
        require(document["version"] == 1 and document["synthetic"] is True, "Expected labeled synthetic v1 replay")
        require(Path(document["model"]).resolve() == model.resolve(), "Replay model differs from selected model")
        require(Path(document["vocab"]).resolve() == (model / vocab).resolve(), "Replay vocabulary differs")
        if api_model_id is None:
            api_model_id = document["model_id"]
        require(api_model_id == document["model_id"], "Mixed API model IDs")
        descriptors = []
        for name, tensor in document["tensors"].items():
            shape = tensor["shape"]
            values = tensor["data"]
            require(tensor["dtype"] == "float32" and math.prod(shape) == len(values), "Invalid replay tensor")
            require(
                all(type(value) in (int, float) and math.isfinite(value) for value in values), "Invalid replay value"
            )
            blob = struct.pack("<" + str(len(values)) + "f", *values)
            require(list(struct.unpack("<" + str(len(values)) + "f", blob)) == values, "FP32 roundtrip changed values")
            target = source / f"{path.stem}_{name}.f32"
            target.write_bytes(blob)
            descriptors.append({"name": name, "dtype": "float32", "shape": shape, "file": str(target)})
        if input_shapes is None:
            input_shapes = {
                item["name"]: ([-1, *item["shape"][1:]] if item["name"] == "sparse_embedding" else item["shape"])
                for item in descriptors
            }
        pairs = document["candidates"]
        require(isinstance(pairs, list) and pairs, "Missing replay candidates")
        samples.append(
            {
                "sample_id": str(document["id"]),
                "tensors": descriptors,
                "fixed_prefix": {
                    "candidate_count": len(pairs),
                    "sid1": [pair[0] for pair in pairs],
                    "sid2": [pair[1] for pair in pairs],
                },
            }
        )
        identities.append(
            {
                "path": str(path.resolve()),
                "sha256": file_digest(path),
                "id": document["id"],
                "tensor_sha256": {item["name"]: file_digest(Path(item["file"])) for item in descriptors},
            }
        )
    write(output / "inputs.json", input_shapes)
    register_model(model, vocab, "graph3_fixed_prefix", output / "inputs.json", output / "model.json")
    manifest = load(output / "model.json")
    manifest.update(api_model_id=api_model_id, vocab_format=VOCAB_FORMAT)
    write(output / "model.json", manifest)
    _, prefixes = vocabulary(str((model / vocab).resolve()), manifest["files"][vocab])
    missing = (0, 0)
    while missing in prefixes:
        missing = (0, missing[1] + 1)
    require(missing[1] < 1000, "No conservative missing prefix found")
    base = samples[0]
    first1, first2 = base["fixed_prefix"]["sid1"][0], base["fixed_prefix"]["sid2"][0]
    boundaries = []
    definitions = [
        ("missing_arrays", 0, None, None, 4),
        ("missing_sid2", 1, [first1], None, 4),
        ("zero_with_arrays", 0, [first1], [first2], 4),
        ("negative_sid", 1, [-1], [first2], 4),
        ("out_of_range_sid", 1, [2**31 - 1], [first2], 4),
        ("beam_one", 1, [first1], [first2], 0),
        ("duplicate_prefix", 3, [first1] * 3, [first2] * 3, 0),
        ("empty_result", 1, [missing[0]], [missing[1]], 0),
        ("filtered_mixed", 3, [first1, missing[0], first1], [first2, missing[1], first2], 0),
    ]
    for name, count, sid1, sid2, status in definitions:
        boundaries.append(
            base
            | {
                "sample_id": name,
                "expected_status": status,
                "beam_width": 1,
                "fixed_prefix": {"candidate_count": count, "sid1": sid1, "sid2": sid2},
            }
        )
    ragged = []
    require(len(samples) >= 4, "At least four samples are needed for ragged replay")
    for sample, count, beam in zip(samples, (1, 2, 7, 32), (1, 2, 4, 16)):
        payload = sample["fixed_prefix"]
        unique = list(dict.fromkeys(zip(payload["sid1"], payload["sid2"])))
        require(len(unique) >= count, "Insufficient real replay prefixes for ragged case")
        pairs = unique[:count]
        ragged.append(
            sample
            | {
                "beam_width": beam,
                "fixed_prefix": {
                    "candidate_count": count,
                    "sid1": [pair[0] for pair in pairs],
                    "sid2": [pair[1] for pair in pairs],
                },
            }
        )
    for name, rows in (("full", samples), ("boundary", boundaries), ("ragged", ragged)):
        spec = output / f"{name}_spec.json"
        write(spec, {"schema_version": 1, "id": f"fixed_prefix_{name}", "source_kind": "synthetic", "samples": rows})
        register_dataset(spec, output / f"{name}_dataset")
    profiles = {
        "init": {"serial": {}, "concurrent": {"max_seqs_per_batch": 4}},
        "request": {"fixed": {}},
        "workload": {
            "serial": {"warmup": 2},
            "boundary": {"warmup": 0},
            "concurrent": {"warmup": 0, "client_threads": 4},
        },
        "policy": {"strict": {}},
    }
    cases = []
    for name, init, workload in (
        ("full", "serial", "serial"),
        ("boundary", "serial", "boundary"),
        ("ragged", "serial", "boundary"),
        ("ragged", "concurrent", "concurrent"),
    ):
        cases.append(
            {
                "name": f"{name}_{init}",
                "model": "model.json",
                "dataset": f"{name}_dataset/dataset.json",
                "adapter": ADAPTER,
                "init_profile": init,
                "request_profile": "fixed",
                "workload_profile": workload,
                "check_policy": "strict",
            }
        )
    suite = {
        "schema_version": 1,
        "suite_id": "fixed_prefix_technical",
        "environment_id": "hc100_cann9",
        "profiles": profiles,
        "cases": cases,
    }
    write(output / "suite.json", suite)
    resolved = plan(output / "suite.json")
    write(output / "plan.json", resolved)
    write(
        output / "import_identity.json",
        {
            "source_kind": "synthetic",
            "source_json": identities,
            "note": "Existing inputs and candidates imported; no candidate generation or padding.",
        },
    )
    return {"status": "REGISTERED", "samples": len(samples), "cases": len(cases), "suite": str(output / "suite.json")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(prepare(args.data_dir, args.model, args.vocab, args.out, args.limit)) + "\n")


if __name__ == "__main__":
    main()
