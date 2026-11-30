import copy
import itertools
import math
from pathlib import Path
from typing import Any

from xllm_regression import fixed_prefix
from xllm_regression.io import (
    contained,
    digest,
    fields,
    finite,
    load,
    positive,
    require,
    verify_file,
)

INIT_DEFAULTS = {
    "rec_worker_max_concurrency": 2,
    "beam_width": 128,
    "max_decode_rounds": 3,
    "max_cache_size": 1073741824,
    "max_memory_utilization": 0.55,
    "max_tokens_per_batch": 4096,
    "max_seqs_per_batch": 1,
    "enable_constrained_decoding": True,
    "enable_convert_tokens_to_item": True,
    "enable_extended_item_info": True,
    "enable_output_sku_logprobs": True,
    "each_conversion_threshold": 1,
    "total_conversion_threshold": 384,
    "enable_multistream_perf_mode": True,
    "enable_graph": False,
    "enable_graph_mode_decode_no_padding": False,
    "enable_prefill_piecewise_graph": False,
    "enable_chunked_prefill": False,
    "enable_prefix_cache": False,
}
REQUEST_DEFAULTS = {
    "beam_width": 128,
    "num_return_sequences": 128,
    "top_logprobs": 128,
    "max_tokens": 3,
    "ignore_eos": True,
    "logprobs": True,
}
WORKLOAD_DEFAULTS = {
    "repeat": 1,
    "warmup": 0,
    "timeout_ms": 120000,
    "case_timeout_s": 600,
}
POLICY_DEFAULTS = {
    "atol": 0.0,
    "rtol": 0.0,
    "item_mode": "exact",
    "score_source": "rec_token_logprobs",
    "require_choices": True,
    "require_logprobs": True,
    "required_tensors": ["rec_result", "item_did", "item_type"],
}
FIXED_INIT_DEFAULTS = INIT_DEFAULTS | {
    "rec_worker_max_concurrency": 1,
    "max_memory_utilization": 1.0,
    "max_tokens_per_batch": 8192,
    "enable_extended_item_info": False,
    "enable_multistream_perf_mode": False,
    "total_conversion_threshold": 256,
    "enable_onerec_fixed_prefix": True,
    "enable_onerec_async_perf": False,
    "enable_onerec_prefill_acl_graph": False,
    "enable_rec_fast_sampler": True,
    "max_tokens_for_graph_mode": 20480,
}
FIXED_REQUEST_DEFAULTS = REQUEST_DEFAULTS | {"temperature": 0.0}
FIXED_WORKLOAD_DEFAULTS = WORKLOAD_DEFAULTS | {"client_threads": 1}


def _options(value: dict, defaults: dict, section: str) -> dict:
    fields(value, set(), set(defaults))
    result = defaults | value
    for key, expected in defaults.items():
        actual = result[key]
        if type(expected) is bool:
            require(type(actual) is bool, f"{section}.{key} must be bool")
        elif type(expected) is int:
            minimum = 0 if key == "warmup" else 1
            require(type(actual) is int and minimum <= actual < 2**32, f"Invalid {section}.{key}")
        elif type(expected) is float:
            finite(actual, f"{section}.{key}")
    return result


def load_dataset(path: Path) -> tuple[list[dict], dict]:
    document = load(path)
    fields(document, {"schema_version", "id", "source_kind", "samples"})
    require(document["schema_version"] == 1, "Unsupported dataset schema")
    require(document["source_kind"] in ("real", "synthetic"), "Invalid source_kind")
    require(isinstance(document["samples"], list) and document["samples"], "Dataset must contain samples")
    seen = set()
    samples = []
    identities = []
    for sample in document["samples"]:
        fields(sample, {"sample_id", "tensors"}, {"fixed_prefix", "expected_status", "beam_width"})
        require("fixed_prefix" in sample or "beam_width" not in sample, "Sample beam needs fixed payload")
        require("fixed_prefix" in sample or "expected_status" not in sample, "Expected status needs fixed payload")
        extra = fixed_prefix.sample_options(sample) if "fixed_prefix" in sample else {}
        sample_id = sample["sample_id"]
        require(isinstance(sample_id, str) and sample_id and sample_id not in seen, "Duplicate/invalid sample_id")
        seen.add(sample_id)
        require(isinstance(sample["tensors"], list) and sample["tensors"], "Missing input tensors")
        names = set()
        tensors = []
        for tensor in sample["tensors"]:
            fields(tensor, {"name", "dtype", "shape", "file", "sha256"})
            require(
                isinstance(tensor["name"], str) and tensor["name"] and tensor["name"] not in names,
                "Duplicate/invalid tensor name",
            )
            names.add(tensor["name"])
            require(tensor["dtype"] == "float32", "v1 REC inputs require float32 LE")
            shape = tensor["shape"]
            require(isinstance(shape, list) and 0 < len(shape) <= 8, "Invalid rank")
            for dimension in shape:
                positive(dimension, "tensor dimension", 2**31 - 1)
            byte_count = math.prod(shape) * 4
            require(byte_count < 2**40, "Tensor too large")
            tensor_path = contained(path.parent, tensor["file"])
            verify_file(tensor_path, tensor["sha256"])
            require(tensor_path.stat().st_size == byte_count, "Tensor size mismatch")
            tensors.append(tensor | {"file": str(tensor_path)})
        samples.append({"sample_id": sample_id, "tensors": tensors, **extra})
        identities.append(
            {
                "sample_id": sample_id,
                "tensors": [{key: value for key, value in tensor.items() if key != "file"} for tensor in tensors],
                **extra,
            }
        )
    return samples, {
        "id": document["id"],
        "source_kind": document["source_kind"],
        "samples": identities,
    }


def _model(path: Path) -> tuple[dict, dict]:
    model = load(path)
    fields(model, {"schema_version", "id", "path", "files", "vocab", "inputs"}, {"api_model_id", "vocab_format"})
    require(model["schema_version"] == 1, "Unsupported model schema")
    root = (path.parent / model["path"]).resolve()
    require(isinstance(model["files"], dict) and model["files"], "Missing model files")
    require(model["vocab"] in model["files"], "Vocabulary must be hashed")
    require("config.json" in model["files"], "config.json must be hashed")
    require(any(name.endswith(".safetensors") for name in model["files"]), "Model weights must be hashed")
    for name, expected in model["files"].items():
        verify_file(contained(root, name), expected)
    discovered = {str(item.relative_to(root)) for item in root.rglob("*.safetensors")}
    require(discovered <= model["files"].keys(), "Unregistered weight file")
    for name in ("tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json"):
        require(not (root / name).exists() or name in model["files"], f"Unregistered model file: {name}")
    require(isinstance(model["inputs"], dict) and model["inputs"], "Missing input contract")
    for name, shape in model["inputs"].items():
        require(isinstance(name, str) and isinstance(shape, list) and shape, "Invalid model input contract")
        require(all(item == -1 or type(item) is int and item > 0 for item in shape), "Invalid model dimension")
    model["api_model_id"] = model.get("api_model_id", root.name)
    identity = {key: model[key] for key in ("id", "api_model_id", "files", "vocab", "inputs")}
    if "vocab_format" in model:
        require(model["vocab_format"] == fixed_prefix.VOCAB_FORMAT, "Unsupported vocabulary format")
        identity["vocab_format"] = model["vocab_format"]
    return model | {"path": str(root)}, identity


def _policy(value: dict) -> dict:
    fields(value, set(), set(POLICY_DEFAULTS))
    result = POLICY_DEFAULTS | value
    for key in ("atol", "rtol"):
        finite(result[key], key)
        require(result[key] >= 0, "Negative tolerance")
    require(result["item_mode"] in ("exact", "diagnostic"), "Unsupported item_mode")
    require(result["score_source"] in ("rec_token_logprobs", "choice_logprobs"), "Unsupported score_source")
    require(all(type(result[key]) is bool for key in ("require_choices", "require_logprobs")), "Invalid policy flag")
    require(
        isinstance(result["required_tensors"], list)
        and all(isinstance(name, str) for name in result["required_tensors"]),
        "Invalid required_tensors",
    )
    return result


def plan(path: Path) -> dict:
    document = load(path)
    fields(document, {"schema_version", "suite_id", "environment_id", "profiles", "cases"})
    require(document["schema_version"] == 1, "Unsupported suite schema")
    require(isinstance(document["cases"], list) and document["cases"], "Empty suite")
    profiles = document["profiles"]
    fields(profiles, {"init", "request", "workload", "policy"})
    cases = []
    model_cache = {}
    dataset_cache = {}
    for spec in document["cases"]:
        fields(
            spec,
            {
                "name",
                "model",
                "dataset",
                "adapter",
                "init_profile",
                "request_profile",
                "workload_profile",
                "check_policy",
            },
            {"matrix", "bindings"},
        )
        require(spec["adapter"] in ("rec_tensors_v1", fixed_prefix.ADAPTER), "Unsupported adapter")
        fixed = spec["adapter"] == fixed_prefix.ADAPTER
        model_path = (path.parent / spec["model"]).resolve()
        dataset_path = (path.parent / spec["dataset"]).resolve()
        if model_path not in model_cache:
            model_cache[model_path] = _model(model_path)
        if dataset_path not in dataset_cache:
            dataset_cache[dataset_path] = load_dataset(dataset_path)
        model, model_identity = model_cache[model_path]
        samples, dataset_identity = dataset_cache[dataset_path]
        require(all(("fixed_prefix" in sample) == fixed for sample in samples), "Adapter/dataset mismatch")
        if fixed:
            require(model.get("vocab_format") == fixed_prefix.VOCAB_FORMAT, "Explicit fixed vocabulary format required")
        for sample in samples:
            require(
                {item["name"] for item in sample["tensors"]} == model["inputs"].keys(), "Input names do not match model"
            )
            for tensor in sample["tensors"]:
                expected = model["inputs"][tensor["name"]]
                require(
                    len(expected) == len(tensor["shape"])
                    and all(want == -1 or want == actual for want, actual in zip(expected, tensor["shape"])),
                    f"Input shape mismatch: {tensor['name']}",
                )
        defaults = {
            "init": FIXED_INIT_DEFAULTS if fixed else INIT_DEFAULTS,
            "request": FIXED_REQUEST_DEFAULTS if fixed else REQUEST_DEFAULTS,
            "workload": FIXED_WORKLOAD_DEFAULTS if fixed else WORKLOAD_DEFAULTS,
        }
        profile_keys = {"init": "init_profile", "request": "request_profile", "workload": "workload_profile"}
        base = {
            section: _options(profiles[section][spec[profile_keys[section]]], value, section)
            for section, value in defaults.items()
        }
        policy = (fixed_prefix.policy_options if fixed else _policy)(profiles["policy"][spec["check_policy"]])
        matrix = spec.get("matrix", {})
        bindings = spec.get("bindings", {})
        require(
            isinstance(matrix, dict) and isinstance(bindings, dict) and matrix.keys() == bindings.keys(),
            "Matrix/bindings mismatch",
        )
        bound_fields = set()
        for axis, values in matrix.items():
            require(
                isinstance(values, list) and values and len({digest(value) for value in values}) == len(values),
                "Invalid axis",
            )
            require(isinstance(bindings[axis], list) and bindings[axis], "Missing binding")
            for binding in bindings[axis]:
                parts = binding.split(".")
                require(
                    len(parts) == 2 and parts[0] in base and parts[1] in base[parts[0]], f"Invalid binding: {binding}"
                )
                require(binding not in bound_fields, "Overlapping bindings")
                bound_fields.add(binding)
        require(math.prod(len(values) for values in matrix.values()) <= 256, "Matrix exceeds 256 combinations")
        for values in itertools.product(*matrix.values()):
            resolved = copy.deepcopy(base)
            axes = dict(zip(matrix, values))
            for axis, value in axes.items():
                for binding in bindings[axis]:
                    section, key = binding.split(".")
                    resolved[section][key] = value
            for section, section_defaults in defaults.items():
                resolved[section] = _options(resolved[section], section_defaults, section)
            require(0 < resolved["init"]["max_memory_utilization"] <= 1, "Invalid memory utilization")
            beam = resolved["init"]["beam_width"]
            require(
                all(resolved["request"][key] == beam for key in ("beam_width", "num_return_sequences", "top_logprobs")),
                "REC beam settings must agree",
            )
            require(
                resolved["request"]["max_tokens"] == resolved["init"]["max_decode_rounds"],
                "Decode rounds/max_tokens mismatch",
            )
            if fixed:
                require(resolved["init"]["enable_onerec_fixed_prefix"], "Fixed adapter requires fixed mode")
                require(not resolved["init"]["enable_onerec_async_perf"], "Fixed async mode is unsupported")
                require(
                    not resolved["init"]["enable_graph"]
                    and not resolved["init"]["enable_onerec_prefill_acl_graph"]
                    and not resolved["init"]["enable_prefill_piecewise_graph"]
                    and not resolved["init"]["enable_graph_mode_decode_no_padding"],
                    "Fixed runner currently verifies eager mode only",
                )
                require(resolved["request"]["max_tokens"] == 3, "Fixed runner requires three tokens")
                require(0 <= resolved["request"]["temperature"] <= 2, "Invalid fixed temperature")
                require(resolved["workload"]["client_threads"] <= 64, "Too many client threads")
                require(
                    not resolved["init"]["enable_extended_item_info"],
                    "Headerless fixed vocabulary has no extended items",
                )
                require(
                    all(sample.get("beam_width", beam) <= beam for sample in samples),
                    "Sample beam exceeds initialization beam",
                )
            identity = {
                "protocol": 1,
                "adapter": spec["adapter"],
                "model": model_identity,
                "dataset": dataset_identity,
                **resolved,
            }
            cases.append(
                {
                    "case_id": digest(identity),
                    "name": spec["name"],
                    "axes": axes,
                    "identity": identity,
                    "policy": policy,
                    "policy_digest": digest(policy),
                    "model": model,
                    "samples": samples,
                    **resolved,
                }
            )
    require(len({case["case_id"] for case in cases}) == len(cases), "Duplicate cases")
    return {
        "schema_version": 1,
        "suite_id": document["suite_id"],
        "environment_id": document["environment_id"],
        "cases": cases,
    }
