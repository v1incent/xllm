import math
from typing import Any

from xllm_regression import fixed_prefix
from xllm_regression.io import require


def _key(record: dict) -> tuple:
    return record["case_id"], record["sample_id"], record["request_sequence"]


def validate_outputs(records: list[dict], case: dict) -> None:
    if case["identity"]["adapter"] == fixed_prefix.ADAPTER:
        fixed_prefix.validate_outputs(records, case)
        return
    samples = case["samples"]
    expected = [
        (case["case_id"], sample["sample_id"], sequence)
        for sequence, sample in enumerate(samples * case["workload"]["repeat"])
    ]
    require([_key(row) for row in records] == expected, "Missing, duplicate or out-of-order responses")
    for row in records:
        require(row["schema_version"] == 1, "Invalid output schema")
        response = row["response"]
        require(type(response["status"]) is int and response["status"] == 0, f"API failure: {response.get('error')}")
        choices = response["choices"]
        require(isinstance(choices, list), "Invalid choices")
        require(not case["policy"]["require_choices"] or bool(choices), "Empty choices")
        require(len({choice["index"] for choice in choices}) == len(choices), "Duplicate choice index")
        for choice in choices:
            require(type(choice["index"]) is int and choice["index"] >= 0, "Invalid choice index")
            require(isinstance(choice["token_ids"], list) and choice["token_ids"], "Missing generated token IDs")
            require(len(choice["token_ids"]) <= case["request"]["max_tokens"], "Too many generated tokens")
            require(all(type(token) is int and token >= 0 for token in choice["token_ids"]), "Invalid token ID")
            scores = choice["logprobs"]
            choice_scores = case["policy"].get("score_source", "choice_logprobs") == "choice_logprobs"
            require(
                not case["policy"]["require_logprobs"] or not choice_scores or len(scores) == len(choice["token_ids"]),
                "Missing token scores",
            )
            require(
                all(type(score["logprob"]) in (int, float) and math.isfinite(score["logprob"]) for score in scores),
                "Non-finite token score",
            )
            require(
                not choice_scores or not scores or [score["token_id"] for score in scores] == choice["token_ids"],
                "Token/score alignment mismatch",
            )
        tensors = response["output_tensors"]
        names = [tensor["name"] for tensor in tensors]
        require(len(set(names)) == len(names), "Duplicate output tensor name")
        require(set(case["policy"]["required_tensors"]) <= set(names), "Missing required output tensor")
        for tensor in tensors:
            shape = tensor["shape"]
            require(
                isinstance(shape, list) and all(type(size) is int and size >= 0 for size in shape),
                "Invalid output shape",
            )
            require(math.prod(shape) == len(tensor["values"]), "Output size mismatch")
            require(type(tensor["dtype"]) is int and tensor["dtype"] in (1, 6, 7, 8), "Unsupported output dtype")
            if tensor["dtype"] == 1:
                require(
                    all(type(value) in (int, float) and math.isfinite(value) for value in tensor["values"]),
                    "Invalid float output",
                )
            elif tensor["dtype"] == 6:
                require(
                    all(type(value) is int and -(2**31) <= value < 2**31 for value in tensor["values"]),
                    "Invalid int32 output",
                )
            elif tensor["dtype"] == 7:
                require(
                    all(
                        isinstance(value, str) and value.lstrip("-").isdigit() and -(2**63) <= int(value) < 2**63
                        for value in tensor["values"]
                    ),
                    "Invalid int64 output",
                )
            else:
                require(all(isinstance(value, str) for value in tensor["values"]), "Invalid string output")
        rec_outputs = response["rec_outputs"]
        require(len({entry["index"] for entry in rec_outputs}) == len(rec_outputs), "Duplicate REC output index")
        require(
            {entry["index"] for entry in rec_outputs} <= {choice["index"] for choice in choices},
            "Unknown REC choice index",
        )
        if case["policy"]["require_logprobs"] and case["policy"].get("score_source") == "rec_token_logprobs":
            by_index = {entry["index"]: entry for entry in rec_outputs}
            for choice in choices:
                require(choice["index"] in by_index, "Missing REC score entry")
                require(
                    len(by_index[choice["index"]]["rec_token_logprobs"]) == len(choice["token_ids"]),
                    "Missing token-aligned REC scores",
                )
        for entry in rec_outputs:
            require(
                all(type(score) in (int, float) and math.isfinite(score) for score in entry["rec_token_logprobs"]),
                "Invalid REC score",
            )
            require(
                all(isinstance(item, str) and item.lstrip("-").isdigit() for item in entry["item_ids"]),
                "Invalid item ID",
            )
            if case["init"]["enable_extended_item_info"]:
                require(
                    len(entry["item_dids"]) == len(entry["item_types"]) == len(entry["item_ids"]),
                    "Extended item alignment mismatch",
                )


def _differences(expected: Any, actual: Any, path: str, policy: dict, result: list[dict]) -> None:
    if len(result) >= 100:
        return
    if type(expected) is float and type(actual) in (int, float):
        equal = (
            math.isfinite(expected)
            and math.isfinite(actual)
            and math.isclose(expected, actual, abs_tol=policy["atol"], rel_tol=policy["rtol"])
        )
    elif type(expected) is not type(actual):
        equal = False
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            result.append({"path": path, "expected_keys": sorted(expected), "actual_keys": sorted(actual)})
            return
        for key in expected:
            _differences(expected[key], actual[key], f"{path}.{key}", policy, result)
        return
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            result.append({"path": path, "expected_length": len(expected), "actual_length": len(actual)})
            return
        for index, (left, right) in enumerate(zip(expected, actual)):
            _differences(left, right, f"{path}[{index}]", policy, result)
        return
    else:
        equal = expected == actual
    if not equal:
        result.append({"path": path, "expected": expected, "actual": actual})


def compare(expected: list[dict], actual: list[dict], case: dict) -> dict:
    validate_outputs(expected, case)
    validate_outputs(actual, case)
    differences = []
    for left, right in zip(expected, actual):
        fixed = case["identity"]["adapter"] == fixed_prefix.ADAPTER
        _differences(
            fixed_prefix.comparable_response(left["response"], case["policy"]) if fixed else left["response"],
            fixed_prefix.comparable_response(right["response"], case["policy"]) if fixed else right["response"],
            f"request[{right['request_sequence']}].response",
            case["policy"],
            differences,
        )
    status = "PASS" if not differences else "FAIL"
    if case["policy"]["item_mode"] == "diagnostic":
        status = "DIAGNOSTIC"
    return {"status": status, "differences": differences, "detail_limit": 100, "requests_compared": len(actual)}
