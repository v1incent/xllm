# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Versioned fixed-prefix replay and output contract, separate from REC v1."""

import copy
import math
import struct
from functools import lru_cache
from pathlib import Path

from xllm_regression.io import fields, finite, require, verify_file

ADAPTER = "fixed_prefix_tensors_v1"
VOCAB_FORMAT = "sid_item_qiii_v1"
POLICY_DEFAULTS = {"atol": 0.0, "rtol": 0.0, "item_mode": "membership"}


def sample_options(sample: dict) -> dict:
    payload = sample["fixed_prefix"]
    fields(payload, {"candidate_count", "sid1", "sid2"})
    count = payload["candidate_count"]
    require(type(count) is int and 0 <= count <= 4096, "Invalid candidate_count")
    status = sample.get("expected_status", 0)
    require(type(status) is int and status in (0, 4), "Expected status must be success or invalid request")
    for name in ("sid1", "sid2"):
        values = payload[name]
        require(values is None or isinstance(values, list), f"Invalid {name} array")
        if values is not None:
            require(len(values) <= 4096 and len(values) >= count, "Candidate buffer too short")
            require(all(type(value) is int and -(2**31) <= value < 2**31 for value in values), "Invalid SID integer")
        if status == 0:
            require(values is not None and len(values) == count, "Successful request needs exact candidate arrays")
            require(all(value >= 0 for value in values), "Negative successful SID")
    require(status != 0 or count > 0, "Successful fixed request needs candidates")
    result = {"fixed_prefix": copy.deepcopy(payload), "expected_status": status}
    if "beam_width" in sample:
        beam = sample["beam_width"]
        require(type(beam) is int and 0 < beam <= 4096, "Invalid sample beam")
        result["beam_width"] = beam
    return result


def policy_options(value: dict) -> dict:
    fields(value, set(), set(POLICY_DEFAULTS))
    result = POLICY_DEFAULTS | value
    for name in ("atol", "rtol"):
        finite(result[name], name)
        require(result[name] >= 0, "Negative tolerance")
    require(result["item_mode"] in ("membership", "exact"), "Unsupported fixed item policy")
    return result


@lru_cache(maxsize=2)
def vocabulary(path: str, checksum: str) -> tuple[dict, dict]:
    source = Path(path)
    verify_file(source, checksum)
    require(source.stat().st_size > 0 and source.stat().st_size % 20 == 0, "Invalid headerless qiii vocabulary")
    items = {}
    prefixes = {}
    record = struct.Struct("<qiii")
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(record.size * 65536), b""):
            for item, sid1, sid2, sid3 in record.iter_unpack(block):
                require(min(sid1, sid2, sid3) >= 0, "Negative vocabulary SID")
                items.setdefault((sid1, sid2, sid3), set()).add(item)
                prefixes.setdefault((sid1, sid2), set()).add(sid3)
    return items, prefixes


def _vocabulary(case: dict) -> tuple[dict, dict]:
    model = case["model"]
    require(model.get("vocab_format") == VOCAB_FORMAT, "Explicit fixed vocabulary format required")
    return vocabulary(str(Path(model["path"]) / model["vocab"]), model["files"][model["vocab"]])


def validate_outputs(records: list[dict], case: dict) -> None:
    samples = case["samples"] * case["workload"]["repeat"]
    expected = [(case["case_id"], sample["sample_id"], index) for index, sample in enumerate(samples)]
    actual = [(row["case_id"], row["sample_id"], row["request_sequence"]) for row in records]
    require(actual == expected, "Missing, duplicate or out-of-order fixed responses")
    items, prefixes = _vocabulary(case)
    for sample, record in zip(samples, records):
        require(record["schema_version"] == 1, "Invalid fixed output schema")
        response = record["response"]
        status = response["status"]
        require(type(status) is int and status == sample["expected_status"], "Unexpected fixed API status")
        rows = response["rows"]
        require(isinstance(rows, list), "Invalid fixed rows")
        if status != 0:
            require(not rows and bool(response["error"]), "Invalid expected-error response")
            continue
        payload = sample["fixed_prefix"]
        count = payload["candidate_count"]
        allowed = set(zip(payload["sid1"][:count], payload["sid2"][:count]))
        beam = sample.get("beam_width", case["request"]["beam_width"])
        width = min(beam, sum(len(prefixes.get(pair, ())) for pair in allowed))
        require(len(rows) == width, f"Incorrect fixed result width: expected {width}")
        require([row["index"] for row in rows] == list(range(width)), "Incorrect fixed ranking indices")
        sid_rows = []
        for row in rows:
            sid = row["sid"]
            require(isinstance(sid, list) and len(sid) == 3, "Fixed result needs three SIDs")
            require(all(type(value) is int and value >= 0 for value in sid), "Invalid returned SID")
            require(tuple(sid[:2]) in allowed, "Candidate belongs to another request")
            sid_rows.append(tuple(sid))
            scores = row["rec_token_logprobs"]
            require(isinstance(scores, list) and len(scores) == 3, "Fixed result needs three scores")
            require(
                all(type(score) in (int, float) and math.isfinite(score) for score in scores), "Invalid fixed score"
            )
            ids = row["item_ids"]
            require(isinstance(ids, list) and ids, "Missing fixed items")
            require(
                all(
                    isinstance(item, str) and item.lstrip("-").isdigit() and -(2**63) <= int(item) < 2**63
                    for item in ids
                ),
                "Invalid fixed INT64 item",
            )
            require(all(int(item) in items.get(tuple(sid), ()) for item in ids), "Item outside SID vocabulary")
        require(len(set(sid_rows)) == len(sid_rows), "Duplicate returned fixed SID")
        tensors = response["output_tensors"]
        require(isinstance(tensors, list) and tensors, "Missing fixed raw tensor descriptors")
        for tensor in tensors:
            shape = tensor["shape"]
            require(isinstance(shape, list) and shape, "Missing fixed output shape")
            require(all(type(size) is int and size >= 0 for size in shape), "Invalid fixed output shape")
            require(math.prod(shape) == tensor["num_elements"], "Incorrect fixed tensor element count")
        if width == 0:
            require(
                any(
                    tensor["dtype"] == 7 and tensor["shape"] == [0] and tensor["num_elements"] == 0
                    for tensor in tensors
                ),
                "Empty fixed result must contain INT64[0]",
            )


def comparable_response(response: dict, policy: dict) -> dict:
    result = copy.deepcopy(response)
    if policy["item_mode"] == "membership":
        for row in result["rows"]:
            del row["item_ids"]
    return result
