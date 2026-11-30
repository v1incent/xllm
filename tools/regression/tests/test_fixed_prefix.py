# Copyright 2026 The xLLM Authors. All Rights Reserved.

import copy
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from xllm_regression.comparator import compare, validate_outputs
from xllm_regression.executor import register_bundle, run
from xllm_regression.fixed_prefix import ADAPTER, VOCAB_FORMAT, sample_options
from xllm_regression.io import ValidationError, digest, file_digest, load, write
from xllm_regression.planner import plan


class FixedPrefixTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"fake weights")
        (model / "vocab.bin").write_bytes(
            struct.pack("<qiii", 11, 1, 2, 3)
            + struct.pack("<qiii", 111, 1, 2, 3)
            + struct.pack("<qiii", 2**53 + 1, 1, 2, 4)
        )
        write(
            self.root / "model.json",
            {
                "schema_version": 1,
                "id": "unit",
                "path": "model",
                "vocab": "vocab.bin",
                "vocab_format": VOCAB_FORMAT,
                "files": {path.name: file_digest(path) for path in model.iterdir()},
                "inputs": {"embedding": [1, 2]},
            },
        )
        (self.root / "input.f32").write_bytes(struct.pack("<2f", 0.25, 0.5))
        self.dataset = {
            "schema_version": 1,
            "id": "unit",
            "source_kind": "synthetic",
            "samples": [
                {
                    "sample_id": "one",
                    "expected_status": 0,
                    "fixed_prefix": {"candidate_count": 1, "sid1": [1], "sid2": [2]},
                    "tensors": [
                        {
                            "name": "embedding",
                            "dtype": "float32",
                            "shape": [1, 2],
                            "file": "input.f32",
                            "sha256": file_digest(self.root / "input.f32"),
                        }
                    ],
                }
            ],
        }
        self.suite = {
            "schema_version": 1,
            "suite_id": "unit",
            "environment_id": "unit",
            "profiles": {
                "init": {"fixed": {"beam_width": 2}},
                "request": {"fixed": {"beam_width": 2, "num_return_sequences": 2, "top_logprobs": 2}},
                "workload": {"fixed": {}},
                "policy": {"fixed": {}},
            },
            "cases": [
                {
                    "name": "fixed",
                    "model": "model.json",
                    "dataset": "dataset.json",
                    "adapter": ADAPTER,
                    "init_profile": "fixed",
                    "request_profile": "fixed",
                    "workload_profile": "fixed",
                    "check_policy": "fixed",
                }
            ],
        }
        self.case = self._plan()
        self.records = [
            {
                "schema_version": 1,
                "case_id": self.case["case_id"],
                "sample_id": "one",
                "request_sequence": 0,
                "elapsed_ms": 1.0,
                "response": {
                    "status": 0,
                    "error": "",
                    "rows": [
                        {"index": 0, "sid": [1, 2, 3], "item_ids": ["11"], "rec_token_logprobs": [-1.0, -2.0, -3.0]},
                        {
                            "index": 1,
                            "sid": [1, 2, 4],
                            "item_ids": [str(2**53 + 1)],
                            "rec_token_logprobs": [-1.0, -2.0, -4.0],
                        },
                    ],
                    "output_tensors": [{"name": "rec_result", "dtype": 7, "shape": [2], "num_elements": 2}],
                },
            }
        ]

    def _plan(self) -> dict:
        write(self.root / "dataset.json", self.dataset)
        write(self.root / "suite.json", self.suite)
        return plan(self.root / "suite.json")["cases"][0]

    def test_membership_allows_random_legal_item(self) -> None:
        changed = copy.deepcopy(self.records)
        changed[0]["response"]["rows"][0]["item_ids"] = ["111"]
        self.assertEqual(compare(self.records, changed, self.case)["status"], "PASS")

    def test_exact_item_policy_detects_change(self) -> None:
        self.case["policy"]["item_mode"] = "exact"
        changed = copy.deepcopy(self.records)
        changed[0]["response"]["rows"][0]["item_ids"] = ["111"]
        self.assertEqual(compare(self.records, changed, self.case)["status"], "FAIL")

    def test_illegal_item_rejected(self) -> None:
        self.records[0]["response"]["rows"][0]["item_ids"] = ["112"]
        with self.assertRaisesRegex(ValidationError, "outside SID"):
            validate_outputs(self.records, self.case)

    def test_large_int64_is_not_float(self) -> None:
        self.records[0]["response"]["rows"][1]["item_ids"] = ["9007199254740992"]
        with self.assertRaises(ValidationError):
            validate_outputs(self.records, self.case)

    def test_strict_scores_detect_change(self) -> None:
        changed = copy.deepcopy(self.records)
        changed[0]["response"]["rows"][0]["rec_token_logprobs"][2] += 1e-6
        self.assertEqual(compare(self.records, changed, self.case)["status"], "FAIL")
        self.case["policy"]["atol"] = 1e-5
        self.assertEqual(compare(self.records, changed, self.case)["status"], "PASS")

    def test_nonfinite_scores_rejected(self) -> None:
        self.records[0]["response"]["rows"][0]["rec_token_logprobs"][0] = float("nan")
        with self.assertRaises(ValidationError):
            validate_outputs(self.records, self.case)

    def test_wrong_candidate_rejected(self) -> None:
        self.records[0]["response"]["rows"][0]["sid"][0] = 9
        with self.assertRaisesRegex(ValidationError, "another request"):
            validate_outputs(self.records, self.case)

    def test_return_width_is_not_always_beam(self) -> None:
        self.suite["profiles"]["init"]["fixed"]["beam_width"] = 128
        self.suite["profiles"]["request"]["fixed"].update(beam_width=128, num_return_sequences=128, top_logprobs=128)
        self.case = self._plan()
        self.records[0]["case_id"] = self.case["case_id"]
        validate_outputs(self.records, self.case)

    def test_duplicate_candidates_do_not_duplicate_rows(self) -> None:
        self.dataset["samples"][0]["fixed_prefix"] = {"candidate_count": 3, "sid1": [1, 1, 1], "sid2": [2, 2, 2]}
        self.case = self._plan()
        self.records[0]["case_id"] = self.case["case_id"]
        validate_outputs(self.records, self.case)

    def test_duplicate_output_sid_rejected(self) -> None:
        self.records[0]["response"]["rows"][1]["sid"] = [1, 2, 3]
        self.records[0]["response"]["rows"][1]["item_ids"] = ["11"]
        with self.assertRaisesRegex(ValidationError, "Duplicate returned"):
            validate_outputs(self.records, self.case)

    def test_empty_int64_contract(self) -> None:
        self.dataset["samples"][0]["fixed_prefix"] = {"candidate_count": 1, "sid1": [0], "sid2": [0]}
        self.case = self._plan()
        self.records[0]["case_id"] = self.case["case_id"]
        self.records[0]["response"]["rows"] = []
        self.records[0]["response"]["output_tensors"] = [
            {"name": "rec_result", "dtype": 7, "shape": [0], "num_elements": 0}
        ]
        validate_outputs(self.records, self.case)
        self.records[0]["response"]["output_tensors"][0]["dtype"] = 6
        with self.assertRaisesRegex(ValidationError, "INT64"):
            validate_outputs(self.records, self.case)

    def test_expected_invalid_request(self) -> None:
        self.dataset["samples"][0].update(
            expected_status=4, fixed_prefix={"candidate_count": 1, "sid1": [-1], "sid2": [2]}
        )
        self.case = self._plan()
        self.records[0]["case_id"] = self.case["case_id"]
        self.records[0]["response"] = {"status": 4, "error": "invalid SID", "rows": [], "output_tensors": []}
        validate_outputs(self.records, self.case)
        self.records[0]["response"]["status"] = 7
        with self.assertRaises(ValidationError):
            validate_outputs(self.records, self.case)

    def test_unsafe_short_buffer_always_rejected(self) -> None:
        for status in (0, 4):
            with self.subTest(status=status), self.assertRaisesRegex(ValidationError, "too short"):
                sample_options(
                    {"expected_status": status, "fixed_prefix": {"candidate_count": 2, "sid1": [1], "sid2": [2]}}
                )

    def test_bool_and_negative_success_sid_rejected(self) -> None:
        for value in (True, -1, 2**31):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                sample_options({"fixed_prefix": {"candidate_count": 1, "sid1": [value], "sid2": [2]}})

    def test_candidate_identity_changes(self) -> None:
        previous = self.case["case_id"]
        self.dataset["samples"][0]["fixed_prefix"]["sid2"] = [3]
        self.assertNotEqual(self._plan()["case_id"], previous)

    def test_candidate_order_and_duplicates_are_hashed(self) -> None:
        payload = self.dataset["samples"][0]["fixed_prefix"]
        payload.update(candidate_count=2, sid1=[1, 3], sid2=[2, 4])
        first = self._plan()["case_id"]
        payload.update(sid1=[3, 1], sid2=[4, 2])
        self.assertNotEqual(self._plan()["case_id"], first)

    def test_graph_and_async_rejected(self) -> None:
        for option in ("enable_graph", "enable_onerec_async_perf"):
            with self.subTest(option=option):
                self.suite["profiles"]["init"]["fixed"][option] = True
                with self.assertRaises(ValidationError):
                    self._plan()
                del self.suite["profiles"]["init"]["fixed"][option]

    def test_missing_and_reordered_records_rejected(self) -> None:
        for records in ([], self.records * 2):
            with self.subTest(records=len(records)), self.assertRaises(ValidationError):
                validate_outputs(records, self.case)

    def test_legacy_adapter_rejects_fixed_dataset(self) -> None:
        self.suite["cases"][0]["adapter"] = "rec_tensors_v1"
        with self.assertRaisesRegex(ValidationError, "Adapter/dataset"):
            self._plan()

    def test_vocabulary_format_is_explicit(self) -> None:
        model = load(self.root / "model.json")
        del model["vocab_format"]
        write(self.root / "model.json", model)
        with self.assertRaisesRegex(ValidationError, "vocabulary format"):
            self._plan()

    def test_bundle_preserves_cann_python_environment(self) -> None:
        headers = self.root / "headers"
        headers.mkdir()
        for name in ("types.h", "rec.h", "default.h"):
            (headers / name).write_text("#define XLLM_C_ABI_VERSION_MAJOR 2\n")
        library = self.root / "libxllm.so"
        runner = self.root / "fixed_prefix_runner"
        vendor = self.root / "vendor"
        opapi = vendor / "op_api/lib/libcust_opapi.so"
        opapi.parent.mkdir(parents=True)
        for path in (library, runner, opapi):
            path.write_bytes(b"test fixture")
        environment = {
            "ASCEND_CUSTOM_OPP_PATH": str(vendor),
            "PYTHONPATH": "/existing/cann/tbe:/existing/framework/python",
            "ASCEND_HOME_PATH": "/existing/cann",
        }
        with (
            patch.dict("os.environ", environment, clear=True),
            patch(
                "xllm_regression.executor.subprocess.check_output",
                return_value=f"libxllm.so => {library} (0x0)\nlibcust_opapi.so => {opapi} (0x0)\n",
            ),
        ):
            bundle = register_bundle(library, runner, headers, "unit", self.root / "bundle.json", "fixed_prefix")
        self.assertEqual(bundle["environment"]["PYTHONPATH"], environment["PYTHONPATH"])
        self.assertEqual(bundle["supported_adapters"], [ADAPTER])
        self.assertEqual(bundle["c_abi_major"], 2)

    def test_wrong_runner_is_rejected_before_device_use(self) -> None:
        bundle = {"schema_version": 1, "environment_id": "unit", "supported_adapters": ["rec_tensors_v1"]}
        bundle["bundle_id"] = digest(bundle)
        write(self.root / "bundle.json", bundle)
        with (
            patch("xllm_regression.executor.inspect_idle") as inspect,
            self.assertRaisesRegex(ValidationError, "Bundle/adapter"),
        ):
            run(
                {"environment_id": "unit", "cases": [self.case]},
                self.root / "bundle.json",
                self.root / "run",
                12,
                self.root / "locks",
            )
        inspect.assert_not_called()
        self.assertFalse((self.root / "run").exists())


if __name__ == "__main__":
    unittest.main()
