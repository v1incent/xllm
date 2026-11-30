import copy
import importlib.util
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from xllm_regression import baseline
from xllm_regression.comparator import compare, validate_outputs
from xllm_regression.device import inspect_idle
from xllm_regression.executor import run
from xllm_regression.io import ValidationError, digest, file_digest, json_lines, load, write
from xllm_regression.planner import plan


class RegressionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        model = self.root / "model"
        model.mkdir()
        for name in ("config.json", "model.safetensors", "vocab.bin"):
            (model / name).write_bytes(b"test-only-not-a-real-model")
        write(
            self.root / "model.json",
            {
                "schema_version": 1,
                "id": "test",
                "path": "model",
                "vocab": "vocab.bin",
                "files": {path.name: file_digest(path) for path in model.iterdir()},
                "inputs": {"embedding": [-1, 2]},
            },
        )
        (self.root / "input.f32").write_bytes(struct.pack("<2f", 0.25, 0.5))
        write(
            self.root / "dataset.json",
            {
                "schema_version": 1,
                "id": "test",
                "source_kind": "real",
                "samples": [
                    {
                        "sample_id": "one",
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
            },
        )
        self.suite = {
            "schema_version": 1,
            "suite_id": "test",
            "environment_id": "test",
            "profiles": {
                "init": {"default": {}},
                "request": {"default": {}},
                "workload": {"default": {}},
                "policy": {
                    "default": {
                        "required_tensors": ["rec_result"],
                    }
                },
            },
            "cases": [
                {
                    "name": "test",
                    "model": "model.json",
                    "dataset": "dataset.json",
                    "adapter": "rec_tensors_v1",
                    "init_profile": "default",
                    "request_profile": "default",
                    "workload_profile": "default",
                    "check_policy": "default",
                }
            ],
        }
        self.suite_path = self.root / "suite.json"
        write(self.suite_path, self.suite)
        self.case = plan(self.suite_path)["cases"][0]
        self.outputs = [
            {
                "schema_version": 1,
                "case_id": self.case["case_id"],
                "sample_id": "one",
                "request_sequence": 0,
                "elapsed_ms": 10,
                "response": {
                    "status": 0,
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": [1, 2, 3],
                            "logprobs": [{"token_id": token, "logprob": -0.1} for token in (1, 2, 3)],
                        }
                    ],
                    "rec_outputs": [
                        {
                            "index": 0,
                            "item_ids": ["9007199254740993"],
                            "item_dids": ["did"],
                            "item_types": ["type"],
                            "rec_token_logprobs": [-0.1, -0.2, -0.3],
                        }
                    ],
                    "output_tensors": [
                        {
                            "name": "rec_result",
                            "dtype": 7,
                            "shape": [1],
                            "values": ["9007199254740993"],
                        }
                    ],
                },
            }
        ]

    def test_matrix_and_coupled_fields(self) -> None:
        self.suite["cases"][0].update(
            matrix={"pipelines": [1, 2], "beam": [32, 128]},
            bindings={
                "pipelines": ["init.rec_worker_max_concurrency"],
                "beam": [
                    "init.beam_width",
                    "request.beam_width",
                    "request.num_return_sequences",
                    "request.top_logprobs",
                ],
            },
        )
        write(self.suite_path, self.suite)
        cases = plan(self.suite_path)["cases"]
        self.assertEqual(len(cases), 4)
        self.assertEqual(len({case["case_id"] for case in cases}), 4)

    def test_unknown_parameter_rejected(self) -> None:
        self.suite["profiles"]["init"]["default"]["typo"] = True
        write(self.suite_path, self.suite)
        with self.assertRaises(ValidationError):
            plan(self.suite_path)

    def test_bool_is_not_integer(self) -> None:
        self.suite["profiles"]["init"]["default"]["beam_width"] = True
        write(self.suite_path, self.suite)
        with self.assertRaises(ValidationError):
            plan(self.suite_path)

    def test_tampered_input_rejected(self) -> None:
        (self.root / "input.f32").write_bytes(b"x")
        with self.assertRaises(ValidationError):
            plan(self.suite_path)

    def test_input_shape_and_size_rejected(self) -> None:
        document = load(self.root / "dataset.json")
        document["samples"][0]["tensors"][0]["shape"] = [2, 2]
        write(self.root / "dataset.json", document)
        with self.assertRaises(ValidationError):
            plan(self.suite_path)

    def test_duplicate_json_key_rejected(self) -> None:
        self.suite_path.write_text('{"schema_version":1,"schema_version":2}')
        with self.assertRaises(ValidationError):
            load(self.suite_path)

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "PyYAML is not installed")
    def test_duplicate_yaml_key_rejected(self) -> None:
        path = self.root / "duplicate.yaml"
        path.write_text("schema_version: 1\nschema_version: 2\n")
        with self.assertRaises(ValidationError):
            load(path)

    def test_same_output_passes(self) -> None:
        self.assertEqual(compare(self.outputs, self.outputs, self.case)["status"], "PASS")

    def test_missing_response_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            validate_outputs([], self.case)

    def test_duplicate_response_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            validate_outputs(self.outputs * 2, self.case)

    def test_changed_token_detected(self) -> None:
        changed = copy.deepcopy(self.outputs)
        changed[0]["response"]["choices"][0]["token_ids"][0] = 99
        changed[0]["response"]["choices"][0]["logprobs"][0]["token_id"] = 99
        result = compare(self.outputs, changed, self.case)
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("token_ids", result["differences"][0]["path"])

    def test_tolerance_does_not_apply_to_int64(self) -> None:
        changed = copy.deepcopy(self.outputs)
        changed[0]["response"]["output_tensors"][0]["values"] = ["9007199254740992"]
        self.case["policy"]["atol"] = 10
        self.assertEqual(compare(self.outputs, changed, self.case)["status"], "FAIL")

    def test_nonfinite_score_rejected(self) -> None:
        self.outputs[0]["response"]["choices"][0]["logprobs"][0]["logprob"] = float("nan")
        with self.assertRaises(ValidationError):
            validate_outputs(self.outputs, self.case)

    def test_truncated_jsonl_rejected(self) -> None:
        path = self.root / "truncated.jsonl"
        path.write_text(json.dumps(self.outputs[0]))
        with self.assertRaises(ValidationError):
            json_lines(path)

    def _capture(self) -> Path:
        run = self.root / "run"
        directory = run / "cases" / self.case["case_id"]
        directory.mkdir(parents=True)
        outputs = directory / "actual.jsonl"
        outputs.write_text(json.dumps(self.outputs[0]) + "\n")
        events = directory / "events.jsonl"
        events.write_text('{"stage":"COMPLETE"}\n')
        write(
            directory / "exit.json",
            {
                "returncode": 0,
                "outputs_sha256": file_digest(outputs),
                "status": "CAPTURED",
                "events_sha256": file_digest(events),
            },
        )
        write(
            run / "manifest.json",
            {
                "schema_version": 1,
                "environment_id": "test",
                "cases": [self.case],
            },
        )
        write(
            run / "summary.json",
            {
                "status": "CAPTURED",
                "cases": [{"case_id": self.case["case_id"], "status": "CAPTURED"}],
            },
        )
        return run

    def test_baseline_lifecycle_and_no_overwrite(self) -> None:
        draft = self.root / "draft"
        approved = self.root / "approved"
        baseline.create(self._capture(), draft)
        baseline.approve(draft, approved, "unit-test", "test fixture only")
        self.assertEqual(len(baseline.verify(approved)["cases"]), 1)
        with self.assertRaises(ValidationError):
            baseline.approve(draft, approved, "unit-test", "overwrite")

    def test_crash_cannot_be_baselined(self) -> None:
        run = self._capture()
        path = run / "cases" / self.case["case_id"] / "exit.json"
        result = load(path)
        result["returncode"] = -11
        write(path, result)
        with self.assertRaises(ValidationError):
            baseline.create(run, self.root / "draft")

    def test_tampered_baseline_rejected(self) -> None:
        draft = self.root / "draft"
        baseline.create(self._capture(), draft)
        (draft / "cases" / self.case["case_id"] / "outputs.jsonl").write_text("{}\n")
        with self.assertRaises(ValidationError):
            baseline.verify(draft, approved=False)

    def test_synthetic_baseline_cannot_be_approved(self) -> None:
        self.case["identity"]["dataset"]["source_kind"] = "synthetic"
        draft = self.root / "draft"
        baseline.create(self._capture(), draft)
        with self.assertRaises(ValidationError):
            baseline.approve(draft, self.root / "approved", "test", "synthetic")

    def test_physical_device_mapping(self) -> None:
        with patch(
            "xllm_regression.device.subprocess.check_output",
            side_effect=["5 1 11 11 Ascend910\n", "No process in device.\n"],
        ):
            self.assertEqual(inspect_idle(11)["card_id"], 5)

    def test_occupied_device_rejected(self) -> None:
        with (
            patch(
                "xllm_regression.device.subprocess.check_output",
                side_effect=["5 1 11 11 Ascend910\n", "Process id:123\n"],
            ),
            self.assertRaises(ValidationError),
        ):
            inspect_idle(11)

    def _execute(self, mode: str, reference: Path | None = None) -> dict:
        runner = self.root / "fake_runner"
        shutil.copyfile(Path(__file__).with_name("fake_runner.py"), runner)
        runner.chmod(0o700)
        library = self.root / "fake.so"
        library.write_bytes(b"not-an-actual-library")
        self.case.update(fixture_mode=mode, fixture_outputs=self.outputs, fixture_library=str(library))
        self.case["workload"]["case_timeout_s"] = 1
        bundle = {
            "schema_version": 1,
            "environment_id": "test",
            "environment": {},
            "dependencies": {},
            "library": str(library),
            "library_sha256": file_digest(library),
            "runner": str(runner),
            "runner_sha256": file_digest(runner),
        }
        bundle["bundle_id"] = digest(bundle)
        write(self.root / "bundle.json", bundle)
        suite = {"schema_version": 1, "environment_id": "test", "cases": [self.case]}
        with (
            patch("xllm_regression.executor.inspect_idle", return_value={}),
            patch(
                "xllm_regression.executor.subprocess.run",
                return_value=subprocess.CompletedProcess([], 0, "fake device", ""),
            ),
        ):
            return run(suite, self.root / "bundle.json", self.root / "executed", 11, self.root / "locks", reference)

    def test_executor_capture_is_not_comparison_pass(self) -> None:
        result = self._execute("success")
        self.assertEqual(result["status"], "CAPTURED")

    def test_executor_nonzero_exit_fails_despite_output(self) -> None:
        result = self._execute("exit_failure")
        self.assertEqual(result["status"], "FAIL")

    def test_executor_missing_completion_fails(self) -> None:
        result = self._execute("incomplete")
        self.assertEqual(result["status"], "FAIL")

    def test_executor_timeout_reaps_worker(self) -> None:
        result = self._execute("timeout")
        self.assertEqual(result["cases"][0]["status"], "TIMEOUT")
        result_dir = self.root / "executed" / "cases" / self.case["case_id"]
        self.assertNotEqual(load(result_dir / "exit.json")["returncode"], 0)

    def test_multiple_models(self) -> None:
        model = load(self.root / "model.json")
        model["id"] = "second"
        write(self.root / "second_model.json", model)
        second = self.suite["cases"][0] | {"name": "second", "model": "second_model.json"}
        self.suite["cases"].append(second)
        write(self.suite_path, self.suite)
        cases = plan(self.suite_path)["cases"]
        self.assertEqual(len(cases), 2)
        self.assertNotEqual(cases[0]["case_id"], cases[1]["case_id"])

    def test_float_tolerance_is_explicit(self) -> None:
        changed = copy.deepcopy(self.outputs)
        changed[0]["response"]["choices"][0]["logprobs"][0]["logprob"] += 1e-6
        self.assertEqual(compare(self.outputs, changed, self.case)["status"], "FAIL")
        self.case["policy"]["atol"] = 1e-5
        self.assertEqual(compare(self.outputs, changed, self.case)["status"], "PASS")

    def test_inconsistent_token_score_rejected(self) -> None:
        self.case["policy"]["score_source"] = "choice_logprobs"
        self.outputs[0]["response"]["choices"][0]["logprobs"][0]["token_id"] = 77
        with self.assertRaises(ValidationError):
            validate_outputs(self.outputs, self.case)

    def test_rec_prefix_scores_with_choice_summary(self) -> None:
        self.outputs[0]["response"]["choices"][0]["logprobs"] = [{"token_id": 0, "logprob": -0.3}]
        validate_outputs(self.outputs, self.case)

    def test_missing_rec_scores_rejected(self) -> None:
        self.outputs[0]["response"]["rec_outputs"][0]["rec_token_logprobs"] = []
        with self.assertRaises(ValidationError):
            validate_outputs(self.outputs, self.case)

    def test_missing_baseline_prevents_device_use(self) -> None:
        run_path = self._capture()
        draft = self.root / "draft"
        baseline.create(run_path, draft)
        approved = self.root / "approved"
        baseline.approve(draft, approved, "test", "fixture only")
        self.case["case_id"] = "f" * 64
        with self.assertRaisesRegex(ValidationError, "MISSING_BASELINE"):
            self._execute("success", approved)
        self.assertFalse((self.root / "executed").exists())


if __name__ == "__main__":
    unittest.main()
