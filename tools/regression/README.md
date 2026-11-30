# xLLM standalone regression

Git distributes the framework source in `tools/regression`. In the HC100
development environment, its runtime installation lives at
`/export/home/zhangshaohua15/xllm_regression`, separately from the xLLM checkout.
No machine-specific symlink, model data, captured requests, library bundles or
test results are shipped in Git. It does not rebuild xLLM,
deploy predictor, or change system OPP packages. Python 3.11+ and PyYAML 6 are
required. JSON configuration works without PyYAML.

To install from a committed checkout into a new standalone directory, run from
the xLLM repository root:

```bash
set -euo pipefail
destination=/export/home/zhangshaohua15/xllm_regression
test ! -e "$destination" && test ! -L "$destination" &&
  mkdir -p "$destination" &&
  git archive HEAD:tools/regression | tar -xf - -C "$destination"
```

Do not rerun this over the existing HC100 installation. Choose another unused
absolute destination when installing a second version. The scripts resolve
their own framework directory; supply the intended xLLM checkout explicitly
when building a runner.

## Implemented scope

- Multiple model/dataset manifests in one suite.
- Explicit parameter matrices with coupled initialization/request bindings.
- Strict configuration validation, full asset hashes and content-based case IDs.
- Independent C++ processes with one handler per case. The ordinary REC runner
  executes sequentially; the dedicated fixed-prefix runner supports concurrent
  clients without sharing mutable request parameters.
- Raw little-endian FP32 tensor input replay with configurable names and shapes.
- Full choices, token IDs/scores, REC outputs, and raw tensor serialization.
  Raw output dtypes currently supported: FLOAT, INT32, INT64 and packed STRING.
- Baseline draft creation, explicit review/approval, integrity verification and
  refusal to overwrite an existing baseline.
- Exact ordered output comparison, configured float tolerances, and exact
  decimal-string INT64 comparisons. Duplicate candidates remain significant.
- Physical NPU mapping, idle-process checks, cooperative device locks,
  process-group watchdogs, exit-code and completion-event checks.
- JSON, JUnit and dated Markdown reports. Capture is not a comparison pass.

Each adapter uses headers from the explicitly selected xLLM checkout. Do not use it against another
ABI merely because the shared library exports the same symbol names. Build a
matching runner and register a separate bundle for each compatible checkout.

## 1. Build and register an existing library

Enter the intended development container, set its CANN/ATB/Torch/custom-op
environment, then run:

```bash
bash /export/home/zhangshaohua15/xllm_regression/build_runner.sh \
  /absolute/path/to/libxllm.so \
  /absolute/path/to/new_bundle_directory \
  hc100_cann9 \
  /export/home/zhangshaohua15/xllm_cann9_fix_prefix \
  rec
```

The output directory must not exist. This compiles only `rec_runner`, without
allowing unresolved shared-library symbols. `bundle.json` records the runner,
SO, header and resolved dependency hashes and selected environment variables.
The last argument selects `rec` or `fixed_prefix`. Fixed-prefix uses only
`cpp/fixed_prefix_runner.cpp`, never `cpp/rec_runner.cpp`; it requires ABI 2
headers and the selected private OPP package. Set `JSON_INCLUDE` only when the
checkout's existing nlohmann header directory differs.
Keep the CANN `set_env.sh` Python paths when adding the framework to
`PYTHONPATH`; replacing them prevents embedded Python from importing `tbe`.
Place the selected ATB ABI directory before ASDSIP in `LD_LIBRARY_PATH` when
their identically named MKI libraries differ. The bundle saves the selected
CANN Python and shared-library paths for execution.

The bundle references existing libraries; it is not a copy of them. If a
referenced library changes, execution refuses the bundle. For a long-lived
reference, first preserve its libraries/dependencies in an immutable directory
and build/register against that copy. CPU/NPU driver and hardware equivalence
still need environment management; the environment ID is not hardware attestation.

## 2. Register model and input data

```bash
bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh model-register \
  --root /absolute/path/to/graph3 \
  --model-id graph3_int8_v1 \
  --vocab bybt_did.bin \
  --inputs /export/home/zhangshaohua15/xllm_regression/configs/graph3_inputs.json \
  --out /absolute/path/to/new_model.json

bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh dataset-register \
  --spec /absolute/path/to/request_spec.json \
  --out /absolute/path/to/new_dataset
```

`graph3_inputs.json` describes the current graph3, not all models. `-1` accepts
any positive dimension; fixed dimensions must match every sample.

Use `configs/dataset_spec.example.json` as the request metadata format.
Its paths are placeholders, not provided real data. Set `source_kind` accurately
to `real` or `synthetic`. Registration copies and hashes all input blobs.
It does not collect data from predictor or synthesize missing embeddings.

Model registration hashes all safetensors, root JSON files and the selected
vocabulary. The model manifest's `id` is a registry identity; optional
`api_model_id` is passed to the C API and defaults to the model directory name.
Model assets must remain unchanged between registration and execution.

## 3. Plan a suite

Use `configs/rec_matrix.yaml` as the configuration format. Replace its model and
dataset references with registered manifest paths, relative to the suite file.
Add another case to include another model. Profiles are named objects under
`init`, `request`, `workload` and `policy`.

```bash
bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh validate --suite /path/to/suite.yaml
bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh plan --suite /path/to/suite.yaml
```

The example expands pipeline 1/2 and beam 32/128 into four cases. Unknown fields,
duplicate keys, overlapping bindings, unsupported adapters and inconsistent
beam settings fail before occupying a device. Supported parameter defaults are
explicitly versioned in `python/xllm_regression/planner.py`. Unsupported options
must be added to both validation and the C++ adapter; they are never ignored.

## 4. Capture a reference candidate

```bash
bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh run \
  --suite /path/to/suite.yaml \
  --bundle /path/to/reference_bundle/bundle.json \
  --device 11 \
  --lock-root /shared/host/path/xllm_regression/locks \
  --out /path/to/new_capture_run \
  --capture
```

Choose the physical device after checking its process table and memory usage.
The device number here is only an example. The lock path must be shared by all
participating containers on the host. Locks cannot exclude unrelated jobs
which do not use this tool, and process-table emptiness is not proof of enough
free memory. The runner never kills other users' processes.

A successful capture reports `CAPTURED`, not `PASS`; JUnit marks the unperformed
baseline comparison as skipped. Each case records resolved options, logs,
events, complete outputs, loaded libraries and the original exit code.

## 5. Create and approve a baseline

```bash
bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh baseline-create \
  --run /path/to/capture_run \
  --out /path/to/baselines/staging/new_draft

bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh baseline-approve \
  --draft /path/to/baselines/staging/new_draft \
  --out /path/to/baselines/approved/new_baseline \
  --reviewer reviewer_name \
  --note "Reference build and complete request results reviewed."
```

Approval is a deliberate operator action. Synthetic and diagnostic cases are
refused as official baselines. There is no automated baseline update or
automatic approval. Review must establish the reference version's suitability
and repeatability; a capture alone does not prove business correctness.

Checksums and read-only files provide local integrity checks, not an access
control service. Production use should put approved assets under a separate
account or read-only storage mount. Never approve an output merely to make a
failing candidate pass.

## 6. Run the candidate and inspect results

```bash
bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh run \
  --suite /path/to/suite.yaml \
  --bundle /path/to/candidate_bundle/bundle.json \
  --baseline /path/to/baselines/approved/baseline_id \
  --device 11 \
  --lock-root /shared/host/path/xllm_regression/locks \
  --out /path/to/new_candidate_run
```

Baseline matching includes model, vocabulary, input bytes, request order,
interface, initialization/request/workload options and policy. Library identity
is recorded separately so different reference/candidate libraries can compare.

Output layout:

```text
run/
  manifest.json
  summary.json
  junit.xml
  YYYYMMDD_regression_report.md
  cases/<case_id>/
    resolved_case.json
    device.json
    actual.jsonl
    events.jsonl
    loaded_libraries.txt
    diff.json
    exit.json
    stdout.log
    stderr.log
    xllm_logs/
```

`elapsed_ms` and API response IDs/timestamps are preserved outside the compared
response. They are not part of correctness equality. Scores are compared in
their actual API representation; REC prefix scores are not relabeled as
conditional token log probabilities.

The default policy requires `rec_outputs[].rec_token_logprobs`, indexed by
choice, with one score per generated token. The current beam API may return
only a summary entry in `choices[].logprobs`; it is exported and compared but
is not mistaken for three token-aligned scores. An interface with genuinely
token-aligned choice logprobs can explicitly select `score_source: choice_logprobs`.

You can rerun a single offline comparison:

```bash
bash /export/home/zhangshaohua15/xllm_regression/run_regression.sh compare \
  --case /path/to/run/cases/case_id/resolved_case.json \
  --expected /path/to/baseline/cases/case_id/outputs.jsonl \
  --actual /path/to/run/cases/case_id/actual.jsonl \
  --out /path/to/new_diff.json
```

CLI exit codes: 0 means the requested operation completed, 1 means comparison
or execution failed, and 2 means configuration/environment/input validation
prevented completion. In capture mode, 0 still means only `CAPTURED`.

## Dedicated fixed-prefix replay

Use `configs/fixed_prefix_matrix.example.json` with registered fixed-prefix
datasets. Each sample adds:

```json
{
  "fixed_prefix": {
    "candidate_count": 2,
    "sid1": [2458, 2458],
    "sid2": [9668, 9669]
  },
  "expected_status": 0,
  "beam_width": 16
}
```

The model manifest must explicitly set `vocab_format: sid_item_qiii_v1` for a
headerless little-endian `<qiii` vocabulary. Extended vocabularies are not
supported by this adapter. `expected_status` can be 0 or 4 (invalid request).
Null candidate arrays are allowed only for expected-error tests; a non-null
short buffer is always rejected before calling the C API.

The adapter `fixed_prefix_tensors_v1` emits ordered `rows` with three SIDs,
three actual `rec_token_logprobs` and decimal-string INT64 item IDs. It records
raw output tensor descriptors, not their values. Validation checks return
width, indices, distinct SIDs, request ownership, finite scores, item membership
and the successful empty-output INT64 `[0]` contract.

Default score/ranking comparison is exact (`atol=rtol=0`). The default
`item_mode: membership` validates every item against the selected vocabulary,
then excludes only item IDs from cross-process equality because conversion can
be random. `item_mode: exact` is also available. Neither synthetic inputs nor
membership-policy captures can be approved as official baselines.

To import the existing labeled graph3 JSON replay without inventing candidates:

```bash
python /export/home/zhangshaohua15/xllm_regression/prepare_fixed_prefix_suite.py \
  --data-dir /export/home/zhangshaohua15/oxygen_graph3_probe/build/graph3_run_20261025_220940/data_100 \
  --model /export/home/zhangshaohua15/oxygen-3bv4-onnx_graph3_20260929214710960 \
  --vocab cupon_700104.bin \
  --out /absolute/path/to/unused_fixtures_directory
```

The importer creates full replay, boundary, ragged serial and ragged concurrent
cases, plus source/blob hashes. Build a `fixed_prefix` bundle and run this suite
using `--capture`; compare two captures offline with `compare` for technical
reproducibility. A capture is still `CAPTURED`, not an approved-baseline `PASS`.
`workload.repeat` means dataset epochs, not total requests. Timings include
correctness capture work and are not controlled performance benchmarks.

Keep `max_seqs_per_batch=1` for strict same-path old/new comparison. Concurrent
ragged cases validate structure and request isolation; numerical invariance
across different actual batches is not assumed. Graph and async modes are
rejected by this adapter.

## Limitations and next steps

- Only `rec_tensors_v1` and `fixed_prefix_tensors_v1` are implemented. Text and
  streaming interfaces need separate adapters and schemas.
- Ordinary REC item comparison remains strict. Some vocabularies perform one-to-many
  random item conversion; strict differences are not automatically library
  bugs. `item_mode: diagnostic` reports differences but never produces a passing
  correctness verdict. Vocabulary-membership validation is available only in
  the fixed-prefix adapter.
- Only selected initialization/request options are exposed. Other library
  defaults remain part of the tested bundle's behavior.
- No ordinary REC concurrent workload, multi-handler scenario runner, performance
  threshold, CPU/NPU memory collector, automatic scheduling or OSS upload yet.
- The whole-case watchdog is implemented; separate initialization/destroy
  watchdogs and continuous detection of newly competing device jobs are future
  work. Do not use these timings as a controlled benchmark.
- No real request dataset or approved reference baseline is shipped in Git.

## Offline tests

```bash
PYTHONPATH=/export/home/zhangshaohua15/xllm_regression/python \
  python3 -m unittest discover -s /export/home/zhangshaohua15/xllm_regression/tests -v
```

Tests use temporary fake model files and lightweight fake workers. They never
load a model, call CANN or occupy an NPU. Actual device smoke tests are a
separate, explicitly labeled validation step.
