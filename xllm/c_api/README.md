### How to compile xllm dynamic library

The C ABI is version 2. Fixed-prefix initialization and request fields extend
`XLLM_InitOptions` and `XLLM_RequestParams`. Applications must be recompiled
against the version 2 headers and library; replacing only the shared library
in a version 1 application is not supported. `cp_size` still defaults to `1`.

MLU Context Parallel is available only for supported text-generation models.
Set `cp_size` to the global world size. In disaggregated PD deployments, set it
to `N` for the Prefill instance and `1` for the Decode instance.

### OneRec Fixed-Prefix Requests

Fixed-prefix mode is disabled by default. For the NPU OneRec xattention path,
set `XLLM_InitOptions::enable_onerec_fixed_prefix` before initializing the
handler, and configure the model's constrained-decoding vocabulary.

New callers pass one `fixed_prefix_sids` tensor to
`xllm_rec_input_tensors_completions` alongside the embedding tensors. Its raw
dtype is INT32 (`xllm.proto.DataType` value `6`), its shape is `[P,2]`, and
`num_elements` is `2 * P`. Rows are consecutive `[sid1,sid2]` pairs in
row-major CPU memory. `P` must be positive and within the suffix token range.
Candidate count is derived from the shape; callers do not set candidate count
or SID pointer fields in `XLLM_RequestParams`.

The C API copies the integer pairs into request-owned storage without floating
conversion. Both SID values must be within the model vocabulary. Scores are
computed by the model; external prefix scores and a request-level mode switch
are not accepted. Unknown names, duplicate SID tensors, non-INT32 data, malformed
shapes, null buffers, and element-count mismatches are invalid requests.

```cpp
const int32_t pairs[] = {sid1_a, sid2_a, sid1_b, sid2_b};
const int64_t shape[] = {2, 2};
const XLLM_InferInputTensorDesc prefixes{
    "fixed_prefix_sids", 6, shape, 2, pairs, 4};
// Append prefixes to the existing embedding descriptors, then call
// xllm_rec_input_tensors_completions with default-initialized request params.
```

The legacy `fixed_prefix_candidate_count`, `fixed_prefix_sid1`, and
`fixed_prefix_sid2` fields remain supported and retain the ABI 2 layout.
Do not provide them together with `fixed_prefix_sids`; conflicting sources are
rejected. Earlier ABI 2 libraries do not support the tensor protocol, so callers
must also verify the released library version, not just the ABI macro.

Duplicate prefixes are removed in input order. Prefixes without a legal
SID3 are filtered. If none remain, the request succeeds with no choices and
no output tensors (`output_tensors.entries_size == 0` and
`output_tensors.entries == nullptr`) in both token and item-conversion modes.

`num_return_sequences` controls the requested result width independently of
the candidate count. The response can contain fewer rows if there are fewer
legal completions; consumers must use the returned lengths, not the requested
width. The three token log probabilities use full-vocabulary normalization,
and global TopB selection preserves stable tie ordering.

When fixed-prefix mode is disabled, omit the SID tensor and legacy candidate
arrays, keeping their count at zero. Fixed-prefix and normal handlers should
run in separate processes because REC configuration is process-global.

### Build Command

Run the following command in root directory:

```
python setup.py build --generate-so true
```

If you want to debug, it needs to set DEBUG environment variable.

```
export DEBUG=1
```

### How to install dynamic library

Run installation script xllm/c_api/install.sh, headers and dynamic library will be installed in /usr/local/xllm directory.

```
cd xllm/c_api/tools

sh install.sh
```

You will see the following files in /usr/local/xllm directory:

```
[root@A03-R40-I189-101-4100046]# tree /usr/local/xllm
/usr/local/xllm
|-- include
|   |-- llm.h
|   |-- default.h
|   |-- rec.h
|   `-- types.h
`-- lib
    `-- libxllm.so

3 directories, 5 files
```

### How to package NPU custom operators

After building and installing the custom operators that match your xLLM library,
run the following command from the repository root:

```bash
VENDORS_DIR=/usr/local/Ascend/ascend-toolkit/latest/opp/vendors \
  DEVICE=a3 bash xllm/c_api/tools/pack_vendors.sh
```

The script copies `config.ini` and the complete `custom_xllm_math` directory into
`bin/vendors-<version>-<commit_id>-<arch>-<device>-bare.tar.gz`.
`version` comes from `version.txt`, and `commit_id` comes from the main xLLM
repository's current HEAD, not the operator submodule. These labels do not verify
the version of the installed operators.

`VENDORS_DIR` defaults to `opp/vendors` under `ASCEND_HOME_PATH`, then
`NPU_HOME_PATH`, then `/usr/local/Ascend/ascend-toolkit/latest`. `ARCH` is detected
as `arm` or `x86` unless explicitly set; `DEVICE` defaults to `a3`.

The archive has the following layout:

```text
config.ini
custom_xllm_math/
```

This bare archive is intended for extraction directly into the target OPP
`vendors` directory. Installers that expect an outer `vendors/` directory need
to handle this layout explicitly. The source `config.ini` is copied unchanged;
any other vendors referenced by it must be available in the target environment.

### How to compile c_api examples

GPU builds and NPU builds use different link commands. Replace
`<example>.cpp` and `<example>` with the example source file and output binary
name you want to build.

#### GPU

```
cd xllm/c_api/examples
g++ <example>.cpp -o <example> \
  -std=c++17 \
  -DUSE_CUDA \
  -I/usr/local/xllm/include \
  -L/usr/local/xllm/lib \
  -lxllm \
  -Wl,-rpath=/usr/local/xllm/lib
```

#### NPU

Before compiling or running examples, source the Ascend environment first:

```
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

Then compile with the extra custom op library used by the NPU build:

```
cd xllm/c_api/examples
g++ <example>.cpp -o <example> \
  -std=c++17 \
  -DUSE_NPU \
  -I/usr/local/xllm/include \
  -L/usr/local/xllm/lib \
  -L/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/xllm/op_api/lib \
  -lxllm \
  -lcust_opapi \
  -Wl,-rpath=/usr/local/xllm/lib \
  -Wl,-rpath=/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/xllm/op_api/lib
```


If `-lcust_opapi` is missing from the NPU link command, the linker may report
undefined references to symbols such as `aclnnBeamSearchGroup` and
`aclnnXAttention`.

### How to run c_api examples

Some examples, such as `simple_rec_completions`, support overriding the target
device from `argv[1]`.

#### NPU

```
./simple_rec_completions npu:14
```

#### GPU

```
./simple_rec_completions cuda:0
```
