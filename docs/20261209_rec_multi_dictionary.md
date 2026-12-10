# REC 原字段多字典配置

同一个 OneRec 模型实例可以加载多份独立字典，共用已有模型权重。
多字典要求开启约束解码，按字典分 batch，不支持不同字典混合 batch。

```ini
constrained_decoding_filter_path=a.bin,filters/b.bin
```

- 英文逗号分隔，忽略各项两侧空白。相对路径基于模型目录，绝对路径直接使用。
- 文件 basename（含扩展名）为字典 ID，例如 `a.bin`、`b.bin`。
- 第一项为默认字典。请求的空 ID 和 `default` 都规范化为第一项 ID。
- 未知 ID、空项、重复规范路径或重复 basename 报错，不回退、不跳过坏文件。
- 不读取 `rec_dictionaries.json`。旧清单里的 ID 应迁移为文件 basename，
  将原默认字典放在路径列表第一项。
- 配置为空时继续使用 `tokenizer_config.json.vocab_file` 单文件回退。
- 各字典不要求是默认字典的子集，也不要求同 item 的 SID 跨字典一致。
  每份字典仍须内部自洽，token 范围及格式符合模型，字典和权重应匹配发布。
- 暂不设置字典数量或字典文件总大小上限。文件与内容校验仍保留，
  实际可加载规模取决于路径字段容量和可用 CPU/NPU 内存。

通过已有 raw tensor API 选择字典：

```cpp
XLLM_InitOptions init{};
xllm_rec_init_options_default(&init);
std::snprintf(init.constrained_decoding_filter_path,
              sizeof(init.constrained_decoding_filter_path),
              "%s", "a.bin,filters/b.bin");
XLLM_RequestParams params{};
xllm_rec_request_params_default(&params);
std::snprintf(params.dict_id, sizeof(params.dict_id), "%s", "b.bin");
```

调用 `xllm_rec_input_tensors_completions()`，固定前缀请求仍携带
`fixed_prefix_sids [P,2]`。前缀候选过滤、生成约束和 SID 转 item 全程使用
请求选中的字典。过滤后为空仍成功返回空结果；未知字典始终为参数错误。
不从其他字典借用候选或转换结果。

词表集合是单词表能力的扩展，单字典表示为只有一个成员的集合。加载器、
Engine 和 Worker 传递同一不可变集合，`rec_vocab_dict_` 仅引用其默认词表。
集合 setter、getter 和参数统一使用 `set_rec_vocab_dict_set()`、
`rec_vocab_dict_set()` 和 `rec_vocab_dict_set`，与成员 `rec_vocab_dict_set_`
保持一致。集合类名统一为 `RecVocabDictSet`，对应文件名统一为
`rec_vocab_dict_set.h/.cpp`。
CPU 解码器与 NPU 约束表统一遍历集合初始化，不再单独维护单字典回退分支。
`ModelLoader::create()` 和 `HFModelLoader::create()` 只接收词表集合，
不再同时传入独立单词表。传入集合时直接复用；未传集合时仍按模型配置加载。
旧接口传入的已加载单词表先包装为 `"default"` 单成员集合，再传给加载器，
不重复读取文件。
未启用约束解码时，即使加载了词表，也不查找未初始化的解码器或设备约束表。

模型文件解析和词表初始化由加载器负责。C API 不解析 `config.json`，
不直接调用 `RecVocabDictSet::load()`，只读取加载器返回的模型类型和集合，
检查多字典的调度兼容性。加载器工厂只返回初始化成功的对象；
配置或词表加载失败时返回空指针，C API 据此返回初始化失败。

C API 将 `dict_id` 交给 `RecMaster` 校验，不再重复检查模型类型、约束解码
开关，也不额外限定必须使用 raw tensor 入口。其他入口仍须满足已有 pipeline
的输入要求；取消入口限制不代表 text/token/chat 路径已经通过多字典运行验证。

路径字段容量为 2048 字节（含结束符），最多完整传入 2047 字节。
`dict_id`、`request_id` 等其他字段仍为 128 字节（含结束符）。
调用方必须检查 `snprintf` 返回值或在复制前检查长度，不能静默截断。
此修改改变 `XLLM_InitOptions` 的布局，调用方必须使用配套新头文件重新编译，
不可将旧头文件编译的调用方与新 SO 混用。

predictor 可继续先按模型选择原配置，再整体传递逗号列表。
只有初始化多路径而不设置请求 `params.dict_id` 时，推理仍使用第一份字典。
本改造不新增上游字段或自动决定业务字典选择。
