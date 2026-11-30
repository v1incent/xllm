// Copyright 2026 The xLLM Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0.

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "xllm/c_api/rec.h"

static_assert(XLLM_C_ABI_VERSION_MAJOR == 2,
              "fixed_prefix_runner requires matching ABI 2 headers");

namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Response = std::unique_ptr<XLLM_Response,
                                 decltype(&xllm_rec_free_response)>;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

void event(const std::string& stage) {
  std::ofstream output("events.jsonl", std::ios::app);
  output << Json({{"stage", stage}}).dump() << '\n';
  output.flush();
  require(output.good(), "Cannot write lifecycle event");
}

void record_libraries() {
  std::ifstream input("/proc/self/maps");
  std::ofstream output("loaded_libraries.txt");
  output << input.rdbuf();
  require(output.good(), "Cannot record loaded libraries");
}

template <size_t Size>
void set_text(char (&destination)[Size], const std::string& value) {
  require(value.size() < Size, "C API string exceeds capacity");
  std::memcpy(destination, value.c_str(), value.size() + 1);
}

struct InputTensor {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> values;
};

struct Sample {
  std::string id;
  std::vector<InputTensor> tensors;
  std::vector<int32_t> sid1;
  std::vector<int32_t> sid2;
  uint32_t candidate_count = 0;
  bool null_sid1 = false;
  bool null_sid2 = false;
  int32_t expected_status = 0;
  uint32_t beam_width = 0;
};

std::vector<Sample> load_samples(const Json& config) {
  std::vector<Sample> samples;
  samples.reserve(config.at("samples").size());
  for (const auto& item : config.at("samples")) {
    Sample sample;
    sample.id = item.at("sample_id").get<std::string>();
    sample.expected_status = item.at("expected_status").get<int32_t>();
    sample.beam_width = item.value("beam_width", uint32_t{0});
    const auto& prefix = item.at("fixed_prefix");
    sample.candidate_count = prefix.at("candidate_count").get<uint32_t>();
    require(sample.candidate_count <= 4096, "Candidate count exceeds runner limit");
    sample.null_sid1 = prefix.at("sid1").is_null();
    sample.null_sid2 = prefix.at("sid2").is_null();
    if (!sample.null_sid1) {
      sample.sid1 = prefix.at("sid1").get<std::vector<int32_t>>();
      require(sample.sid1.size() >= sample.candidate_count, "SID1 buffer too short");
    }
    if (!sample.null_sid2) {
      sample.sid2 = prefix.at("sid2").get<std::vector<int32_t>>();
      require(sample.sid2.size() >= sample.candidate_count, "SID2 buffer too short");
    }
    sample.tensors.reserve(item.at("tensors").size());
    for (const auto& descriptor : item.at("tensors")) {
      require(descriptor.at("dtype") == "float32", "Only little-endian FP32 inputs are supported");
      InputTensor tensor;
      tensor.name = descriptor.at("name").get<std::string>();
      tensor.shape = descriptor.at("shape").get<std::vector<int64_t>>();
      require(!tensor.shape.empty(), "Input rank must be positive");
      size_t count = 1;
      for (int64_t dimension : tensor.shape) {
        require(dimension > 0 &&
                    static_cast<uint64_t>(dimension) <=
                        std::numeric_limits<size_t>::max() / count / sizeof(float),
                "Invalid or overflowing input shape");
        count *= static_cast<size_t>(dimension);
      }
      std::ifstream input(descriptor.at("file").get<std::string>(),
                          std::ios::binary | std::ios::ate);
      require(input.good() &&
                  input.tellg() == static_cast<std::streamoff>(count * sizeof(float)),
              "Input blob size mismatch");
      tensor.values.resize(count);
      input.seekg(0);
      input.read(reinterpret_cast<char*>(tensor.values.data()),
                 static_cast<std::streamsize>(count * sizeof(float)));
      require(input.good(), "Cannot read input blob");
      for (float value : tensor.values) {
        require(std::isfinite(value), "Non-finite input value");
      }
      sample.tensors.emplace_back(std::move(tensor));
    }
    samples.emplace_back(std::move(sample));
  }
  require(!samples.empty(), "No samples");
  return samples;
}

XLLM_InitOptions init_options(const Json& config) {
  XLLM_InitOptions options{};
  xllm_rec_init_options_default(&options);
  const auto& init = config.at("init");
#define LOAD_INIT(name) options.name = init.at(#name).get<decltype(options.name)>()
  LOAD_INIT(rec_worker_max_concurrency);
  LOAD_INIT(beam_width);
  LOAD_INIT(max_decode_rounds);
  LOAD_INIT(max_cache_size);
  LOAD_INIT(max_memory_utilization);
  LOAD_INIT(max_tokens_per_batch);
  LOAD_INIT(max_seqs_per_batch);
  LOAD_INIT(enable_constrained_decoding);
  LOAD_INIT(enable_convert_tokens_to_item);
  LOAD_INIT(enable_extended_item_info);
  LOAD_INIT(enable_output_sku_logprobs);
  LOAD_INIT(each_conversion_threshold);
  LOAD_INIT(total_conversion_threshold);
  LOAD_INIT(enable_multistream_perf_mode);
  LOAD_INIT(enable_graph);
  LOAD_INIT(enable_graph_mode_decode_no_padding);
  LOAD_INIT(enable_prefill_piecewise_graph);
  LOAD_INIT(enable_chunked_prefill);
  LOAD_INIT(enable_prefix_cache);
  LOAD_INIT(enable_onerec_fixed_prefix);
  LOAD_INIT(enable_onerec_async_perf);
  LOAD_INIT(enable_onerec_prefill_acl_graph);
  LOAD_INIT(enable_rec_fast_sampler);
  LOAD_INIT(max_tokens_for_graph_mode);
#undef LOAD_INIT
  require(options.enable_onerec_fixed_prefix && !options.enable_onerec_async_perf,
          "Dedicated runner requires synchronous fixed-prefix mode");
  require(!options.enable_graph && !options.enable_onerec_prefill_acl_graph &&
              !options.enable_prefill_piecewise_graph &&
              !options.enable_graph_mode_decode_no_padding,
          "Only eager fixed-prefix mode is verified");
  const auto& runtime = config.at("runtime");
  options.transfer_listen_port = runtime.at("transfer_port").get<uint32_t>();
  options.server_idx = 93;
  set_text(options.master_node_addr,
           "127.0.0.1:" + std::to_string(runtime.at("master_port").get<uint32_t>()));
  set_text(options.instance_name, "fixed_prefix_regression");
  set_text(options.log_dir, runtime.at("log_dir").get<std::string>());
  set_text(options.constrained_decoding_filter_path,
           config.at("model").at("vocab").get<std::string>());
  return options;
}

XLLM_RequestParams request_options(const Json& config) {
  XLLM_RequestParams parameters{};
  xllm_rec_request_params_default(&parameters);
  const auto& request = config.at("request");
#define LOAD_REQUEST(name) parameters.name = request.at(#name).get<decltype(parameters.name)>()
  LOAD_REQUEST(beam_width);
  LOAD_REQUEST(num_return_sequences);
  LOAD_REQUEST(top_logprobs);
  LOAD_REQUEST(max_tokens);
  LOAD_REQUEST(ignore_eos);
  LOAD_REQUEST(logprobs);
  LOAD_REQUEST(temperature);
#undef LOAD_REQUEST
  require(parameters.max_tokens == 3, "Fixed runner requires three tokens");
  return parameters;
}

Json response_json(const XLLM_Response& response, const Sample& sample,
                   uint32_t beam) {
  require(static_cast<int32_t>(response.status_code) == sample.expected_status,
          "Unexpected API status " + std::to_string(response.status_code) +
              ": " + response.error_info);
  Json result = {{"status", static_cast<int32_t>(response.status_code)},
                 {"error", response.error_info},
                 {"rows", Json::array()}, {"output_tensors", Json::array()}};
  if (response.status_code != kSuccess) {
    require(response.choices.entries_size == 0 && response.rec_outputs.entries_size == 0,
            "Error response contains recommendation rows");
    return result;
  }
  const size_t width = response.choices.entries_size;
  require(width <= beam && response.rec_outputs.entries_size == width,
          "Invalid fixed return width");
  require(width == 0 || (response.choices.entries != nullptr &&
                         response.rec_outputs.entries != nullptr),
          "Null fixed output arrays");
  std::unordered_map<uint32_t, const XLLM_RecOutput*> rec;
  rec.reserve(width);
  for (size_t index = 0; index < width; ++index) {
    const auto& output = response.rec_outputs.entries[index];
    require(output.index < width && rec.emplace(output.index, &output).second,
            "Duplicate or invalid REC index");
  }
  for (size_t index = 0; index < width; ++index) {
    const auto& choice = response.choices.entries[index];
    require(choice.index == index && choice.token_size == 3 &&
                choice.token_ids != nullptr, "Invalid ordered SID row");
    const auto& output = *rec.at(choice.index);
    require(output.rec_token_logprobs_size == 3 &&
                output.rec_token_logprobs != nullptr &&
                output.item_ids_size > 0 && output.item_ids != nullptr,
            "Missing fixed scores or items");
    for (size_t token = 0; token < 3; ++token) {
      require(choice.token_ids[token] >= 0 &&
                  std::isfinite(output.rec_token_logprobs[token]),
              "Invalid fixed SID or score");
    }
    Json ids = Json::array();
    for (size_t item = 0; item < output.item_ids_size; ++item) {
      ids.emplace_back(std::to_string(output.item_ids[item]));
    }
    result["rows"].emplace_back(Json{
        {"index", choice.index},
        {"sid", std::vector<int32_t>(choice.token_ids, choice.token_ids + 3)},
        {"rec_token_logprobs", std::vector<float>(output.rec_token_logprobs,
                                                output.rec_token_logprobs + 3)},
        {"item_ids", std::move(ids)}});
  }
  require(response.output_tensors.entries_size > 0 &&
              response.output_tensors.entries != nullptr, "Missing fixed raw outputs");
  for (size_t index = 0; index < response.output_tensors.entries_size; ++index) {
    const auto& tensor = response.output_tensors.entries[index];
    require(tensor.shape_len > 0 && tensor.shape != nullptr &&
                (tensor.num_elements == 0 || tensor.data != nullptr),
            "Invalid fixed tensor descriptor");
    result["output_tensors"].emplace_back(Json{
        {"name", tensor.name == nullptr ? "" : tensor.name},
        {"dtype", tensor.data_type},
        {"shape", std::vector<int64_t>(tensor.shape, tensor.shape + tensor.shape_len)},
        {"num_elements", tensor.num_elements}});
  }
  return result;
}

Json infer(XLLM_REC_Handler* handler, const Json& config, const Sample& sample,
           const XLLM_RequestParams& defaults, uint64_t sequence,
           const std::string& phase) {
  XLLM_RequestParams parameters = defaults;
  if (sample.beam_width != 0) {
    parameters.beam_width = sample.beam_width;
    parameters.num_return_sequences = sample.beam_width;
    parameters.top_logprobs = sample.beam_width;
  }
  parameters.fixed_prefix_candidate_count = sample.candidate_count;
  parameters.fixed_prefix_sid1 = sample.null_sid1 ? nullptr : sample.sid1.data();
  parameters.fixed_prefix_sid2 = sample.null_sid2 ? nullptr : sample.sid2.data();
  set_text(parameters.request_id, phase + "-" + std::to_string(sequence));
  std::vector<XLLM_InferInputTensorDesc> tensors;
  tensors.reserve(sample.tensors.size());
  for (const auto& tensor : sample.tensors) {
    tensors.emplace_back(XLLM_InferInputTensorDesc{
        tensor.name.c_str(), 1, tensor.shape.data(), tensor.shape.size(),
        tensor.values.data(), tensor.values.size()});
  }
  // Immutable samples own every pointed-to buffer until all calls have returned.
  const auto begin = Clock::now();
  Response response(xllm_rec_input_tensors_completions(
                        handler, config.at("model").at("api_model_id").get<std::string>().c_str(),
                        tensors.data(), tensors.size(),
                        config.at("workload").at("timeout_ms").get<uint32_t>(), &parameters),
                    xllm_rec_free_response);
  const auto end = Clock::now();
  require(response != nullptr, "Null fixed API response");
  return {{"schema_version", 1}, {"case_id", config.at("case_id")},
          {"sample_id", sample.id}, {"request_sequence", sequence},
          {"elapsed_ms", std::chrono::duration<double, std::milli>(end - begin).count()},
          {"response", response_json(*response, sample, parameters.beam_width)}};
}

void run(const Json& config) {
  require(config.at("identity").at("adapter") == "fixed_prefix_tensors_v1",
          "This binary only implements the dedicated fixed-prefix adapter");
  const std::vector<Sample> samples = load_samples(config);
  const XLLM_InitOptions options = init_options(config);
  const XLLM_RequestParams parameters = request_options(config);
  std::filesystem::create_directories(
      config.at("runtime").at("log_dir").get<std::string>());
  event("PROCESS_READY");
  std::unique_ptr<XLLM_REC_Handler, decltype(&xllm_rec_destroy)> handler(
      xllm_rec_create(), xllm_rec_destroy);
  require(handler != nullptr, "Cannot create fixed handler");
  event("INITIALIZE_START");
  require(xllm_rec_initialize_with_devices(
              handler.get(), config.at("model").at("path").get<std::string>().c_str(),
              config.at("runtime").at("device").get<std::string>().c_str(), &options),
          "Fixed initialization failed");
  event("INITIALIZED");
  record_libraries();
  const auto& workload = config.at("workload");
  const uint32_t warmup = workload.at("warmup").get<uint32_t>();
  for (uint32_t index = 0; index < warmup; ++index) {
    infer(handler.get(), config, samples[index % samples.size()], parameters,
          index, "warmup");
  }
  event("WARMUP_COMPLETE");
  const uint64_t count = static_cast<uint64_t>(workload.at("repeat").get<uint32_t>()) *
                         samples.size();
  require(count > 0 && count <= 1000000, "Invalid total request count");
  const uint32_t clients = workload.at("client_threads").get<uint32_t>();
  require(clients > 0 && clients <= 64, "Invalid client thread count");
  std::vector<Json> results(count);
  std::atomic<uint64_t> next{0};
  std::atomic<uint64_t> failures{0};
  std::mutex mutex;
  std::condition_variable gate;
  uint32_t ready = 0;
  bool released = false;
  std::vector<std::thread> workers;
  workers.reserve(clients);
  const auto worker = [&]() {
    {
      std::unique_lock<std::mutex> lock(mutex);
      ++ready;
      gate.notify_all();
      gate.wait(lock, [&]() { return released; });
    }
    for (uint64_t index = next.fetch_add(1); index < count;
         index = next.fetch_add(1)) {
      try {
        results[index] = infer(handler.get(), config, samples[index % samples.size()],
                               parameters, index, "request");
      } catch (const std::exception& error) {
        failures.fetch_add(1);
        results[index] = Json{{"runner_error", error.what()}, {"request_sequence", index}};
        std::lock_guard<std::mutex> lock(mutex);
        std::cerr << "request " << index << ": " << error.what() << '\n';
      }
    }
  };
  try {
    for (uint32_t index = 0; index < clients; ++index) {
      workers.emplace_back(worker);
    }
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      released = true;
    }
    gate.notify_all();
    for (auto& thread : workers) {
      thread.join();
    }
    throw;
  }
  {
    std::unique_lock<std::mutex> lock(mutex);
    gate.wait(lock, [&]() { return ready == clients; });
    released = true;
  }
  const auto begin = Clock::now();
  gate.notify_all();
  for (auto& thread : workers) {
    thread.join();
  }
  const auto end = Clock::now();
  std::ofstream actual("actual.jsonl");
  uint64_t expected_errors = 0;
  for (const auto& result : results) {
    actual << result.dump() << '\n';
    if (result.contains("response") && result.at("response").at("status") != 0) {
      ++expected_errors;
    }
  }
  actual.flush();
  require(actual.good(), "Cannot write fixed results");
  Json summary = {{"attempted", count}, {"success", count - failures.load()},
                  {"failed", failures.load()}, {"expected_invalid_requests", expected_errors},
                  {"client_threads", clients}, {"captured", true},
                  {"timing_kind", "captured_correctness_diagnostic"},
                  {"total_seconds_release_to_join",
                   std::chrono::duration<double>(end - begin).count()}};
  std::ofstream summary_file("runner_summary.json");
  summary_file << summary.dump(2) << '\n';
  summary_file.flush();
  require(summary_file.good(), "Cannot write runner summary");
  event("REQUESTS_COMPLETE");
  record_libraries();
  handler.reset();
  event("HANDLER_DESTROYED");
  require(failures.load() == 0, "Fixed requests failed");
  event("COMPLETE");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Usage: fixed_prefix_runner RESOLVED_CASE.json");
    std::ifstream input(argv[1]);
    require(input.good(), "Cannot open resolved fixed case");
    Json config;
    input >> config;
    run(config);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
