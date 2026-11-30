#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "xllm/c_api/rec.h"

namespace {

using Json = nlohmann::json;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

std::string text(const char* value) { return value == nullptr ? "" : value; }

void event(const std::string& stage) {
  std::ofstream output("events.jsonl", std::ios::app);
  output << Json({{"stage", stage}}).dump() << '\n';
  output.flush();
  require(output.good(), "Cannot write stage event");
}

void record_libraries() {
  std::ifstream input("/proc/self/maps");
  std::ofstream output("loaded_libraries.txt");
  output << input.rdbuf();
  require(output.good(), "Cannot record loaded libraries");
}

template <typename Value>
Json array(const Value* values, size_t count) {
  require(count == 0 || values != nullptr, "Null output array");
  Json result = Json::array();
  for (size_t index = 0; index < count; ++index) {
    result.push_back(values[index]);
  }
  return result;
}

Json scores(const float* values, size_t count) {
  require(count == 0 || values != nullptr, "Null score array");
  for (size_t index = 0; index < count; ++index) {
    require(std::isfinite(values[index]), "Non-finite score");
  }
  return array(values, count);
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

std::vector<InputTensor> load_tensors(const Json& sample) {
  std::vector<InputTensor> tensors;
  tensors.reserve(sample.at("tensors").size());
  for (const auto& item : sample.at("tensors")) {
    require(item.at("dtype") == "float32", "Unsupported input dtype");
    InputTensor tensor;
    tensor.name = item.at("name").get<std::string>();
    tensor.shape = item.at("shape").get<std::vector<int64_t>>();
    size_t count = 1;
    require(!tensor.shape.empty(), "Input rank must be positive");
    for (int64_t dimension : tensor.shape) {
      require(dimension > 0, "Invalid input shape");
      require(static_cast<uint64_t>(dimension) <=
                  std::numeric_limits<size_t>::max() / count / sizeof(float),
              "Input size overflow");
      count *= static_cast<size_t>(dimension);
    }
    std::ifstream stream(item.at("file").get<std::string>(),
                         std::ios::binary | std::ios::ate);
    require(stream.good(), "Cannot open input tensor");
    require(
        stream.tellg() == static_cast<std::streamoff>(count * sizeof(float)),
        "Input file size mismatch");
    tensor.values.resize(count);
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(tensor.values.data()),
                static_cast<std::streamsize>(count * sizeof(float)));
    require(stream.good(), "Cannot read input tensor");
    for (float value : tensor.values) {
      require(std::isfinite(value), "Non-finite input tensor");
    }
    tensors.emplace_back(std::move(tensor));
  }
  return tensors;
}

XLLM_InitOptions init_options(const Json& config) {
  XLLM_InitOptions options;
  xllm_rec_init_options_default(&options);
  const auto& init = config.at("init");
#define LOAD_INIT(name) \
  options.name = init.at(#name).get<decltype(options.name)>()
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
#undef LOAD_INIT
  const auto& runtime = config.at("runtime");
  options.transfer_listen_port = runtime.at("transfer_port").get<uint32_t>();
  options.server_idx = runtime.at("master_port").get<uint32_t>();
  set_text(options.master_node_addr,
           "127.0.0.1:" + std::to_string(options.server_idx));
  set_text(options.instance_name, "xllm_regression");
  set_text(options.log_dir, runtime.at("log_dir").get<std::string>());
  set_text(options.constrained_decoding_filter_path,
           config.at("model").at("vocab").get<std::string>());
  return options;
}

XLLM_RequestParams request_options(const Json& config) {
  XLLM_RequestParams options;
  xllm_rec_request_params_default(&options);
  const auto& request = config.at("request");
#define LOAD_REQUEST(name) \
  options.name = request.at(#name).get<decltype(options.name)>()
  LOAD_REQUEST(beam_width);
  LOAD_REQUEST(num_return_sequences);
  LOAD_REQUEST(top_logprobs);
  LOAD_REQUEST(max_tokens);
  LOAD_REQUEST(ignore_eos);
  LOAD_REQUEST(logprobs);
#undef LOAD_REQUEST
  return options;
}

Json output_tensor(const XLLM_InferOutputTensor& tensor) {
  require(tensor.shape_len == 0 || tensor.shape != nullptr,
          "Null output shape");
  require(tensor.num_elements == 0 || tensor.data != nullptr,
          "Null output tensor");
  Json values = Json::array();
  switch (tensor.data_type) {
    case 1:
      values =
          scores(static_cast<const float*>(tensor.data), tensor.num_elements);
      break;
    case 6:
      values =
          array(static_cast<const int32_t*>(tensor.data), tensor.num_elements);
      break;
    case 7: {
      const auto* entries = static_cast<const int64_t*>(tensor.data);
      for (size_t index = 0; index < tensor.num_elements; ++index) {
        values.push_back(std::to_string(entries[index]));
      }
      break;
    }
    case 8: {
      const auto* cursor = static_cast<const char*>(tensor.data);
      for (size_t index = 0; index < tensor.num_elements; ++index) {
        uint32_t length = 0;
        std::memcpy(&length, cursor, sizeof(length));
        cursor += sizeof(length);
        require(length <= 1024 * 1024, "Oversized output string");
        values.push_back(std::string(cursor, length));
        cursor += length;
      }
      break;
    }
    default:
      throw std::invalid_argument("Unsupported output dtype: " +
                                  std::to_string(tensor.data_type));
  }
  return {{"name", text(tensor.name)},
          {"dtype", tensor.data_type},
          {"shape", array(tensor.shape, tensor.shape_len)},
          {"values", values}};
}

Json response_json(const XLLM_Response& response) {
  Json choices = Json::array();
  require(
      response.choices.entries_size == 0 || response.choices.entries != nullptr,
      "Null choices");
  for (size_t index = 0; index < response.choices.entries_size; ++index) {
    const auto& choice = response.choices.entries[index];
    Json logprobs = Json::array();
    require(
        choice.logprobs.entries_size == 0 || choice.logprobs.entries != nullptr,
        "Null logprobs");
    for (size_t position = 0; position < choice.logprobs.entries_size;
         ++position) {
      const auto& score = choice.logprobs.entries[position];
      require(std::isfinite(score.logprob), "Non-finite choice score");
      logprobs.push_back(
          {{"token_id", score.token_id}, {"logprob", score.logprob}});
    }
    Json message = nullptr;
    if (choice.message != nullptr) {
      message = {{"role", text(choice.message->role)},
                 {"content", text(choice.message->content)}};
    }
    choices.push_back({
        {"index", choice.index},
        {"text", text(choice.text)},
        {"message", message},
        {"token_ids", array(choice.token_ids, choice.token_size)},
        {"logprobs", logprobs},
        {"finish_reason", text(choice.finish_reason)},
    });
  }
  Json rec_outputs = Json::array();
  require(response.rec_outputs.entries_size == 0 ||
              response.rec_outputs.entries != nullptr,
          "Null REC outputs");
  for (size_t index = 0; index < response.rec_outputs.entries_size; ++index) {
    const auto& entry = response.rec_outputs.entries[index];
    require(entry.item_ids_size == 0 || entry.item_ids != nullptr,
            "Null item IDs");
    Json item_ids = Json::array();
    Json dids = Json::array();
    Json types = Json::array();
    for (size_t position = 0; position < entry.item_ids_size; ++position) {
      item_ids.push_back(std::to_string(entry.item_ids[position]));
      if (entry.item_dids != nullptr) {
        dids.push_back(text(entry.item_dids[position]));
      }
      if (entry.item_types != nullptr) {
        types.push_back(text(entry.item_types[position]));
      }
    }
    rec_outputs.push_back({
        {"index", entry.index},
        {"item_ids", item_ids},
        {"item_dids", dids},
        {"item_types", types},
        {"rec_token_logprobs",
         scores(entry.rec_token_logprobs, entry.rec_token_logprobs_size)},
    });
  }
  Json output_tensors = Json::array();
  require(response.output_tensors.entries_size == 0 ||
              response.output_tensors.entries != nullptr,
          "Null raw outputs");
  for (size_t index = 0; index < response.output_tensors.entries_size;
       ++index) {
    output_tensors.push_back(
        output_tensor(response.output_tensors.entries[index]));
  }
  require(response.completion_response_proto_size == 0,
          "Legacy proto output requires a separate adapter");
  return {
      {"status", static_cast<int32_t>(response.status_code)},
      {"error", text(response.error_info)},
      {"choices", choices},
      {"rec_outputs", rec_outputs},
      {"output_tensors", output_tensors},
      {"usage",
       {{"prompt_tokens", response.usage.prompt_tokens},
        {"completion_tokens", response.usage.completion_tokens},
        {"total_tokens", response.usage.total_tokens},
        {"cached_tokens", response.usage.cached_tokens}}},
  };
}

Json infer(XLLM_REC_Handler* handler,
           const Json& config,
           const Json& sample,
           XLLM_RequestParams* parameters) {
  auto tensors = load_tensors(sample);
  std::vector<XLLM_InferInputTensorDesc> descriptions;
  descriptions.reserve(tensors.size());
  for (const auto& tensor : tensors) {
    descriptions.emplace_back(XLLM_InferInputTensorDesc{tensor.name.c_str(),
                                                        1,
                                                        tensor.shape.data(),
                                                        tensor.shape.size(),
                                                        tensor.values.data(),
                                                        tensor.values.size()});
  }
  const auto start = std::chrono::steady_clock::now();
  std::unique_ptr<XLLM_Response, decltype(&xllm_rec_free_response)> response(
      xllm_rec_input_tensors_completions(
          handler,
          config.at("model").at("api_model_id").get<std::string>().c_str(),
          descriptions.data(),
          descriptions.size(),
          config.at("workload").at("timeout_ms").get<uint32_t>(),
          parameters),
      xllm_rec_free_response);
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
  require(response != nullptr, "Null API response");
  return {
      {"response", response_json(*response)},
      {"elapsed_ms", elapsed_ms},
      {"response_metadata",
       {{"id", text(response->id)},
        {"model", text(response->model)},
        {"object", text(response->object)},
        {"created", response->created}}},
  };
}

void run(const Json& config) {
  require(config.at("identity").at("adapter") == "rec_tensors_v1",
          "Unsupported adapter");
  std::filesystem::create_directories("xllm_logs");
  event("PROCESS_READY");
  XLLM_InitOptions options = init_options(config);
  XLLM_RequestParams parameters = request_options(config);
  std::unique_ptr<XLLM_REC_Handler, decltype(&xllm_rec_destroy)> handler(
      xllm_rec_create(), xllm_rec_destroy);
  require(handler != nullptr, "Cannot create handler");
  event("INITIALIZE_START");
  require(xllm_rec_initialize_with_devices(
              handler.get(),
              config.at("model").at("path").get<std::string>().c_str(),
              config.at("runtime").at("device").get<std::string>().c_str(),
              &options),
          "Initialization failed");
  event("INITIALIZED");
  record_libraries();
  const auto& samples = config.at("samples");
  require(!samples.empty(), "No input samples");
  const uint32_t warmup = config.at("workload").at("warmup").get<uint32_t>();
  for (uint32_t index = 0; index < warmup; ++index) {
    Json result = infer(
        handler.get(), config, samples.at(index % samples.size()), &parameters);
    require(result.at("response").at("status") == 0, "Warmup request failed");
  }
  event("WARMUP_COMPLETE");
  std::ofstream output("actual.jsonl");
  uint64_t sequence = 0;
  bool successful = true;
  const uint32_t repeat = config.at("workload").at("repeat").get<uint32_t>();
  for (uint32_t iteration = 0; iteration < repeat; ++iteration) {
    for (const auto& sample : samples) {
      Json result = infer(handler.get(), config, sample, &parameters);
      result["schema_version"] = 1;
      result["case_id"] = config.at("case_id");
      result["sample_id"] = sample.at("sample_id");
      result["request_sequence"] = sequence++;
      successful = successful && result.at("response").at("status") == 0;
      output << result.dump() << '\n';
      output.flush();
      require(output.good(), "Cannot write complete response");
    }
  }
  event("REQUESTS_COMPLETE");
  record_libraries();
  handler.reset();
  event("HANDLER_DESTROYED");
  require(successful, "API returned an unsuccessful status");
  event("COMPLETE");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Usage: rec_runner RESOLVED_CASE.json");
    std::ifstream stream(argv[1]);
    require(stream.good(), "Cannot read resolved case");
    Json config;
    stream >> config;
    run(config);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
