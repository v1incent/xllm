/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "c_api/rec.h"

namespace {

using HandlerPtr =
    std::unique_ptr<XLLM_REC_Handler, decltype(&xllm_rec_destroy)>;
using ResponsePtr =
    std::unique_ptr<XLLM_Response, decltype(&xllm_rec_free_response)>;

TEST(RecCApiTest, InitializesDefaultsAndDestroysAnUninitializedHandler) {
  XLLM_InitOptions options{};
  xllm_rec_init_options_default(&options);
  EXPECT_GT(options.beam_width, 0);
  EXPECT_GT(options.max_decode_rounds, 0);
  EXPECT_GT(options.rec_worker_max_concurrency, 0);
  EXPECT_STREQ(options.task, "generate");
  XLLM_RequestParams params{};
  xllm_rec_request_params_default(&params);
  EXPECT_GT(params.n, 0);
  EXPECT_GT(params.max_tokens, 0);
  HandlerPtr handler(xllm_rec_create(), xllm_rec_destroy);
  ASSERT_NE(handler, nullptr);
  xllm_rec_destroy(nullptr);
  xllm_rec_free_response(nullptr);
}

TEST(RecCApiTest, EnlargesOnlyTheDictionaryPathField) {
  XLLM_InitOptions options{};
  xllm_rec_init_options_default(&options);
  EXPECT_EQ(sizeof(options.constrained_decoding_filter_path), 2048);
  EXPECT_EQ(sizeof(options.instance_name), 128);
  EXPECT_EQ(sizeof(options.master_node_addr), 128);
  XLLM_RequestParams params{};
  EXPECT_EQ(sizeof(params.dict_id), 128);
  EXPECT_EQ(sizeof(params.request_id), 128);
  const std::string paths(2047, 'x');
  EXPECT_EQ(std::snprintf(options.constrained_decoding_filter_path,
                          sizeof(options.constrained_decoding_filter_path),
                          "%s",
                          paths.c_str()),
            2047);
  EXPECT_EQ(std::strlen(options.constrained_decoding_filter_path), 2047);
  EXPECT_EQ(options.constrained_decoding_filter_path[2047], '\0');
  EXPECT_EQ(std::snprintf(options.constrained_decoding_filter_path,
                          sizeof(options.constrained_decoding_filter_path),
                          "%sx",
                          paths.c_str()),
            2048);
}

TEST(RecCApiTest, RejectsUnterminatedDictionaryPathsWithoutBlockingRetry) {
  HandlerPtr handler(xllm_rec_create(), xllm_rec_destroy);
  ASSERT_NE(handler, nullptr);
  XLLM_InitOptions options{};
  xllm_rec_init_options_default(&options);
  std::memset(options.constrained_decoding_filter_path,
              'x',
              sizeof(options.constrained_decoding_filter_path));
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), ".", &options));
  options.constrained_decoding_filter_path[0] = '\0';
  options.flashinfer_workspace_buffer_size =
      std::numeric_limits<uint32_t>::max();
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), ".", &options));
}

TEST(RecCApiTest, RejectsMultiDictionaryConfigurationBeforeLoadingWeights) {
  const std::filesystem::path model =
      std::filesystem::path(::testing::TempDir()) /
      "rec_c_api_dictionary_preflight";
  std::filesystem::remove_all(model);
  std::filesystem::create_directories(model);
  std::ofstream(model / "config.json")
      << R"({"model_type":"onerec","vocab_size":16})";
  const int64_t item_id = 100;
  const int32_t tokens[] = {1, 2, 3};
  for (const std::string& file : {"a.bin", "b.bin"}) {
    std::ofstream output(model / file, std::ios::binary);
    output.write(reinterpret_cast<const char*>(&item_id), sizeof(item_id));
    output.write(reinterpret_cast<const char*>(tokens), sizeof(tokens));
  }
  HandlerPtr handler(xllm_rec_create(), xllm_rec_destroy);
  XLLM_InitOptions options{};
  xllm_rec_init_options_default(&options);
  options.enable_constrained_decoding = true;
  std::snprintf(options.constrained_decoding_filter_path,
                sizeof(options.constrained_decoding_filter_path),
                "%s",
                "a.bin,missing.bin");
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), model.c_str(), &options));
  std::snprintf(options.constrained_decoding_filter_path,
                sizeof(options.constrained_decoding_filter_path),
                "%s",
                "a.bin,,b.bin");
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), model.c_str(), &options));
  std::snprintf(options.constrained_decoding_filter_path,
                sizeof(options.constrained_decoding_filter_path),
                "%s",
                "a.bin,b.bin");
  options.enable_schedule_overlap = true;
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), model.c_str(), &options));
  options.enable_schedule_overlap = false;
  options.enable_constrained_decoding = false;
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), model.c_str(), &options));
  std::filesystem::remove_all(model);
}

TEST(RecCApiTest, RejectsInvalidTensorCallsAndPreservesRequestId) {
  XLLM_RequestParams params{};
  xllm_rec_request_params_default(&params);
  std::snprintf(params.request_id, sizeof(params.request_id), "%s", "invalid");
  ResponsePtr response(xllm_rec_input_tensors_completions(
                           nullptr, "model", nullptr, 0, 0, &params),
                       xllm_rec_free_response);
  ASSERT_NE(response, nullptr);
  EXPECT_EQ(response->status_code, kInvalidRequest);
  EXPECT_STREQ(response->id, "invalid");
  EXPECT_EQ(response->output_tensors.entries_size, 0);
  EXPECT_FALSE(xllm_rec_initialize(nullptr, "model", nullptr));
  EXPECT_FALSE(
      xllm_rec_initialize_with_devices(nullptr, "model", "npu:0", nullptr));
}

TEST(RecCApiTest, RejectsInferenceBeforeModelInitialization) {
  HandlerPtr handler(xllm_rec_create(), xllm_rec_destroy);
  ASSERT_NE(handler, nullptr);
  const int64_t shape[] = {1, 2};
  const float values[] = {0.1F, 0.2F};
  const XLLM_InferInputTensorDesc input{
      "sparse_embedding", /*data_type=*/1, shape, 2, values, 2};
  ResponsePtr response(xllm_rec_input_tensors_completions(
                           handler.get(), "model", &input, 1, 0, nullptr),
                       xllm_rec_free_response);
  ASSERT_NE(response, nullptr);
  EXPECT_EQ(response->status_code, kNotInitialized);
  XLLM_InferTimingDetail timing{};
  EXPECT_FALSE(xllm_rec_take_last_infer_timing("unseen-request", &timing));
}

TEST(RecCApiTest, ConcurrentInitializationFailuresAllowRetry) {
  constexpr size_t kHandlerCount = 4;
  constexpr size_t kCallerCount = 8;
  constexpr int32_t kAttempts = 4;
  std::vector<HandlerPtr> handlers;
  handlers.reserve(kHandlerCount);
  for (size_t index = 0; index < kHandlerCount; ++index) {
    handlers.emplace_back(xllm_rec_create(), xllm_rec_destroy);
    ASSERT_NE(handlers.back(), nullptr);
  }

  XLLM_InitOptions options{};
  xllm_rec_init_options_default(&options);
  options.flashinfer_workspace_buffer_size =
      std::numeric_limits<uint32_t>::max();
  std::promise<void> start;
  const auto ready = start.get_future().share();
  std::vector<std::future<bool>> results;
  results.reserve(kCallerCount);
  for (size_t index = 0; index < kCallerCount; ++index) {
    XLLM_REC_Handler* handler = handlers[index % kHandlerCount].get();
    results.emplace_back(
        std::async(std::launch::async, [handler, ready, options, index]() {
          ready.wait();
          for (int32_t attempt = 0; attempt < kAttempts; ++attempt) {
            const bool initialized =
                index % 2 == 0 ? xllm_rec_initialize(handler, ".", &options)
                               : xllm_rec_initialize_with_devices(
                                     handler, ".", "auto", &options);
            if (initialized) {
              return false;
            }
          }
          return true;
        }));
  }
  start.set_value();
  for (auto& result : results) {
    EXPECT_TRUE(result.get());
  }
  for (const auto& handler : handlers) {
    EXPECT_FALSE(xllm_rec_initialize(handler.get(), ".", &options));
  }
}

TEST(RecCApiTest, InvalidInitializationArgumentsDoNotBlockRetry) {
  HandlerPtr handler(xllm_rec_create(), xllm_rec_destroy);
  ASSERT_NE(handler, nullptr);
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), nullptr, nullptr));
  EXPECT_FALSE(
      xllm_rec_initialize_with_devices(handler.get(), ".", nullptr, nullptr));
  XLLM_InitOptions options{};
  xllm_rec_init_options_default(&options);
  options.flashinfer_workspace_buffer_size =
      std::numeric_limits<uint32_t>::max();
  EXPECT_FALSE(xllm_rec_initialize(handler.get(), ".", &options));
  EXPECT_FALSE(
      xllm_rec_initialize_with_devices(handler.get(), ".", "auto", &options));
}

}  // namespace
