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

#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>

#include "c_api/internal/helper.h"
#include "core/framework/config/rec_config.h"
#include "core/framework/model/rec_causal_lm.h"
#include "core/runtime/rec_beam_utils.h"
#include "rec.pb.h"

namespace xllm::helper {
namespace {
using ResponsePtr =
    std::unique_ptr<XLLM_Response, decltype(&xllm_free_response)>;

static_assert(
    std::is_same_v<
        decltype(&transfer_request_params),
        void (*)(InferenceType, const XLLM_RequestParams*, RequestParams*)>);
static_assert(
    std::is_same_v<decltype(&convert_c_infer_input_tensors_to_onerec_mm_data),
                   bool (*)(const XLLM_InferInputTensorDesc*,
                            size_t,
                            MMData*,
                            std::string*)>);

class LogitsProbeModel final {
 public:
  ModelOutput forward(const torch::Tensor&,
                      const torch::Tensor&,
                      std::vector<KVCache>&,
                      const ModelInputParams&) {
    return {};
  }
  torch::Tensor pooler(const torch::Tensor& hidden, const torch::Tensor&) {
    return hidden;
  }
  torch::Tensor logits(const torch::Tensor& hidden, const torch::Tensor&) {
    return hidden;
  }
  torch::Tensor logits(const torch::Tensor& hidden,
                       const torch::Tensor&,
                       int32_t step,
                       bool full_vocab = false) {
    last_step = step;
    last_full_vocab = full_vocab;
    return hidden;
  }
  void load_model(std::unique_ptr<ModelLoader>) {}
  void prepare_expert_weight(int32_t, const std::vector<int32_t>&) {}
  void update_expert_weight(int32_t) {}

  int32_t last_step = -1;
  bool last_full_vocab = false;
};

TEST(RecTensorTest, ForwardsFullVocabularyThroughRecModelWrapper) {
  auto model = std::make_shared<LogitsProbeModel>();
  RecCausalLMImpl<std::shared_ptr<LogitsProbeModel>> wrapper(
      model, torch::TensorOptions().device(torch::kCPU));
  CausalLM& interface = wrapper;
  const auto hidden = torch::ones({1, 4});
  const auto rows = torch::zeros({1}, torch::kInt64);
  interface.logits(hidden, rows, 2, true);
  EXPECT_EQ(model->last_step, 2);
  EXPECT_TRUE(model->last_full_vocab);
  interface.logits(hidden, rows, 1);
  EXPECT_EQ(model->last_step, 1);
  EXPECT_FALSE(model->last_full_vocab);
}

TEST(RecTensorTest, CopiesBfloatInputBeforeReturningToCaller) {
  std::vector<torch::BFloat16> values(8, torch::BFloat16(1.0F));
  const int64_t shape[] = {2, 4};
  const XLLM_InferInputTensorDesc input{
      "sparse_embedding",
      static_cast<int32_t>(proto::DataType::BFLOAT16),
      shape,
      2,
      values.data(),
      values.size()};
  MMData converted;
  std::string error;
  ASSERT_TRUE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &input, 1, &converted, &error))
      << error;
  std::fill(values.begin(), values.end(), torch::BFloat16(9.0F));
  const auto& tensor =
      std::get<torch::Tensor>(converted.items<MMDict>().at("sparse_embedding"));
  EXPECT_EQ(tensor.scalar_type(), torch::kBFloat16);
  EXPECT_EQ(tensor.sum().item<float>(), 8.0F);
}

TEST(RecTensorTest, ConvertsFloatAndRejectsMalformedDescriptors) {
  std::vector<float> values(8, 0.5F);
  int64_t shape[] = {2, 4};
  XLLM_InferInputTensorDesc input{"sparse_embedding",
                                  static_cast<int32_t>(proto::DataType::FLOAT),
                                  shape,
                                  2,
                                  values.data(),
                                  values.size()};
  MMData converted;
  std::string error;
  ASSERT_TRUE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &input, 1, &converted, &error));
  const auto& tensor =
      std::get<torch::Tensor>(converted.items<MMDict>().at("sparse_embedding"));
  EXPECT_EQ(tensor.scalar_type(), torch::kBFloat16);
  EXPECT_EQ(tensor.sum().item<float>(), 4.0F);
  input.num_elements = 7;
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &input, 1, &converted, &error));
  input.num_elements = 8;
  shape[0] = std::numeric_limits<int64_t>::max();
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &input, 1, &converted, &error));
  shape[0] = 2;
  input.name = "unsupported";
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &input, 1, &converted, &error));
  input.name = "decoder_context_embedding";
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &input, 1, &converted, &error));
  input.name = "sparse_embedding";
  const XLLM_InferInputTensorDesc duplicate[] = {input, input};
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      duplicate, 2, &converted, &error));
  input.data = nullptr;
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &input, 1, &converted, &error));
}

TEST(RecTensorTest, CopiesFixedPrefixTensorWithoutFloatingConversion) {
  std::vector<float> embeddings(8, 0.5F);
  int32_t sids[] = {1, 2, 8193, 131073};
  const int64_t embedding_shape[] = {2, 4};
  const int64_t sid_shape[] = {2, 2};
  const XLLM_InferInputTensorDesc inputs[] = {
      {"fixed_prefix_sids",
       static_cast<int32_t>(proto::DataType::INT32),
       sid_shape,
       2,
       sids,
       4},
      {"sparse_embedding",
       static_cast<int32_t>(proto::DataType::FLOAT),
       embedding_shape,
       2,
       embeddings.data(),
       embeddings.size()}};
  MMData converted;
  std::string error;
  ASSERT_TRUE(convert_c_infer_input_tensors_to_onerec_mm_data(
      inputs, 2, &converted, &error))
      << error;
  sids[0] = 99;
  sids[3] = 99;
  ASSERT_EQ(converted.items<MMDict>().size(), 2);
  const auto& sid_tensor = std::get<torch::Tensor>(
      converted.items<MMDict>().at("fixed_prefix_sids"));
  EXPECT_EQ(sid_tensor.scalar_type(), torch::kInt32);
  ASSERT_EQ(sid_tensor.dim(), 2);
  EXPECT_EQ(sid_tensor.size(0), 2);
  EXPECT_EQ(sid_tensor.size(1), 2);
  const auto pairs = sid_tensor.accessor<int32_t, 2>();
  EXPECT_EQ(pairs[0][0], 1);
  EXPECT_EQ(pairs[0][1], 2);
  EXPECT_EQ(pairs[1][0], 8193);
  EXPECT_EQ(pairs[1][1], 131073);
  const auto& tensor =
      std::get<torch::Tensor>(converted.items<MMDict>().at("sparse_embedding"));
  EXPECT_EQ(tensor.scalar_type(), torch::kBFloat16);
  EXPECT_EQ(tensor.sum().item<float>(), 4.0F);
}

TEST(RecTensorTest, FixedPrefixTensorRejectsMalformedDescriptors) {
  const float embedding[] = {0.5F};
  const int64_t embedding_shape[] = {1, 1};
  const int32_t sids[] = {1, 2};
  const int64_t shape[] = {1, 2};
  const int64_t empty_shape[] = {0, 2};
  const int64_t negative_shape[] = {-1, 2};
  const int64_t narrow_shape[] = {1, 1};
  const int64_t wide_shape[] = {1, 3};
  const int64_t large_shape[] = {
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / 2 + 1, 2};
  const XLLM_InferInputTensorDesc valid{
      "fixed_prefix_sids",
      static_cast<int32_t>(proto::DataType::INT32),
      shape,
      2,
      sids,
      2};
  std::vector<XLLM_InferInputTensorDesc> invalid;
  invalid.reserve(15);
  for (const proto::DataType dtype : {proto::DataType::FLOAT,
                                      proto::DataType::INT64,
                                      proto::DataType::BFLOAT16}) {
    XLLM_InferInputTensorDesc input = valid;
    input.data_type = static_cast<int32_t>(dtype);
    invalid.emplace_back(input);
  }
  for (const int64_t* dims :
       {empty_shape, negative_shape, narrow_shape, wide_shape, large_shape}) {
    XLLM_InferInputTensorDesc input = valid;
    input.shape = dims;
    invalid.emplace_back(input);
  }
  for (const size_t rank : {size_t{0}, size_t{1}, size_t{3}}) {
    XLLM_InferInputTensorDesc input = valid;
    input.shape_len = rank;
    invalid.emplace_back(input);
  }
  XLLM_InferInputTensorDesc input = valid;
  input.shape = nullptr;
  invalid.emplace_back(input);
  input = valid;
  input.data = nullptr;
  invalid.emplace_back(input);
  input = valid;
  input.num_elements = 1;
  invalid.emplace_back(input);
  input.num_elements = 8;
  invalid.emplace_back(input);
  for (const auto& malformed : invalid) {
    const XLLM_InferInputTensorDesc inputs[] = {
        {"sparse_embedding",
         static_cast<int32_t>(proto::DataType::FLOAT),
         embedding_shape,
         2,
         embedding,
         1},
        malformed};
    MMData converted;
    std::string error;
    EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
        inputs, 2, &converted, &error));
    EXPECT_TRUE(converted.empty());
    EXPECT_FALSE(error.empty());
  }
}

TEST(RecTensorTest, FixedPrefixTensorRejectsDuplicateAndMissingInputs) {
  const float embedding[] = {0.5F};
  const int64_t embedding_shape[] = {1, 1};
  const int32_t sids[] = {1, 2};
  const int64_t shape[] = {1, 2};
  const XLLM_InferInputTensorDesc sid{
      "fixed_prefix_sids",
      static_cast<int32_t>(proto::DataType::INT32),
      shape,
      2,
      sids,
      2};
  const XLLM_InferInputTensorDesc inputs[] = {
      {"sparse_embedding",
       static_cast<int32_t>(proto::DataType::FLOAT),
       embedding_shape,
       2,
       embedding,
       1},
      sid,
      sid};
  MMData converted;
  std::string error;
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      inputs, 3, &converted, &error));
  EXPECT_TRUE(converted.empty());
  EXPECT_FALSE(convert_c_infer_input_tensors_to_onerec_mm_data(
      &sid, 1, &converted, &error));
  EXPECT_TRUE(converted.empty());
  ASSERT_TRUE(convert_c_infer_input_tensors_to_onerec_mm_data(
      inputs, 2, &converted, &error))
      << error;
  EXPECT_TRUE(converted.has("fixed_prefix_sids"));
  ASSERT_TRUE(convert_c_infer_input_tensors_to_onerec_mm_data(
      inputs, 1, &converted, &error))
      << error;
  EXPECT_FALSE(converted.has("fixed_prefix_sids"));
}

class RecOutputTensorTest : public ::testing::Test {
 protected:
  void SetUp() override { saved_ = RecConfig::get_instance(); }
  void TearDown() override { RecConfig::get_instance() = saved_; }
  bool prepare(const XLLM_RequestParams* params,
               RequestParams* converted,
               std::string* error,
               MMData* mm_data = nullptr,
               InferenceType inference_type = InferenceType::REC_COMPLETIONS) {
    transfer_request_params(inference_type, params, converted);
    return prepare_rec_request_params(
        inference_type, params, mm_data, converted, error);
  }
  RecConfig saved_;
};

TEST_F(RecOutputTensorTest, FixedPrefixCopiesCandidateArrays) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  int32_t sid1[] = {1, 3};
  int32_t sid2[] = {2, 4};
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  params.fixed_prefix_candidate_count = 2;
  params.fixed_prefix_sid1 = sid1;
  params.fixed_prefix_sid2 = sid2;
  params.beam_width = 1;
  RequestParams converted;
  std::string error;
  ASSERT_TRUE(prepare(&params, &converted, &error)) << error;
  sid1[0] = 99;
  sid2[1] = 99;
  ASSERT_TRUE(converted.fixed_prefix_candidates.has_value());
  const auto& candidates = *converted.fixed_prefix_candidates;
  ASSERT_EQ(candidates.size(), 2);
  EXPECT_EQ(candidates[0].sid1, 1);
  EXPECT_EQ(candidates[1].sid2, 4);
  EXPECT_EQ(candidates[1].original_index, 1);
  EXPECT_EQ(converted.max_tokens, 1);
  EXPECT_EQ(converted.n, 1);
  EXPECT_EQ(converted.best_of, 1);
  EXPECT_EQ(converted.num_return_sequences, 1);
}

TEST_F(RecOutputTensorTest, FixedTensorCandidatesMatchLegacyParameters) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  std::vector<float> embeddings(8, 0.5F);
  int32_t sids[] = {1, 2, 3, 4};
  const int64_t embedding_shape[] = {2, 4};
  const int64_t sid_shape[] = {2, 2};
  const XLLM_InferInputTensorDesc inputs[] = {
      {"sparse_embedding",
       static_cast<int32_t>(proto::DataType::FLOAT),
       embedding_shape,
       2,
       embeddings.data(),
       embeddings.size()},
      {"fixed_prefix_sids",
       static_cast<int32_t>(proto::DataType::INT32),
       sid_shape,
       2,
       sids,
       4}};
  MMData input;
  std::string error;
  ASSERT_TRUE(convert_c_infer_input_tensors_to_onerec_mm_data(
      inputs, 2, &input, &error))
      << error;
  MMData prepared_input = input;
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  params.beam_width = 1;
  RequestParams tensor_params;
  ASSERT_TRUE(prepare(&params, &tensor_params, &error, &prepared_input))
      << error;
  EXPECT_FALSE(prepared_input.has("fixed_prefix_sids"));
  EXPECT_EQ(prepared_input.items<MMDict>().size(), 1);
  EXPECT_TRUE(input.has("fixed_prefix_sids"));
  int32_t sid1[] = {1, 3};
  int32_t sid2[] = {2, 4};
  params.fixed_prefix_candidate_count = 2;
  params.fixed_prefix_sid1 = sid1;
  params.fixed_prefix_sid2 = sid2;
  RequestParams legacy_params;
  ASSERT_TRUE(prepare(&params, &legacy_params, &error)) << error;
  ASSERT_TRUE(tensor_params.fixed_prefix_candidates.has_value());
  const auto& tensor_rows = *tensor_params.fixed_prefix_candidates;
  const auto& legacy_rows = *legacy_params.fixed_prefix_candidates;
  ASSERT_EQ(tensor_rows.size(), legacy_rows.size());
  for (size_t index = 0; index < tensor_rows.size(); ++index) {
    EXPECT_EQ(tensor_rows[index].sid1, legacy_rows[index].sid1);
    EXPECT_EQ(tensor_rows[index].sid2, legacy_rows[index].sid2);
    EXPECT_EQ(tensor_rows[index].original_index,
              legacy_rows[index].original_index);
    EXPECT_TRUE(std::isnan(tensor_rows[index].logp1));
    EXPECT_TRUE(std::isnan(tensor_rows[index].logp2));
  }
  std::get<torch::Tensor>(input.items<MMDict>().at("fixed_prefix_sids"))
      .fill_(99);
  EXPECT_EQ(tensor_rows[0].sid1, 1);
  EXPECT_EQ(tensor_params.max_tokens, legacy_params.max_tokens);
  EXPECT_EQ(tensor_params.n, legacy_params.n);
  EXPECT_EQ(tensor_params.best_of, legacy_params.best_of);
  EXPECT_EQ(tensor_params.beam_width, legacy_params.beam_width);
  EXPECT_EQ(tensor_params.num_return_sequences,
            legacy_params.num_return_sequences);
}

TEST_F(RecOutputTensorTest, FixedTensorCandidatesRejectConflictingSources) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  MMData input(MMType::EMBEDDING,
               MMDict{{"fixed_prefix_sids",
                       torch::tensor({1, 2}, torch::kInt32).reshape({1, 2})}});
  const int32_t sid = 1;
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  RequestParams converted;
  std::string error;
  const auto transfer = [&] {
    return prepare(&params, &converted, &error, &input);
  };
  params.fixed_prefix_candidate_count = 1;
  EXPECT_FALSE(transfer());
  params.fixed_prefix_candidate_count = 0;
  params.fixed_prefix_sid1 = &sid;
  EXPECT_FALSE(transfer());
  params.fixed_prefix_sid1 = nullptr;
  params.fixed_prefix_sid2 = &sid;
  EXPECT_FALSE(transfer());
  EXPECT_FALSE(converted.fixed_prefix_candidates.has_value());
  EXPECT_TRUE(input.has("fixed_prefix_sids"));
}

TEST_F(RecOutputTensorTest, FixedTensorCandidatesRequireMatchingServiceMode) {
  MMData input(MMType::EMBEDDING,
               MMDict{{"fixed_prefix_sids",
                       torch::tensor({1, 2}, torch::kInt32).reshape({1, 2})}});
  MMData empty(
      MMType::EMBEDDING,
      MMDict{{"fixed_prefix_sids", torch::empty({0, 2}, torch::kInt32)}});
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  RequestParams converted;
  std::string error;
  RecConfig::get_instance().enable_onerec_fixed_prefix(false);
  EXPECT_TRUE(prepare(&params, &converted, &error));
  EXPECT_FALSE(prepare(&params, &converted, &error, &input));
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  EXPECT_FALSE(prepare(&params, &converted, &error));
  EXPECT_FALSE(prepare(&params, &converted, &error, &empty));
  EXPECT_FALSE(prepare(&params,
                       &converted,
                       &error,
                       &input,
                       InferenceType::REC_CHAT_COMPLETIONS));
  EXPECT_FALSE(prepare(&params,
                       &converted,
                       &error,
                       &input,
                       InferenceType::REC_TOKENID_COMPLETIONS));
  EXPECT_FALSE(converted.fixed_prefix_candidates.has_value());
}

TEST_F(RecOutputTensorTest, FixedPrefixRejectsMissingAndUnsupportedCandidates) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  RequestParams converted;
  std::string error;
  const auto transfer = [&] { return prepare(&params, &converted, &error); };
  EXPECT_FALSE(transfer());
  int32_t sid = 1;
  params.fixed_prefix_candidate_count = 1;
  params.fixed_prefix_sid1 = &sid;
  EXPECT_FALSE(transfer());
  params.fixed_prefix_sid2 = &sid;
  params.fixed_prefix_candidate_count = 0;
  EXPECT_FALSE(transfer());
  params.fixed_prefix_candidate_count = std::numeric_limits<uint32_t>::max();
  EXPECT_FALSE(transfer());
  params.fixed_prefix_candidate_count = 1;
  EXPECT_FALSE(prepare(&params,
                       &converted,
                       &error,
                       nullptr,
                       InferenceType::REC_CHAT_COMPLETIONS));
  RecConfig::get_instance().enable_onerec_fixed_prefix(false);
  EXPECT_FALSE(transfer());
  EXPECT_FALSE(converted.fixed_prefix_candidates.has_value());
  EXPECT_FALSE(error.empty());
}

TEST_F(RecOutputTensorTest, GenericTransferDoesNotInterpretSidControlData) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  params.n = 3;
  params.best_of = 4;
  params.max_tokens = 7;
  params.fixed_prefix_candidate_count = 1;
  params.fixed_prefix_sid1 = nullptr;
  params.fixed_prefix_sid2 = nullptr;
  for (const InferenceType inference_type :
       {InferenceType::LLM_COMPLETIONS, InferenceType::REC_COMPLETIONS}) {
    RequestParams converted;
    transfer_request_params(inference_type, &params, &converted);
    EXPECT_EQ(converted.n, 3);
    EXPECT_EQ(converted.best_of, 4);
    EXPECT_EQ(converted.max_tokens, 7);
    EXPECT_FALSE(converted.fixed_prefix_candidates.has_value());
  }
}

TEST_F(RecOutputTensorTest, NormalPreparationPreservesOptionsAndEmbeddings) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(false);
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  params.n = 3;
  params.best_of = 4;
  params.max_tokens = 3;
  MMData input(MMType::EMBEDDING,
               MMDict{{"sparse_embedding", torch::ones({2, 4})}});
  const auto& original =
      std::get<torch::Tensor>(input.items<MMDict>().at("sparse_embedding"));
  RequestParams converted;
  std::string error;
  ASSERT_TRUE(prepare(&params, &converted, &error, &input)) << error;
  EXPECT_EQ(converted.n, 3);
  EXPECT_EQ(converted.best_of, 4);
  EXPECT_EQ(converted.max_tokens, 3);
  EXPECT_FALSE(converted.fixed_prefix_candidates.has_value());
  EXPECT_EQ(input.items<MMDict>().size(), 1);
  EXPECT_EQ(
      original.data_ptr(),
      std::get<torch::Tensor>(input.items<MMDict>().at("sparse_embedding"))
          .data_ptr());
}

TEST_F(RecOutputTensorTest, PreparationRejectsMalformedMmDataSids) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  const std::vector<torch::Tensor> invalid = {
      {},
      torch::ones({1, 2}),
      torch::ones({1, 2}, torch::kInt64),
      torch::ones({2}, torch::kInt32),
      torch::ones({1, 3}, torch::kInt32),
      torch::ones({1, 2, 1}, torch::kInt32),
      torch::empty({0, 2}, torch::kInt32)};
  for (const auto& sids : invalid) {
    MMData input(MMType::EMBEDDING, MMDict{{"fixed_prefix_sids", sids}});
    RequestParams converted;
    std::string error;
    EXPECT_FALSE(prepare(nullptr, &converted, &error, &input));
    EXPECT_FALSE(converted.fixed_prefix_candidates.has_value());
    EXPECT_TRUE(input.has("fixed_prefix_sids"));
    EXPECT_FALSE(error.empty());
  }
  MMData input(MMType::EMBEDDING,
               MMDict{{"fixed_prefix_sids", std::vector<torch::Tensor>{}}});
  RequestParams converted;
  std::string error;
  EXPECT_FALSE(prepare(nullptr, &converted, &error, &input));
  EXPECT_FALSE(prepare_rec_request_params(
      InferenceType::REC_COMPLETIONS, nullptr, &input, nullptr, &error));
}

TEST_F(RecOutputTensorTest, PreparationHandlesNoncontiguousSidsAndDefaults) {
  RecConfig::get_instance().enable_onerec_fixed_prefix(true);
  const auto sids =
      torch::tensor({1, 3, 5, 2, 4, 6}, torch::kInt32).reshape({2, 3}).t();
  ASSERT_FALSE(sids.is_contiguous());
  MMData input(MMType::EMBEDDING, MMDict{{"fixed_prefix_sids", sids}});
  XLLM_RequestParams params = XLLM_REC_REQUEST_PARAMS_DEFAULT;
  params.beam_width = 0;
  params.num_return_sequences = 0;
  RequestParams converted;
  std::string error;
  ASSERT_TRUE(prepare(&params, &converted, &error, &input)) << error;
  ASSERT_TRUE(converted.fixed_prefix_candidates.has_value());
  const auto& candidates = *converted.fixed_prefix_candidates;
  ASSERT_EQ(candidates.size(), 3);
  EXPECT_EQ(candidates[2].sid1, 5);
  EXPECT_EQ(candidates[2].sid2, 6);
  EXPECT_EQ(candidates[2].original_index, 2);
  EXPECT_EQ(converted.beam_width, 1);
  EXPECT_EQ(converted.num_return_sequences, 1);
  EXPECT_EQ(converted.n, 1);
  EXPECT_EQ(converted.best_of, 1);
  EXPECT_EQ(converted.max_tokens, 1);

  MMData default_input(MMType::EMBEDDING, MMDict{{"fixed_prefix_sids", sids}});
  ASSERT_TRUE(prepare(nullptr, &converted, &error, &default_input)) << error;
  EXPECT_EQ(converted.beam_width, XLLM_REC_REQUEST_PARAMS_DEFAULT.beam_width);
}

TEST_F(RecOutputTensorTest, EmptyFixedPrefixOutputKeepsTensorContract) {
  for (const bool convert_items : {false, true}) {
    RecConfig::get_instance().enable_convert_tokens_to_item(convert_items);
    RequestOutput output;
    ResponsePtr response(new XLLM_Response{}, xllm_free_response);
    ASSERT_TRUE(populate_raw_output_tensors(
        InferenceType::REC_COMPLETIONS, output, response.get()));
    ASSERT_EQ(response->output_tensors.entries_size, 1);
    const auto& tensor = response->output_tensors.entries[0];
    EXPECT_EQ(tensor.data_type,
              static_cast<int32_t>(convert_items ? proto::DataType::INT64
                                                 : proto::DataType::INT32));
    EXPECT_EQ(tensor.shape_len, convert_items ? 1 : 2);
    EXPECT_EQ(tensor.shape[0], 0);
    EXPECT_EQ(tensor.num_elements, 0);
    if (!convert_items) {
      EXPECT_EQ(tensor.shape[1], 0);
    }
  }
}

TEST_F(RecOutputTensorTest, TokenTensorMatchesActualRows) {
  RecConfig::get_instance()
      .enable_convert_tokens_to_item(false)
      .enable_output_sku_logprobs(false)
      .max_decode_rounds(3);
  RequestOutput output;
  output.outputs.resize(2);
  output.outputs[0].token_ids = {1, 2, 3};
  output.outputs[1].token_ids = {4, 5, 6};
  ResponsePtr response(new XLLM_Response{}, xllm_free_response);
  ASSERT_TRUE(populate_raw_output_tensors(
      InferenceType::REC_COMPLETIONS, output, response.get()));
  const auto& tensor = response->output_tensors.entries[0];
  EXPECT_STREQ(tensor.name, "rec_result");
  EXPECT_EQ(tensor.shape[0], 2);
  EXPECT_EQ(tensor.shape[1], 3);
  EXPECT_EQ(tensor.num_elements, 6);
  EXPECT_EQ(static_cast<const int32_t*>(tensor.data)[5], 6);
}

TEST_F(RecOutputTensorTest, ItemCountAndExtendedOutputsStayAligned) {
  RecConfig::get_instance()
      .enable_convert_tokens_to_item(true)
      .enable_output_sku_logprobs(true)
      .enable_extended_item_info(true)
      .total_conversion_threshold(1)
      .max_decode_rounds(3);
  RequestOutput output;
  output.outputs.resize(1);
  output.outputs[0].item_ids_list = {42, 43};
  output.outputs[0].token_ids_logprobs = {-0.5F, -0.8F, -1.0F};
  ResponsePtr response(new XLLM_Response{}, xllm_free_response);
  ASSERT_TRUE(populate_raw_output_tensors(
      InferenceType::REC_COMPLETIONS, output, response.get()));
  ASSERT_EQ(response->output_tensors.entries_size, 4);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(response->output_tensors.entries[i].shape[0], 1);
  }
  EXPECT_EQ(
      static_cast<const int64_t*>(response->output_tensors.entries[0].data)[0],
      42);
}

TEST_F(RecOutputTensorTest, EmptyItemSetHasZeroSizedTensor) {
  RecConfig::get_instance()
      .enable_convert_tokens_to_item(true)
      .enable_output_sku_logprobs(false)
      .enable_extended_item_info(false)
      .max_decode_rounds(3);
  RequestOutput output;
  output.outputs.resize(1);
  ResponsePtr response(new XLLM_Response{}, xllm_free_response);
  ASSERT_TRUE(populate_raw_output_tensors(
      InferenceType::REC_COMPLETIONS, output, response.get()));
  EXPECT_EQ(response->output_tensors.entries[0].shape[0], 0);
  EXPECT_EQ(response->output_tensors.entries[0].num_elements, 0);
}

TEST_F(RecOutputTensorTest, CumulativeBeamScoresReachRawAndStructuredOutputs) {
  RecConfig::get_instance()
      .enable_output_sku_logprobs(true)
      .enable_extended_item_info(false)
      .total_conversion_threshold(10)
      .max_decode_rounds(3);
  auto history = torch::zeros({1, 2, 3});
  const auto scores0 = torch::tensor({-1.f, -2.f}).reshape({2, 1});
  const auto scores1 = torch::tensor({-2.5f, -3.f}).reshape({2, 1});
  const auto scores2 = torch::tensor({-3.25f, -3.5f}).reshape({2, 1});
  const auto parents = torch::tensor({1, 0}, torch::kInt32);
  runtime::detail::write_beam_round_step_logprobs(
      scores0, {}, /*batch_size=*/1, /*round=*/0, history);
  runtime::detail::write_beam_round_step_logprobs(scores1,
                                                  parents,
                                                  /*batch_size=*/1,
                                                  /*round=*/1,
                                                  history);
  runtime::detail::write_beam_round_step_logprobs(scores2,
                                                  parents,
                                                  /*batch_size=*/1,
                                                  /*round=*/2,
                                                  history);
  RequestOutput output;
  output.outputs.resize(2);
  output.outputs[0].token_ids = {11, 12, 13};
  output.outputs[1].token_ids = {21, 22, 23};
  output.outputs[0].item_ids_list = {42, 43};
  output.outputs[1].item_ids_list = {44};
  const auto values = history.accessor<float, 3>();
  for (int32_t row = 0; row < 2; ++row) {
    output.outputs[row].token_ids_logprobs.reserve(3);
    for (int32_t column = 0; column < 3; ++column) {
      output.outputs[row].token_ids_logprobs.emplace_back(
          values[0][row][column]);
    }
  }
  const std::vector<float> expected = {-1.f, -3.f, -3.25f, -2.f, -2.5f, -3.5f};
  for (bool convert_items : {false, true}) {
    SCOPED_TRACE(convert_items);
    RecConfig::get_instance().enable_convert_tokens_to_item(convert_items);
    ResponsePtr response(
        build_success_response(InferenceType::REC_COMPLETIONS,
                               output,
                               RecPipelineType::kOneRecXAttentionPipeline,
                               "score-contract",
                               /*created_time=*/0,
                               "model"),
        xllm_free_response);
    ASSERT_NE(response, nullptr);
    ASSERT_EQ(response->output_tensors.entries_size, 2);
    const auto& raw = response->output_tensors.entries[1];
    EXPECT_STREQ(raw.name, "sku_logprobs");
    EXPECT_EQ(raw.data_type, static_cast<int32_t>(proto::DataType::FLOAT));
    ASSERT_EQ(raw.shape_len, 2);
    EXPECT_EQ(raw.shape[0], convert_items ? 3 : 2);
    EXPECT_EQ(raw.shape[1], 3);
    const std::vector<size_t> output_rows = convert_items
                                                ? std::vector<size_t>{0, 0, 1}
                                                : std::vector<size_t>{0, 1};
    ASSERT_EQ(raw.num_elements, output_rows.size() * 3);
    const auto* raw_values = static_cast<const float*>(raw.data);
    for (size_t row = 0; row < output_rows.size(); ++row) {
      for (size_t column = 0; column < 3; ++column) {
        EXPECT_EQ(raw_values[row * 3 + column],
                  expected[output_rows[row] * 3 + column]);
      }
    }
    ASSERT_EQ(response->rec_outputs.entries_size, 2);
    for (size_t row = 0; row < 2; ++row) {
      const auto& structured = response->rec_outputs.entries[row];
      ASSERT_EQ(structured.rec_token_logprobs_size, 3);
      for (size_t column = 0; column < 3; ++column) {
        EXPECT_EQ(structured.rec_token_logprobs[column],
                  expected[row * 3 + column]);
      }
    }
  }
}

TEST_F(RecOutputTensorTest, VocabularyProbabilitiesPreserveRowsAndWidth) {
  RecConfig::get_instance()
      .enable_convert_tokens_to_item(false)
      .enable_output_sku_logprobs(false)
      .max_decode_rounds(1);
  RequestOutput output;
  output.outputs.resize(2);
  output.outputs[0].embedding = torch::tensor({0.2F, 0.3F, 0.5F});
  output.outputs[1].embedding = torch::tensor({0.1F, 0.2F, 0.7F});
  ResponsePtr response(new XLLM_Response{}, xllm_free_response);
  ASSERT_TRUE(populate_raw_output_tensors(
      InferenceType::REC_COMPLETIONS, output, response.get()));
  ASSERT_EQ(response->output_tensors.entries_size, 2);
  const auto& tensor = response->output_tensors.entries[1];
  EXPECT_STREQ(tensor.name, "vocab_probs");
  EXPECT_EQ(tensor.shape[0], 2);
  EXPECT_EQ(tensor.shape[1], 3);
  EXPECT_EQ(tensor.num_elements, 6);
  EXPECT_FLOAT_EQ(static_cast<const float*>(tensor.data)[5], 0.7F);
}

TEST_F(RecOutputTensorTest, RejectsInconsistentVocabularyRows) {
  RecConfig::get_instance()
      .enable_convert_tokens_to_item(false)
      .enable_output_sku_logprobs(false)
      .max_decode_rounds(1);
  RequestOutput output;
  output.outputs.resize(2);
  output.outputs[0].embedding = torch::tensor({0.2F, 0.3F, 0.5F});
  output.outputs[1].embedding = torch::tensor({0.1F, 0.9F});
  ResponsePtr response(new XLLM_Response{}, xllm_free_response);
  EXPECT_THROW(populate_raw_output_tensors(
                   InferenceType::REC_COMPLETIONS, output, response.get()),
               std::invalid_argument);
}
}  // namespace
}  // namespace xllm::helper
