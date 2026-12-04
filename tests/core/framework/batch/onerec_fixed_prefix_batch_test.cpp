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

#include "core/framework/batch/batch.h"
#include "core/framework/batch/onerec_fixed_prefix_batch_input_builder.h"
#include "core/framework/block/block_manager_impl.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/rec_config.h"

namespace xllm {
namespace {

class FixedPrefixRequestFixture final {
 public:
  FixedPrefixRequestFixture(std::string request_id,
                            int32_t candidate_count,
                            int32_t result_width) {
    candidates.resize(candidate_count);
    for (int32_t i = 0; i < candidate_count; ++i) {
      candidates[i].sid1 = i + 1;
      candidates[i].sid2 = i + 2;
      candidates[i].original_index = i;
    }
    sampling.beam_width = result_width;
    sampling.num_return_sequences = result_width;
    stopping.set_max_generated_tokens(1);
    data = MMData(
        MMType::EMBEDDING,
        MMDict{
            {Sequence::ENCODER_SPARSE_EMBEDDING_NAME, torch::ones({2, 4})},
            {Sequence::DECODER_CONTEXT_EMBEDDING_NAME, torch::ones({3, 4})}});
    SequenceParams params{};
    params.request_id = std::move(request_id);
    params.rec_type = RecType::kOneRec;
    params.sampling_param = &sampling;
    params.stopping_checker = &stopping;
    params.fixed_prefix_candidates = &candidates;
    group = std::make_unique<SequencesGroup>(
        prompt, prompt_tokens, embedding, data, params);
  }

  std::string prompt;
  std::vector<int32_t> prompt_tokens;
  torch::Tensor embedding;
  MMData data;
  RequestSamplingParam sampling;
  StoppingChecker stopping;
  std::vector<rec::FixedPrefixCandidate> candidates;
  std::unique_ptr<SequencesGroup> group;
};

class OneRecFixedPrefixBatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    saved_rec_ = RecConfig::get_instance();
    saved_kv_ = KVCacheConfig::get_instance();
    RecConfig::get_instance()
        .enable_onerec_fixed_prefix(true)
        .max_decode_rounds(3);
    KVCacheConfig::get_instance().block_size(128);
  }
  void TearDown() override {
    RecConfig::get_instance() = saved_rec_;
    KVCacheConfig::get_instance() = saved_kv_;
  }
  RecConfig saved_rec_;
  KVCacheConfig saved_kv_;
};

TEST_F(OneRecFixedPrefixBatchTest,
       KeepsContextHostViewsAndRaggedCandidatesAligned) {
  BlockManager::Options options;
  options.num_blocks(8).block_size(128);
  BlockManagerImpl manager(options);
  FixedPrefixRequestFixture first("fixed-1", 2, 1);
  FixedPrefixRequestFixture second("fixed-2", 1, 2);
  std::vector<SequencesGroup*> groups{first.group.get(), second.group.get()};
  for (auto* group : groups) {
    group->sequences()[0]->add_blocks(BlockType::KV, manager.allocate(1));
  }
  const std::vector<uint32_t> allowed_tokens{1, 1};
  const std::vector<torch::Tensor> embeddings;
  const std::vector<MMData> mm_data;
  std::vector<BlockTransferInfo> swaps;
  ModelArgs args;
  OneRecBatchInputBuilderCache cache;
  OneRecFixedPrefixBatchInputBuilder builder(groups,
                                             allowed_tokens,
                                             embeddings,
                                             mm_data,
                                             &swaps,
                                             7,
                                             &args,
                                             BatchForwardType::PREFILL,
                                             nullptr,
                                             &cache);
  auto input = builder.build_rec_forward_input(1, 0);
  EXPECT_EQ(input.token_ids.numel(), 0);
  ASSERT_TRUE(input.token_ids_host.defined());
  EXPECT_EQ(input.host_token_ids().numel(), 0);
  const auto* params = input.input_params.onerec_xattention_params();
  ASSERT_NE(params, nullptr);
  EXPECT_EQ(params->decoder_context_embedding.sizes(),
            torch::IntArrayRef({6, 4}));
  EXPECT_EQ(params->seq_len, 0);
  EXPECT_EQ(params->fixed_prefix_candidate_counts,
            (std::vector<int32_t>{2, 1}));
  EXPECT_EQ(params->fixed_prefix_candidate_offsets,
            (std::vector<int32_t>{0, 2}));
  EXPECT_EQ(params->fixed_prefix_result_widths, (std::vector<int32_t>{1, 2}));
  EXPECT_EQ(input.input_params.attention.host.q_cu_seq_lens,
            (std::vector<int32_t>{3, 6}));
  EXPECT_EQ(input.input_params.meta.q_max_seq_len, 3);
  EXPECT_EQ(input.input_params.meta.kv_max_seq_len, 3);
  EXPECT_TRUE(torch::equal(input.sampling_params.selected_token_idxes,
                           torch::tensor({2, 5}, torch::kInt32)));
}

TEST_F(OneRecFixedPrefixBatchTest, DropsPaddingAndFinishesBeamOneRequest) {
  FixedPrefixRequestFixture first("fixed-1", 2, 1);
  FixedPrefixRequestFixture second("fixed-2", 1, 2);
  Batch batch;
  batch.add(first.group.get());
  batch.add(second.group.get());
  ForwardOutput output;
  output.beam_sequence_group =
      torch::tensor({1, 2, 3, -1, -1, -1, 4, 5, 6, 4, 5, 7}, torch::kInt32)
          .reshape({2, 2, 3});
  output.beam_sequence_group_result_counts = {1, 2};
  output.beam_sequence_group_logprobs = torch::zeros({2, 2, 3});
  batch.process_beam_sequence_group(output);
  const auto& first_rows = first.group->sequences()[0]->beam_seq_group_flat();
  const auto& second_rows = second.group->sequences()[0]->beam_seq_group_flat();
  ASSERT_EQ(first_rows.size(), 1);
  ASSERT_EQ(second_rows.size(), 2);
  EXPECT_EQ(first_rows[0], (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(second_rows[1], (std::vector<int32_t>{4, 5, 7}));
  EXPECT_FALSE(first.group->finished());
  EXPECT_FALSE(second.group->finished());
  batch.finish();
  EXPECT_TRUE(first.group->finished());
  EXPECT_TRUE(second.group->finished());
}

}  // namespace
}  // namespace xllm
