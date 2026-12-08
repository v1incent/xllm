/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/framework/batch/onerec_fixed_prefix_batch_input_builder.h"

#include <glog/logging.h>

#include <numeric>

namespace xllm {

OneRecFixedPrefixBatchInputBuilder::OneRecFixedPrefixBatchInputBuilder(
    const std::vector<SequencesGroup*>& sequence_groups,
    const std::vector<uint32_t>& allowed_max_tokens,
    const std::vector<torch::Tensor>& input_embeddings_vec,
    const std::vector<MMData>& mm_data_vec,
    std::vector<BlockTransferInfo>* swap_block_transfer_infos,
    const uint64_t batch_id,
    const ModelArgs* args,
    BatchForwardType batch_forward_type,
    MPMCThreadPool* thread_pool,
    OneRecBatchInputBuilderCache* perf_cache)
    : OneRecXAttentionBatchInputBuilder(sequence_groups,
                                        allowed_max_tokens,
                                        input_embeddings_vec,
                                        mm_data_vec,
                                        swap_block_transfer_infos,
                                        batch_id,
                                        args,
                                        batch_forward_type,
                                        thread_pool,
                                        perf_cache),
      sequence_groups_(sequence_groups) {}

ForwardInput OneRecFixedPrefixBatchInputBuilder::build_rec_forward_input(
    uint32_t num_decoding_tokens,
    uint32_t min_decoding_batch_size) {
  auto input = OneRecXAttentionBatchInputBuilder::build_rec_forward_input(
      num_decoding_tokens, min_decoding_batch_size);
  if (!sequence_groups_.empty()) {
    auto& input_params = input.input_params;
    auto& onerec_params = input_params.mutable_onerec_xattention_params();
    const int32_t num_sequences = input_params.meta.num_sequences;
    CHECK_EQ(onerec_params.group_width, 1);
    const int64_t context_length =
        input_params.meta.q_max_seq_len - onerec_params.seq_len;
    if (onerec_params.seq_len > 0) {
      const auto& context = onerec_params.decoder_context_embedding;
      onerec_params.decoder_context_embedding =
          context.narrow(2, 0, context_length)
              .reshape({num_sequences * context_length, context.size(-1)});
    }
    input.token_ids = input.token_ids.narrow(0, 0, 0);
    input.token_ids_host = input.token_ids;
    onerec_params.seq_len = 0;
    for (auto& tokens : onerec_params.generated_tokens) {
      tokens.clear();
    }
    input_params.meta.q_max_seq_len = context_length;
    input_params.meta.kv_max_seq_len = context_length;
#if defined(USE_NPU)
    input_params.attention.host.q_seq_lens.assign(num_sequences,
                                                  context_length);
#else
    for (size_t i = 0; i < input_params.attention.host.q_seq_lens.size(); ++i) {
      input_params.attention.host.q_seq_lens[i] = i * context_length;
    }
#endif
    input_params.attention.host.kv_seq_lens =
        input_params.attention.host.q_seq_lens;
    input_params.attention.host.q_cu_seq_lens.resize(num_sequences);
    for (int32_t i = 0; i < num_sequences; ++i) {
      input_params.attention.host.q_cu_seq_lens[i] = (i + 1) * context_length;
    }
    input_params.attention.device.q_cu_seq_lens =
        torch::tensor(input_params.attention.host.q_cu_seq_lens,
                      input_params.attention.device.q_seq_lens.options());
    input_params.attention.device.q_seq_lens =
        torch::tensor(input_params.attention.host.q_seq_lens,
                      input_params.attention.device.q_seq_lens.options());
    input_params.attention.device.kv_seq_lens =
        torch::tensor(input_params.attention.host.kv_seq_lens,
                      input_params.attention.device.kv_seq_lens.options());
    input.sampling_params.selected_token_idxes =
        torch::arange(1,
                      num_sequences + 1,
                      input.sampling_params.selected_token_idxes.options()) *
            context_length -
        1;
    input.step_decode->total_round = 1;
    input.step_decode->full_kv_shape.clear();
    onerec_params.fixed_prefix_candidates.clear();
    onerec_params.fixed_prefix_candidates.reserve(
        static_cast<size_t>(num_sequences));
    onerec_params.fixed_prefix_candidate_offsets.clear();
    onerec_params.fixed_prefix_candidate_counts.clear();
    onerec_params.fixed_prefix_result_widths.clear();
    onerec_params.fixed_prefix_candidate_offsets.reserve(
        static_cast<size_t>(num_sequences));
    onerec_params.fixed_prefix_candidate_counts.reserve(
        static_cast<size_t>(num_sequences));
    onerec_params.fixed_prefix_result_widths.reserve(
        static_cast<size_t>(num_sequences));
    int32_t candidate_offset = 0;
    for (auto* group : sequence_groups_) {
      for (const auto& sequence : group->sequences()) {
        const auto& candidates = sequence->fixed_prefix_candidates();
        onerec_params.fixed_prefix_candidates.emplace_back(candidates);
        onerec_params.fixed_prefix_candidate_offsets.emplace_back(
            candidate_offset);
        onerec_params.fixed_prefix_candidate_counts.emplace_back(
            static_cast<int32_t>(candidates.size()));
        const auto* sampling_param = sequence->sampling_param();
        const int32_t result_width =
            sampling_param == nullptr
                ? 1
                : (sampling_param->num_return_sequences > 0
                       ? sampling_param->num_return_sequences
                       : (sampling_param->beam_width > 0
                              ? sampling_param->beam_width
                              : 1));
        onerec_params.fixed_prefix_result_widths.emplace_back(result_width);
        candidate_offset += static_cast<int32_t>(candidates.size());
      }
    }

    CHECK_EQ(input_params.embedding.request_ids.size(),
             onerec_params.fixed_prefix_candidates.size());
    CHECK_EQ(input_params.embedding.request_ids.size(),
             onerec_params.fixed_prefix_candidate_offsets.size());
    CHECK_EQ(input_params.embedding.request_ids.size(),
             onerec_params.fixed_prefix_candidate_counts.size());
    CHECK_EQ(input_params.embedding.request_ids.size(),
             onerec_params.fixed_prefix_result_widths.size());
    CHECK_EQ(
        candidate_offset,
        std::accumulate(onerec_params.fixed_prefix_candidate_counts.begin(),
                        onerec_params.fixed_prefix_candidate_counts.end(),
                        0));
    LOG(INFO) << "FIXED_PREFIX_BATCH builder batch_id="
              << input_params.meta.batch_id
              << " groups=" << sequence_groups_.size()
              << " sequences=" << num_sequences
              << " request_ids=" << input_params.embedding.request_ids
              << " candidate_offsets="
              << onerec_params.fixed_prefix_candidate_offsets
              << " candidate_counts="
              << onerec_params.fixed_prefix_candidate_counts
              << " result_widths=" << onerec_params.fixed_prefix_result_widths
              << " prefix_count=" << candidate_offset;

    LOG(INFO) << "FIXED_PREFIX_BATCH builder_forward_input batch_id="
              << input_params.meta.batch_id
              << " request_count=" << input_params.embedding.request_ids.size()
              << " encoder_seq_lens=" << onerec_params.encoder_seq_lens
              << " decoder_context_shape="
              << onerec_params.decoder_context_embedding.sizes();
  }
  return input;
}

}  // namespace xllm
