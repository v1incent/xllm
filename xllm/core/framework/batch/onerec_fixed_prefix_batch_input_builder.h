/* Copyright 2025-2026 The xLLM Authors. */
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "core/framework/batch/onerec_xattention_batch_input_builder.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/request/sequences_group.h"

namespace xllm {

class OneRecFixedPrefixBatchInputBuilder final
    : public OneRecXAttentionBatchInputBuilder {
 public:
  explicit OneRecFixedPrefixBatchInputBuilder(
      const std::vector<SequencesGroup*>& sequence_groups,
      const std::vector<uint32_t>& allowed_max_tokens,
      const std::vector<torch::Tensor>& input_embeddings_vec,
      const std::vector<MMData>& mm_data_vec,
      std::vector<BlockTransferInfo>* swap_block_transfer_infos,
      const uint64_t batch_id,
      const ModelArgs* args,
      BatchForwardType batch_forward_type,
      MPMCThreadPool* thread_pool,
      OneRecBatchInputBuilderCache* perf_cache);

  ForwardInput build_rec_forward_input(
      uint32_t num_decoding_tokens,
      uint32_t min_decoding_batch_size) override;

 private:
  const std::vector<SequencesGroup*>& sequence_groups_;
};

}  // namespace xllm
