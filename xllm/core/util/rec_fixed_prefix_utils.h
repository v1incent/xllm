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

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace xllm::rec {

struct FixedPrefixCandidate {
  int32_t sid1 = 0;
  int32_t sid2 = 0;
  float logp1 = std::numeric_limits<float>::quiet_NaN();
  float logp2 = std::numeric_limits<float>::quiet_NaN();
  size_t original_index = 0;
};

struct FixedPrefixTopCandidate {
  int32_t sid1 = 0;
  int32_t sid2 = 0;
  int32_t sid3 = 0;
  float logp1 = 0.0f;
  float logp2 = 0.0f;
  float logp3 = 0.0f;
  float total_logscore = 0.0f;
  size_t original_prefix_index = 0;
  size_t sid3_rank = 0;
};

struct FixedPrefixSelectionInput {
  std::vector<FixedPrefixCandidate> prefixes;
  std::vector<std::vector<int32_t>> sid3_tokens;
  std::vector<std::vector<float>> sid3_logprobs;
};

using PrefixValidityPredicate = std::function<bool(int32_t sid1, int32_t sid2)>;

bool validate_fixed_prefix_candidates(
    const std::vector<FixedPrefixCandidate>& candidates,
    int32_t vocab_size,
    std::string* error_message = nullptr);

std::vector<FixedPrefixCandidate> stable_deduplicate_fixed_prefix_candidates(
    const std::vector<FixedPrefixCandidate>& candidates,
    size_t* duplicate_score_conflicts = nullptr);

std::vector<FixedPrefixCandidate> filter_fixed_prefix_candidates(
    const std::vector<FixedPrefixCandidate>& candidates,
    const PrefixValidityPredicate& is_valid_prefix);

bool select_global_fixed_prefix_top_candidates(
    const FixedPrefixSelectionInput& input,
    size_t result_width,
    std::vector<FixedPrefixTopCandidate>* output,
    std::string* error_message = nullptr);

}  // namespace xllm::rec
