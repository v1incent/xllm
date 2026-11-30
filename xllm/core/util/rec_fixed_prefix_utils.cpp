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

#include "core/util/rec_fixed_prefix_utils.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace xllm::rec {
namespace {

void set_error(std::string* error_message, std::string message) {
  if (error_message != nullptr) {
    *error_message = std::move(message);
  }
}

uint64_t prefix_key(int32_t sid1, int32_t sid2) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(sid1)) << 32) |
         static_cast<uint32_t>(sid2);
}

bool is_better_candidate(const FixedPrefixTopCandidate& lhs,
                         const FixedPrefixTopCandidate& rhs) {
  if (lhs.total_logscore != rhs.total_logscore) {
    return lhs.total_logscore > rhs.total_logscore;
  }
  if (lhs.original_prefix_index != rhs.original_prefix_index) {
    return lhs.original_prefix_index < rhs.original_prefix_index;
  }
  if (lhs.sid3_rank != rhs.sid3_rank) {
    return lhs.sid3_rank < rhs.sid3_rank;
  }
  return lhs.sid3 < rhs.sid3;
}

}  // namespace

bool validate_fixed_prefix_candidates(
    const std::vector<FixedPrefixCandidate>& candidates,
    int32_t vocab_size,
    std::string* error_message) {
  if (candidates.empty()) {
    set_error(error_message, "fixed-prefix candidates must not be empty");
    return false;
  }

  for (const auto& candidate : candidates) {
    if (candidate.sid1 < 0 || candidate.sid1 >= vocab_size ||
        candidate.sid2 < 0 || candidate.sid2 >= vocab_size) {
      set_error(error_message, "fixed-prefix SID is outside vocabulary");
      return false;
    }
  }
  return true;
}

std::vector<FixedPrefixCandidate> stable_deduplicate_fixed_prefix_candidates(
    const std::vector<FixedPrefixCandidate>& candidates,
    size_t* duplicate_score_conflicts) {
  if (duplicate_score_conflicts != nullptr) {
    *duplicate_score_conflicts = 0;
  }

  std::vector<FixedPrefixCandidate> result;
  result.reserve(candidates.size());
  std::unordered_map<uint64_t, size_t> index_by_prefix;
  index_by_prefix.reserve(candidates.size());

  for (const auto& candidate : candidates) {
    const uint64_t key = prefix_key(candidate.sid1, candidate.sid2);
    auto [iter, inserted] = index_by_prefix.emplace(key, result.size());
    if (inserted) {
      result.emplace_back(candidate);
      continue;
    }

    if (duplicate_score_conflicts != nullptr) {
      ++(*duplicate_score_conflicts);
    }
  }
  return result;
}

std::vector<FixedPrefixCandidate> filter_fixed_prefix_candidates(
    const std::vector<FixedPrefixCandidate>& candidates,
    const PrefixValidityPredicate& is_valid_prefix) {
  std::vector<FixedPrefixCandidate> result;
  if (!is_valid_prefix) {
    return result;
  }
  result.reserve(candidates.size());
  for (const auto& candidate : candidates) {
    if (is_valid_prefix(candidate.sid1, candidate.sid2)) {
      result.emplace_back(candidate);
    }
  }
  return result;
}

bool select_global_fixed_prefix_top_candidates(
    const FixedPrefixSelectionInput& input,
    size_t result_width,
    std::vector<FixedPrefixTopCandidate>* output,
    std::string* error_message) {
  if (output == nullptr) {
    set_error(error_message, "global top candidate output is null");
    return false;
  }
  output->clear();
  if (result_width == 0) {
    set_error(error_message, "result width must be positive");
    return false;
  }
  if (input.sid3_tokens.size() != input.prefixes.size() ||
      input.sid3_logprobs.size() != input.prefixes.size()) {
    set_error(error_message, "SID3 rows must match prefix count");
    return false;
  }
  size_t candidate_count = 0;
  for (size_t row = 0; row < input.prefixes.size(); ++row) {
    if (input.sid3_tokens[row].size() != input.sid3_logprobs[row].size()) {
      set_error(error_message, "SID3 token and score counts must match");
      return false;
    }
    candidate_count += input.sid3_tokens[row].size();
  }

  std::vector<FixedPrefixTopCandidate> candidates;
  candidates.reserve(candidate_count);
  for (size_t row = 0; row < input.prefixes.size(); ++row) {
    const auto& prefix = input.prefixes[row];
    const float prefix_score = prefix.logp1 + prefix.logp2;
    for (size_t rank = 0; rank < input.sid3_tokens[row].size(); ++rank) {
      const float logp3 = input.sid3_logprobs[row][rank];
      if (std::isnan(prefix_score + logp3)) {
        set_error(error_message, "fixed-prefix score must not be NaN");
        return false;
      }
      candidates.push_back(FixedPrefixTopCandidate{
          .sid1 = prefix.sid1,
          .sid2 = prefix.sid2,
          .sid3 = input.sid3_tokens[row][rank],
          .logp1 = prefix.logp1,
          .logp2 = prefix.logp2,
          .logp3 = logp3,
          .total_logscore = prefix_score + logp3,
          .original_prefix_index = prefix.original_index,
          .sid3_rank = rank,
      });
    }
  }

  std::stable_sort(candidates.begin(), candidates.end(), is_better_candidate);
  if (candidates.size() > result_width) {
    candidates.resize(result_width);
  }
  *output = std::move(candidates);
  return true;
}

}  // namespace xllm::rec
