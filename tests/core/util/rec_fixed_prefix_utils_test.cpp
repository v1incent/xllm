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

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace xllm::rec {
namespace {

FixedPrefixCandidate candidate(int32_t sid1,
                               int32_t sid2,
                               float logp1,
                               float logp2,
                               size_t original_index) {
  return FixedPrefixCandidate{
      .sid1 = sid1,
      .sid2 = sid2,
      .logp1 = logp1,
      .logp2 = logp2,
      .original_index = original_index,
  };
}

TEST(RecFixedPrefixUtilsTest, ValidatesCandidateRangeAndNonEmptyInput) {
  std::string error;
  EXPECT_TRUE(validate_fixed_prefix_candidates(
      {candidate(1, 2, -0.2f, -0.3f, 0)}, 10, &error));
  EXPECT_FALSE(validate_fixed_prefix_candidates({}, 10, &error));
  EXPECT_FALSE(validate_fixed_prefix_candidates(
      {candidate(-1, 2, -0.2f, -0.3f, 0)}, 10, &error));
  EXPECT_FALSE(validate_fixed_prefix_candidates(
      {candidate(1, 10, -0.2f, -0.3f, 0)}, 10, &error));
}

TEST(RecFixedPrefixUtilsTest, DeduplicatesByFirstPrefixAndKeepsStableOrder) {
  const std::vector<FixedPrefixCandidate> input = {
      candidate(1, 2, -0.4f, -0.4f, 0),
      candidate(3, 4, -0.2f, -0.3f, 1),
      candidate(1, 2, -0.1f, -0.2f, 2),
      candidate(3, 4, -0.25f, -0.25f, 3),
  };

  size_t conflicts = 0;
  const auto output =
      stable_deduplicate_fixed_prefix_candidates(input, &conflicts);

  ASSERT_EQ(output.size(), 2);
  EXPECT_EQ(output[0].sid1, 1);
  EXPECT_EQ(output[0].original_index, 0);
  EXPECT_EQ(output[1].sid1, 3);
  EXPECT_EQ(output[1].original_index, 1);
  EXPECT_EQ(conflicts, 2);
}

TEST(RecFixedPrefixUtilsTest, FiltersWithoutMisaligningCandidateScores) {
  const std::vector<FixedPrefixCandidate> input = {
      candidate(1, 2, -0.1f, -0.2f, 0),
      candidate(3, 4, -0.3f, -0.4f, 1),
      candidate(5, 6, -0.5f, -0.6f, 2),
  };

  const auto output = filter_fixed_prefix_candidates(
      input, [](int32_t sid1, int32_t) { return sid1 != 3; });

  ASSERT_EQ(output.size(), 2);
  EXPECT_EQ(output[0].original_index, 0);
  EXPECT_FLOAT_EQ(output[0].logp1, -0.1f);
  EXPECT_EQ(output[1].original_index, 2);
  EXPECT_FLOAT_EQ(output[1].logp2, -0.6f);
}

TEST(RecFixedPrefixUtilsTest, SelectsGlobalTopCandidatesAcrossPrefixes) {
  FixedPrefixSelectionInput input;
  input.prefixes = {
      candidate(10, 11, -0.1f, -0.2f, 0),
      candidate(20, 21, -0.4f, -0.5f, 1),
  };
  input.sid3_tokens = {{100, 101, 102}, {200, 201, 202}};
  input.sid3_logprobs = {{-0.8f, -0.9f, -1.0f}, {-0.1f, -0.2f, -0.3f}};

  std::vector<FixedPrefixTopCandidate> output;
  std::string error;
  ASSERT_TRUE(
      select_global_fixed_prefix_top_candidates(input, 3, &output, &error));

  ASSERT_EQ(output.size(), 3);
  EXPECT_EQ(output[0].sid3, 200);
  EXPECT_NEAR(output[0].total_logscore, -1.0f, 1.0e-6f);
  EXPECT_EQ(output[1].sid3, 100);
  EXPECT_NEAR(output[1].total_logscore, -1.1f, 1.0e-6f);
  EXPECT_EQ(output[2].sid3, 201);
  EXPECT_NEAR(output[2].total_logscore, -1.1f, 1.0e-6f);
}

TEST(RecFixedPrefixUtilsTest, UsesDeterministicTieBreaks) {
  FixedPrefixSelectionInput input;
  input.prefixes = {
      candidate(10, 11, -0.5f, -0.5f, 4),
      candidate(20, 21, -0.5f, -0.5f, 2),
  };
  input.sid3_tokens = {{100, 99}, {200, 199}};
  input.sid3_logprobs = {{-1.0f, -1.0f}, {-1.0f, -1.0f}};

  std::vector<FixedPrefixTopCandidate> output;
  ASSERT_TRUE(select_global_fixed_prefix_top_candidates(input, 4, &output));

  ASSERT_EQ(output.size(), 4);
  EXPECT_EQ(output[0].original_prefix_index, 2);
  EXPECT_EQ(output[0].sid3_rank, 0);
  EXPECT_EQ(output[1].original_prefix_index, 2);
  EXPECT_EQ(output[1].sid3_rank, 1);
  EXPECT_EQ(output[2].original_prefix_index, 4);
  EXPECT_EQ(output[2].sid3_rank, 0);
}

TEST(RecFixedPrefixUtilsTest, KeepsNegativeInfinityAsWorstValidScore) {
  FixedPrefixSelectionInput input;
  input.prefixes = {
      candidate(1, 2, -std::numeric_limits<float>::infinity(), 0.0f, 0),
      candidate(3, 4, -0.2f, -0.3f, 1),
  };
  input.sid3_tokens = {{5}, {6}};
  input.sid3_logprobs = {{-0.1f}, {-0.4f}};

  std::vector<FixedPrefixTopCandidate> output;
  ASSERT_TRUE(select_global_fixed_prefix_top_candidates(input, 2, &output));
  ASSERT_EQ(output.size(), 2);
  EXPECT_EQ(output[0].sid3, 6);
  EXPECT_EQ(output[1].sid3, 5);
  EXPECT_TRUE(std::isinf(output[1].total_logscore));
  EXPECT_LT(output[1].total_logscore, 0.0f);
}

TEST(RecFixedPrefixUtilsTest, ReturnsEmptySelectionForNoValidPrefixes) {
  FixedPrefixSelectionInput input;
  std::vector<FixedPrefixTopCandidate> output;

  ASSERT_TRUE(select_global_fixed_prefix_top_candidates(input, 128, &output));
  EXPECT_TRUE(output.empty());
}

TEST(RecFixedPrefixUtilsTest, RejectsMisalignedSid3Rows) {
  FixedPrefixSelectionInput input;
  input.prefixes = {candidate(1, 2, -0.1f, -0.2f, 0)};
  input.sid3_tokens = {{3, 4}};
  input.sid3_logprobs = {{-0.3f}};

  std::vector<FixedPrefixTopCandidate> output;
  std::string error;
  EXPECT_FALSE(
      select_global_fixed_prefix_top_candidates(input, 1, &output, &error));
  EXPECT_FALSE(error.empty());
}

TEST(RecFixedPrefixUtilsTest, RejectsMissingRowsAndNanScores) {
  FixedPrefixSelectionInput input;
  input.prefixes = {candidate(1, 2, -0.1f, -0.2f, 0)};
  std::vector<FixedPrefixTopCandidate> output;
  EXPECT_FALSE(select_global_fixed_prefix_top_candidates(input, 1, &output));
  input.sid3_tokens = {{3}};
  input.sid3_logprobs = {{std::numeric_limits<float>::quiet_NaN()}};
  EXPECT_FALSE(select_global_fixed_prefix_top_candidates(input, 1, &output));
}

void expect_sparse_matches_exhaustive(
    const std::vector<FixedPrefixCandidate>& prefixes,
    const std::vector<std::vector<int32_t>>& legal_tokens,
    const std::vector<std::vector<float>>& full_scores,
    size_t result_width) {
  FixedPrefixSelectionInput exhaustive;
  exhaustive.prefixes = prefixes;
  exhaustive.sid3_tokens.resize(prefixes.size());
  exhaustive.sid3_logprobs.resize(prefixes.size());
  FixedPrefixSelectionInput sparse = exhaustive;
  for (size_t row = 0; row < prefixes.size(); ++row) {
    for (size_t token = 0; token < full_scores[row].size(); ++token) {
      if (std::find(legal_tokens[row].begin(),
                    legal_tokens[row].end(),
                    token) != legal_tokens[row].end()) {
        exhaustive.sid3_tokens[row].push_back(static_cast<int32_t>(token));
        exhaustive.sid3_logprobs[row].push_back(full_scores[row][token]);
      }
    }
    for (const int32_t token : legal_tokens[row]) {
      if (token >= 0 && static_cast<size_t>(token) < full_scores[row].size()) {
        sparse.sid3_tokens[row].push_back(token);
      }
    }
    std::sort(sparse.sid3_tokens[row].begin(), sparse.sid3_tokens[row].end());
    for (const int32_t token : sparse.sid3_tokens[row]) {
      sparse.sid3_logprobs[row].push_back(full_scores[row][token]);
    }
  }
  std::vector<FixedPrefixTopCandidate> expected;
  std::vector<FixedPrefixTopCandidate> actual;
  ASSERT_TRUE(select_global_fixed_prefix_top_candidates(
      exhaustive, result_width, &expected));
  ASSERT_TRUE(
      select_global_fixed_prefix_top_candidates(sparse, result_width, &actual));
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(actual[i].sid1, expected[i].sid1);
    EXPECT_EQ(actual[i].sid2, expected[i].sid2);
    EXPECT_EQ(actual[i].sid3, expected[i].sid3);
    EXPECT_EQ(actual[i].original_prefix_index,
              expected[i].original_prefix_index);
    EXPECT_EQ(actual[i].sid3_rank, expected[i].sid3_rank);
    EXPECT_FLOAT_EQ(actual[i].logp1, expected[i].logp1);
    EXPECT_FLOAT_EQ(actual[i].logp2, expected[i].logp2);
    EXPECT_FLOAT_EQ(actual[i].logp3, expected[i].logp3);
    EXPECT_FLOAT_EQ(actual[i].total_logscore, expected[i].total_logscore);
  }
}

TEST(RecFixedPrefixUtilsTest,
     SparseSid3PreservesTiesAndExcludesIllegalHighScores) {
  const std::vector<FixedPrefixCandidate> prefixes = {
      candidate(10, 11, -0.5f, -0.5f, 4),
      candidate(20, 21, -0.5f, -0.5f, 2),
      candidate(30, 31, -0.5f, -0.5f, 0),
  };
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<std::vector<int32_t>> legal = {
      {5, -1, 2, 6, 19},
      {4, 1, 18},
      {-1, 6},
  };
  const std::vector<std::vector<float>> scores = {
      {0.0f, -0.1f, -2.0f, 0.0f, 0.0f, -2.0f},
      {0.0f, -2.0f, 0.0f, 0.0f, -inf, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
  };
  for (const size_t width : {1U, 3U, 128U}) {
    expect_sparse_matches_exhaustive(prefixes, legal, scores, width);
  }
}

TEST(RecFixedPrefixUtilsTest,
     SparseSid3PreservesWideAndIndependentRequestSelection) {
  const std::vector<FixedPrefixCandidate> prefixes = {
      candidate(10, 11, -0.1f, -0.2f, 0),
      candidate(10, 11, -0.3f, -0.4f, 1),
  };
  std::vector<std::vector<int32_t>> legal(2);
  std::vector<std::vector<float>> scores(2, std::vector<float>(260, 0.0f));
  for (int32_t token = 259; token >= 1; token -= 2) {
    legal[0].push_back(token);
    legal[1].push_back(token);
    scores[0][token] = -static_cast<float>(token % 7);
    scores[1][token] = -static_cast<float>(token % 11);
  }
  expect_sparse_matches_exhaustive(prefixes, legal, scores, 128);
  for (size_t row = 0; row < prefixes.size(); ++row) {
    expect_sparse_matches_exhaustive(
        {prefixes[row]}, {legal[row]}, {scores[row]}, row == 0 ? 1 : 128);
  }
}

}  // namespace
}  // namespace xllm::rec
