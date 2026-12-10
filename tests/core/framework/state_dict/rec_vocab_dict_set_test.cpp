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

#include "core/framework/state_dict/rec_vocab_dict_set.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/framework/config/rec_config.h"
#include "core/framework/tokenizer/rec_tokenizer.h"
#include "core/util/rec_fixed_prefix_utils.h"

namespace xllm {
namespace {

class RecVocabDictSetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto& config = RecConfig::get_instance();
    config.enable_constrained_decoding(true);
    config.enable_extended_item_info(false);
    config.each_conversion_threshold(0);
    root_ = std::filesystem::path(::testing::TempDir()) /
            (std::string("rec_vocab_dict_set_") +
             ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
    std::ofstream(root_ / "config.json") << R"({"vocab_size":16})";
    std::ofstream(root_ / "tokenizer_config.json")
        << R"({"vocab_file":"a.bin"})";
    write_dictionary("a.bin", {{100, {1, 2, 3}}, {200, {1, 2, 4}}});
    write_dictionary("b.bin", {{100, {7, 8, 9}}, {300, {1, 2, 3}}});
  }

  void TearDown() override {
    std::filesystem::remove_all(root_);
    auto& config = RecConfig::get_instance();
    config.enable_constrained_decoding(old_decoding_);
    config.enable_extended_item_info(old_extended_);
    config.each_conversion_threshold(old_threshold_);
  }

  std::filesystem::path write_dictionary(
      const std::string& filename,
      const std::vector<std::pair<int64_t, RecTokenTriple>>& records) {
    const std::filesystem::path path = root_ / filename;
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    for (const auto& record : records) {
      output.write(reinterpret_cast<const char*>(&record.first),
                   sizeof(record.first));
      output.write(reinterpret_cast<const char*>(record.second.data()),
                   REC_TOKEN_SIZE * sizeof(int32_t));
    }
    return path;
  }

  std::shared_ptr<const RecVocabDictSet> load(
      const std::string& paths = "") const {
    return RecVocabDictSet::load(root_.string(), paths);
  }

  std::filesystem::path root_;

 private:
  const bool old_decoding_ =
      RecConfig::get_instance().enable_constrained_decoding();
  const bool old_extended_ =
      RecConfig::get_instance().enable_extended_item_info();
  const int32_t old_threshold_ =
      RecConfig::get_instance().each_conversion_threshold();
};

TEST_F(RecVocabDictSetTest, DefaultsFollowConfigurationOrderNotMapOrder) {
  const auto dictionaries = load(" b.bin, a.bin ");
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_EQ(dictionaries->entries().size(), 2);
  EXPECT_EQ(dictionaries->default_id(), "b.bin");
  EXPECT_EQ(dictionaries->get(""), dictionaries->get("b.bin"));
  EXPECT_EQ(dictionaries->get("default"), dictionaries->get("b.bin"));
  EXPECT_EQ(dictionaries->resolve_id("default"), "b.bin");
  EXPECT_EQ(dictionaries->get("unknown.bin"), nullptr);
}

TEST_F(RecVocabDictSetTest, SingleFileAndEmptyConfigurationRemainSupported) {
  for (const std::string& paths : {"a.bin", "", " \t\n"}) {
    const auto dictionaries = load(paths);
    ASSERT_NE(dictionaries, nullptr);
    EXPECT_EQ(dictionaries->entries().size(), 1);
    EXPECT_EQ(dictionaries->default_id(), "a.bin");
    EXPECT_EQ(dictionaries->get("default"), dictionaries->default_dictionary());
  }
}

TEST_F(RecVocabDictSetTest, PreloadedVocabularyBecomesASingleEntrySet) {
  const auto loaded = load("a.bin");
  ASSERT_NE(loaded, nullptr);
  const auto vocabulary = loaded->default_dictionary();
  std::filesystem::remove(root_ / "a.bin");
  const auto dictionaries = RecVocabDictSet::from_vocab_dict(vocabulary);
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_EQ(dictionaries->entries().size(), 1);
  EXPECT_EQ(dictionaries->default_id(), "default");
  EXPECT_EQ(dictionaries->default_dictionary(), vocabulary);
  EXPECT_EQ(dictionaries->get(""), vocabulary);
  EXPECT_EQ(dictionaries->get("default"), vocabulary);
  EXPECT_EQ(dictionaries->get("unknown.bin"), nullptr);
}

TEST_F(RecVocabDictSetTest, MissingVocabularyDoesNotCreateAnEmptySet) {
  EXPECT_EQ(RecVocabDictSet::from_vocab_dict(nullptr), nullptr);
}

TEST_F(RecVocabDictSetTest, ExplicitPathsIgnoreManifestAndTokenizerBase) {
  std::ofstream(root_ / "rec_dictionaries.json") << "invalid JSON";
  std::ofstream(root_ / "tokenizer_config.json")
      << R"({"vocab_file":"missing-base.bin"})";
  const auto dictionaries = load("a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_EQ(dictionaries->entries().size(), 2);
}

TEST_F(RecVocabDictSetTest,
       SupportsRelativeAndAbsolutePathsLongerThan128Bytes) {
  const std::string directory(140, 'x');
  const std::filesystem::path path =
      write_dictionary(directory + "/c.bin", {{400, {5, 6, 7}}});
  const std::string paths = "a.bin, " + path.string();
  ASSERT_GT(paths.size(), 128);
  const auto dictionaries = load(paths);
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_NE(dictionaries->get("c.bin"), nullptr);
}

TEST_F(RecVocabDictSetTest, RejectsEmptyListEntries) {
  for (const std::string& paths :
       {"a.bin,", ",a.bin", "a.bin,,b.bin", "a.bin, \t,b.bin"}) {
    EXPECT_EQ(load(paths), nullptr) << paths;
  }
}

TEST_F(RecVocabDictSetTest, RejectsDuplicatePathsAndBasenames) {
  EXPECT_EQ(load("a.bin,a.bin"), nullptr);
  EXPECT_EQ(load("a.bin,./a.bin"), nullptr);
  write_dictionary("other/a.bin", {{400, {5, 6, 7}}});
  EXPECT_EQ(load("a.bin,other/a.bin"), nullptr);
  std::filesystem::create_symlink(root_ / "a.bin", root_ / "alias.bin");
  EXPECT_EQ(load("a.bin,alias.bin"), nullptr);
}

TEST_F(RecVocabDictSetTest, RejectsReservedOrUnrepresentableDictionaryIds) {
  write_dictionary("default", {{400, {5, 6, 7}}});
  EXPECT_EQ(load("default"), nullptr);
  const std::string filename = std::string(124, 'x') + ".bin";
  write_dictionary(filename, {{400, {5, 6, 7}}});
  EXPECT_EQ(load(filename), nullptr);
}

TEST_F(RecVocabDictSetTest, FallbackVocabFileIsNotParsedAsAList) {
  write_dictionary("a.bin,b.bin", {{400, {5, 6, 7}}});
  std::ofstream(root_ / "tokenizer_config.json")
      << R"({"vocab_file":"a.bin,b.bin"})";
  const auto dictionaries = load();
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_EQ(dictionaries->entries().size(), 1);
  EXPECT_EQ(dictionaries->default_id(), "a.bin,b.bin");
}

TEST_F(RecVocabDictSetTest, KeepsItemAndSidMappingsIndependent) {
  const auto dictionaries = load("a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  const auto first = dictionaries->get("default");
  const auto second = dictionaries->get("b.bin");
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(dictionaries->resolve_id("default"), "a.bin");
  EXPECT_EQ(dictionaries->resolve_id("b.bin"), "b.bin");
  EXPECT_EQ(dictionaries->get("unknown.bin"), nullptr);
  std::vector<int32_t> tokens;
  ASSERT_TRUE(second->get_tokens_by_item(100, &tokens));
  EXPECT_EQ(tokens, (std::vector<int32_t>{7, 8, 9}));
  tokens.clear();
  EXPECT_FALSE(second->get_tokens_by_item(200, &tokens));
  const RecTokenTriple sid{1, 2, 3};
  std::vector<int64_t> first_items;
  std::vector<int64_t> second_items;
  ASSERT_TRUE(first->get_items_by_tokens(sid, &first_items));
  ASSERT_TRUE(second->get_items_by_tokens(sid, &second_items));
  EXPECT_EQ(first_items, (std::vector<int64_t>{100}));
  EXPECT_EQ(second_items, (std::vector<int64_t>{300}));
}

TEST_F(RecVocabDictSetTest, FixedPrefixesUseTheSelectedDictionary) {
  const auto dictionaries = load("a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  const auto selected = dictionaries->get("b.bin");
  ASSERT_NE(selected, nullptr);
  const std::vector<rec::FixedPrefixCandidate> candidates{
      {7, 8}, {1, 2}, {5, 6}, {7, 8}};
  const auto unique =
      rec::stable_deduplicate_fixed_prefix_candidates(candidates);
  const auto filtered = rec::filter_fixed_prefix_candidates(
      unique, [&selected](int32_t sid1, int32_t sid2) {
        const int32_t prefix[] = {sid1, sid2};
        return !selected
                    ->get_next_tokens_by_prefix_tokens(
                        Slice<int32_t>(prefix, 2))
                    .empty();
      });
  ASSERT_EQ(filtered.size(), 2);
  EXPECT_EQ(filtered.front().sid1, 7);
  EXPECT_EQ(filtered.back().sid1, 1);
  EXPECT_EQ(dictionaries->get("a.bin")->first_token_count(), 1);
  const std::vector<int32_t> missing_prefix{5, 6};
  EXPECT_TRUE(
      selected->get_next_tokens_by_prefix_tokens(Slice<int32_t>(missing_prefix))
          .empty());
}

TEST_F(RecVocabDictSetTest, SharedTokenizerSurvivesSetRelease) {
  auto dictionaries = load("a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  const auto tokenizer = std::make_shared<const RecTokenizer>(
      root_.string(), TokenizerArgs{}, dictionaries->get("b.bin"));
  const auto beam_tokenizer = tokenizer;
  EXPECT_EQ(beam_tokenizer, tokenizer);
  EXPECT_EQ(tokenizer->vocab_dict(), dictionaries->get("b.bin"));
  dictionaries.reset();
  const RecTokenTriple tokens{1, 2, 3};
  std::vector<int64_t> items;
  ASSERT_TRUE(
      beam_tokenizer->decode(Slice<int32_t>(tokens.data(), tokens.size()),
                             /*skip_special_tokens=*/true,
                             &items));
  EXPECT_EQ(items, (std::vector<int64_t>{300}));
}

TEST_F(RecVocabDictSetTest, ConcurrentSharedTokenizersKeepMappingsIndependent) {
  const auto dictionaries = load("a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  const auto first = std::make_shared<const RecTokenizer>(
      root_.string(), TokenizerArgs{}, dictionaries->get("a.bin"));
  const auto second = std::make_shared<const RecTokenizer>(
      root_.string(), TokenizerArgs{}, dictionaries->get("b.bin"));
  std::vector<std::future<std::vector<int64_t>>> results;
  results.reserve(8);
  for (int32_t index = 0; index < 8; ++index) {
    const auto selected = index % 2 == 0 ? first : second;
    results.emplace_back(std::async(std::launch::async, [selected] {
      const RecTokenTriple tokens{1, 2, 3};
      std::vector<int64_t> items;
      selected->decode(Slice<int32_t>(tokens.data(), tokens.size()),
                       /*skip_special_tokens=*/true,
                       &items);
      return items;
    }));
  }
  for (size_t index = 0; index < results.size(); ++index) {
    const std::vector<int64_t> expected =
        index % 2 == 0 ? std::vector<int64_t>{100} : std::vector<int64_t>{300};
    EXPECT_EQ(results[index].get(), expected);
  }
}

TEST_F(RecVocabDictSetTest, SelectedTokenizerDoesNotFallbackForUnknownSid) {
  const auto dictionaries = load("a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  const RecTokenizer tokenizer(
      root_.string(), TokenizerArgs{}, dictionaries->get("b.bin"));
  const RecTokenTriple tokens{1, 2, 4};
  std::vector<int64_t> items;
  EXPECT_FALSE(tokenizer.decode(Slice<int32_t>(tokens.data(), tokens.size()),
                                /*skip_special_tokens=*/true,
                                &items));
  EXPECT_TRUE(items.empty());
}

TEST_F(RecVocabDictSetTest, FixedPrefixSid3UsesTheSelectedDictionary) {
  write_dictionary("b.bin", {{300, {1, 2, 9}}, {400, {7, 8, 10}}});
  const auto dictionaries = load("a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  const int32_t prefix[] = {1, 2};
  const int32_t other_prefix[] = {7, 8};
  for (const std::string& dict_id :
       {"b.bin", "a.bin", "b.bin", "default", ""}) {
    const auto vocab_dict = dictionaries->get(dict_id);
    ASSERT_NE(vocab_dict, nullptr) << dict_id;
    const auto& next_tokens =
        vocab_dict->get_next_tokens_by_prefix_tokens(Slice<int32_t>(prefix, 2));
    std::vector<int32_t> sid3_tokens(next_tokens.begin(), next_tokens.end());
    std::sort(sid3_tokens.begin(), sid3_tokens.end());
    const std::vector<int32_t> expected = dict_id == "b.bin"
                                              ? std::vector<int32_t>{9}
                                              : std::vector<int32_t>{3, 4};
    EXPECT_EQ(sid3_tokens, expected) << dict_id;
    EXPECT_EQ(
        vocab_dict
            ->get_next_tokens_by_prefix_tokens(Slice<int32_t>(other_prefix, 2))
            .empty(),
        dict_id != "b.bin")
        << dict_id;

    rec::FixedPrefixSelectionInput selection;
    selection.prefixes = {{1, 2}};
    selection.sid3_tokens = {sid3_tokens};
    selection.sid3_logprobs = {std::vector<float>(sid3_tokens.size(), -1.0F)};
    std::vector<rec::FixedPrefixTopCandidate> output;
    ASSERT_TRUE(rec::select_global_fixed_prefix_top_candidates(
        selection, /*result_width=*/1, &output));
    ASSERT_EQ(output.size(), 1);
    EXPECT_EQ(output.front().sid3, expected.front()) << dict_id;
  }
}

TEST_F(RecVocabDictSetTest, RejectsBadFilesAndInternalMappingConflicts) {
  write_dictionary("conflict.bin", {{400, {5, 6, 7}}, {400, {7, 8, 9}}});
  write_dictionary("out-of-range.bin", {{400, {16, 6, 7}}});
  write_dictionary("empty.bin", {});
  std::ofstream(root_ / "truncated.bin") << "bad";
  for (const std::string& file : {"missing.bin",
                                  "conflict.bin",
                                  "out-of-range.bin",
                                  "empty.bin",
                                  "truncated.bin"}) {
    EXPECT_EQ(load("a.bin," + file), nullptr) << file;
  }
}

TEST_F(RecVocabDictSetTest, LoadsMoreThanTheFormerDictionaryCountLimit) {
  constexpr int32_t kDictionaryCount = 65;
  std::string paths = "a.bin";
  for (int32_t index = 1; index < kDictionaryCount; ++index) {
    const std::string filename = std::to_string(index) + ".bin";
    write_dictionary(filename, {{100, {1, 2, 3}}});
    paths.append(",").append(filename);
  }
  const auto dictionaries = load(paths);
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_EQ(dictionaries->entries().size(),
            static_cast<size_t>(kDictionaryCount));
  EXPECT_EQ(dictionaries->default_id(), "a.bin");
}

TEST_F(RecVocabDictSetTest, IdenticalContentsLoadAsIndependentDictionaries) {
  std::filesystem::copy_file(root_ / "a.bin", root_ / "copy.bin");
  const auto dictionaries = load("a.bin,copy.bin");
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_NE(dictionaries->get("a.bin"), dictionaries->get("copy.bin"));
  EXPECT_EQ(dictionaries->entries().size(), 2);
  std::vector<int32_t> original_tokens;
  std::vector<int32_t> copied_tokens;
  ASSERT_TRUE(
      dictionaries->get("a.bin")->get_tokens_by_item(100, &original_tokens));
  ASSERT_TRUE(
      dictionaries->get("copy.bin")->get_tokens_by_item(100, &copied_tokens));
  EXPECT_EQ(original_tokens, (std::vector<int32_t>{1, 2, 3}));
  EXPECT_EQ(copied_tokens, original_tokens);
}

TEST_F(RecVocabDictSetTest, ConcurrentLoadsCreateIndependentDictionaries) {
  const auto first = load("a.bin,b.bin");
  ASSERT_NE(first, nullptr);
  std::vector<std::future<std::shared_ptr<const RecVocabDictSet>>> results;
  results.reserve(8);
  for (int32_t index = 0; index < 8; ++index) {
    results.emplace_back(std::async(std::launch::async,
                                    [this]() { return load("a.bin,b.bin"); }));
  }
  for (auto& result : results) {
    const auto dictionaries = result.get();
    ASSERT_NE(dictionaries, nullptr);
    EXPECT_NE(dictionaries->get("b.bin"), first->get("b.bin"));
    EXPECT_EQ(dictionaries->entries().size(), 2);
    EXPECT_EQ(dictionaries->default_id(), "a.bin");
    std::vector<int32_t> tokens;
    ASSERT_TRUE(dictionaries->get("b.bin")->get_tokens_by_item(100, &tokens));
    EXPECT_EQ(tokens, (std::vector<int32_t>{7, 8, 9}));
  }
}

TEST_F(RecVocabDictSetTest, ReloadDoesNotModifyAnExistingDictionarySet) {
  const auto old_set = load("a.bin");
  ASSERT_NE(old_set, nullptr);
  write_dictionary("a.bin", {{900, {1, 2, 3}}});
  const auto new_set = load("a.bin");
  ASSERT_NE(new_set, nullptr);
  std::vector<int64_t> old_items;
  std::vector<int64_t> new_items;
  ASSERT_TRUE(old_set->get("")->get_items_by_tokens({1, 2, 3}, &old_items));
  ASSERT_TRUE(new_set->get("")->get_items_by_tokens({1, 2, 3}, &new_items));
  EXPECT_EQ(old_items, (std::vector<int64_t>{100}));
  EXPECT_EQ(new_items, (std::vector<int64_t>{900}));
}

}  // namespace
}  // namespace xllm
