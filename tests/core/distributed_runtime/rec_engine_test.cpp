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

#include "core/distributed_runtime/rec_engine.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>

#include "core/distributed_runtime/rec_master.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/rec_config.h"
#include "core/framework/model_loader.h"
#include "core/framework/state_dict/rec_vocab_dict_set.h"

namespace xllm {
namespace {

static_assert(std::is_constructible_v<RecMaster,
                                      const Options&,
                                      std::shared_ptr<const RecVocabDictSet>>);
static_assert(!std::is_constructible_v<RecMaster,
                                       const Options&,
                                       std::shared_ptr<const RecVocabDict>>);

class RecEngineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ModelConfig::get_instance().backend("rec");
    RecConfig::get_instance()
        .enable_constrained_decoding(true)
        .enable_extended_item_info(false)
        .constrained_decoding_filter_path("a.bin,b.bin");
    root_ = std::filesystem::path(::testing::TempDir()) /
            (std::string("rec_engine_") +
             ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
    std::ofstream(root_ / "config.json")
        << R"({"model_type":"onerec","vocab_size":16,"torch_dtype":"float32"})";
    std::ofstream(root_ / "tokenizer_config.json")
        << R"({"vocab_file":"a.bin"})";
    std::ofstream weights(root_ / "model.safetensors", std::ios::binary);
    const uint64_t header_size = 2;
    weights.write(reinterpret_cast<const char*>(&header_size),
                  sizeof(header_size));
    weights << "{}";
    write_dictionary("a.bin", {1, 2, 3});
    write_dictionary("b.bin", {7, 8, 9});

    // Validation must fail before creating Workers or touching device hardware.
    options_.model_path(root_.string())
        .devices({torch::Device(torch::kCUDA, 0)})
        .enable_schedule_overlap(false)
        .enable_disagg_pd(false)
        .nnodes(1);
  }

  void TearDown() override {
    std::filesystem::remove_all(root_);
    ModelConfig::get_instance().backend(old_backend_);
    RecConfig::get_instance()
        .enable_constrained_decoding(old_decoding_)
        .enable_extended_item_info(old_extended_)
        .constrained_decoding_filter_path(old_paths_);
  }

  void write_dictionary(const std::string& filename,
                        const RecTokenTriple& tokens) {
    std::ofstream output(root_ / filename, std::ios::binary);
    const int64_t item_id = 100;
    output.write(reinterpret_cast<const char*>(&item_id), sizeof(item_id));
    output.write(reinterpret_cast<const char*>(tokens.data()),
                 REC_TOKEN_SIZE * sizeof(int32_t));
  }

  std::filesystem::path root_;
  runtime::Options options_;

 private:
  const std::string old_backend_ = ModelConfig::get_instance().backend();
  const bool old_decoding_ =
      RecConfig::get_instance().enable_constrained_decoding();
  const bool old_extended_ =
      RecConfig::get_instance().enable_extended_item_info();
  const std::string old_paths_ =
      RecConfig::get_instance().constrained_decoding_filter_path();
};

TEST_F(RecEngineTest, LoaderFailureTerminatesBeforeCreatingWorkers) {
  std::ofstream(root_ / "config.json") << "{";
  EXPECT_DEATH(
      {
        RecEngine engine(options_);
        engine.init();
      },
      "Failed to load model args");
}

TEST_F(RecEngineTest, StoresTheFullVocabularySetThroughTheOnlySetter) {
  const auto dictionaries =
      RecVocabDictSet::load(root_.string(), "b.bin,a.bin");
  ASSERT_NE(dictionaries, nullptr);
  RecEngine engine(options_);
  engine.set_rec_vocab_dict_set(dictionaries);
  ASSERT_EQ(engine.rec_vocab_dict_set(), dictionaries);
  EXPECT_EQ(engine.rec_vocab_dict_set()->default_id(), "b.bin");
  EXPECT_EQ(engine.rec_vocab_dict_set()->default_dictionary(),
            dictionaries->get("b.bin"));
  engine.set_rec_vocab_dict_set(nullptr);
  EXPECT_EQ(engine.rec_vocab_dict_set(), nullptr);
  EXPECT_NE(dictionaries->default_dictionary(), nullptr);
}

TEST_F(RecEngineTest, StoresSingleVocabularyAsAOneEntrySet) {
  const auto dictionaries = RecVocabDictSet::load(root_.string(), "a.bin");
  ASSERT_NE(dictionaries, nullptr);
  RecEngine engine(options_);
  engine.set_rec_vocab_dict_set(dictionaries);
  ASSERT_EQ(engine.rec_vocab_dict_set(), dictionaries);
  EXPECT_EQ(engine.rec_vocab_dict_set()->entries().size(), 1);
  EXPECT_EQ(engine.rec_vocab_dict_set()->get("default"),
            dictionaries->default_dictionary());
}

TEST_F(RecEngineTest, TokenizerCacheIsEmptyBeforeInitialization) {
  RecEngine engine(options_);
  EXPECT_EQ(engine.tokenizer(), nullptr);
  EXPECT_EQ(engine.rec_tokenizer("default"), nullptr);
  const auto dictionaries =
      RecVocabDictSet::load(root_.string(), "a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  engine.set_rec_vocab_dict_set(dictionaries);
  EXPECT_EQ(engine.tokenizer(), nullptr);
  for (const std::string& dict_id : {"", "default", "b.bin", "unknown.bin"}) {
    EXPECT_EQ(engine.rec_tokenizer(dict_id), nullptr) << dict_id;
  }
}

TEST_F(RecEngineTest, MissingDictionaryTerminatesBeforeCreatingWorkers) {
  std::filesystem::remove(root_ / "b.bin");
  EXPECT_DEATH(
      {
        RecEngine engine(options_);
        engine.init();
      },
      "Failed to load rec content");
}

TEST_F(RecEngineTest, EmptyDictionaryPathTerminatesBeforeCreatingWorkers) {
  RecConfig::get_instance().constrained_decoding_filter_path("a.bin,,b.bin");
  EXPECT_DEATH(
      {
        RecEngine engine(options_);
        engine.init();
      },
      "Failed to load rec content");
}

TEST_F(RecEngineTest,
       RejectsMultiDictionaryScheduleOverlapBeforeCreatingWorkers) {
  ASSERT_NE(ModelLoader::create(root_.string()), nullptr);
  options_.enable_schedule_overlap(true);
  RecEngine engine(options_);
  EXPECT_FALSE(engine.init());
}

TEST_F(RecEngineTest,
       RejectsMultiDictionaryDisaggregationBeforeCreatingWorkers) {
  ASSERT_NE(ModelLoader::create(root_.string()), nullptr);
  options_.enable_disagg_pd(true);
  RecEngine engine(options_);
  EXPECT_FALSE(engine.init());
}

TEST_F(RecEngineTest,
       RejectsMultiDictionaryMultipleNodesBeforeCreatingWorkers) {
  ASSERT_NE(ModelLoader::create(root_.string()), nullptr);
  options_.nnodes(2);
  RecEngine engine(options_);
  EXPECT_FALSE(engine.init());
}

TEST_F(RecEngineTest, RejectsInjectedMultiDictionarySetWithoutConstraints) {
  const auto dictionaries =
      RecVocabDictSet::load(root_.string(), "a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  std::filesystem::remove(root_ / "a.bin");
  std::filesystem::remove(root_ / "b.bin");
  RecConfig::get_instance()
      .enable_constrained_decoding(false)
      .constrained_decoding_filter_path("");
  ASSERT_NE(ModelLoader::create(root_.string(), dictionaries), nullptr);
  RecEngine engine(options_);
  engine.set_rec_vocab_dict_set(dictionaries);
  EXPECT_FALSE(engine.init());
}

TEST_F(RecEngineTest, RejectsInjectedMultiDictionarySetForNonOneRecModel) {
  const auto dictionaries =
      RecVocabDictSet::load(root_.string(), "a.bin,b.bin");
  ASSERT_NE(dictionaries, nullptr);
  std::ofstream(root_ / "config.json")
      << R"({"model_type":"qwen2","vocab_size":16,"torch_dtype":"float32"})";
  ASSERT_NE(ModelLoader::create(root_.string(), dictionaries), nullptr);
  RecEngine engine(options_);
  engine.set_rec_vocab_dict_set(dictionaries);
  EXPECT_FALSE(engine.init());
}

}  // namespace
}  // namespace xllm
