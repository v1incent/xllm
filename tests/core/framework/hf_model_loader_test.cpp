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

#include "hf_model_loader.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <type_traits>
#include <vector>

#include "core/framework/config/model_config.h"
#include "core/framework/config/rec_config.h"
#include "core/framework/model/rec_causal_lm.h"
#include "core/framework/state_dict/rec_vocab_dict_set.h"
#include "core/framework/tokenizer/tokenizer_factory.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/util/model_config_utils.h"
#include "models/model_registry.h"

namespace xllm {

namespace {

using ExpectedRecModelFactory =
    std::function<std::unique_ptr<RecCausalLM>(const ModelContext& context)>;

static_assert(std::is_same_v<RecModelFactory, ExpectedRecModelFactory>,
              "RecModelFactory must return std::unique_ptr<RecCausalLM>.");
static_assert(std::is_base_of_v<CausalLM, RecCausalLM>,
              "RecCausalLM must derive from CausalLM.");

class DummyRecCausalLM final : public RecCausalLM {
 public:
  explicit DummyRecCausalLM(const torch::TensorOptions& options)
      : options_(options) {}

  ModelOutput forward(const torch::Tensor& tokens,
                      const torch::Tensor& positions,
                      std::vector<KVCache>& kv_caches,
                      const ModelInputParams& parameters) override {
    UNUSED_PARAMETER(tokens);
    UNUSED_PARAMETER(positions);
    UNUSED_PARAMETER(kv_caches);
    UNUSED_PARAMETER(parameters);
    return ModelOutput();
  }

  torch::Tensor logits(const torch::Tensor& hidden_states,
                       const torch::Tensor& seleted_idxes) override {
    UNUSED_PARAMETER(hidden_states);
    UNUSED_PARAMETER(seleted_idxes);
    return torch::Tensor();
  }

  void load_model(std::unique_ptr<ModelLoader> loader) override {
    UNUSED_PARAMETER(loader);
  }

  torch::Device device() const override { return options_.device(); }

  void prepare_expert_weight(int32_t layer_id,
                             const std::vector<int32_t>& expert_ids) override {
    UNUSED_PARAMETER(layer_id);
    UNUSED_PARAMETER(expert_ids);
  }

  void update_expert_weight(int32_t layer_id) override {
    UNUSED_PARAMETER(layer_id);
  }

  const torch::TensorOptions& options() const override { return options_; }

 private:
  torch::TensorOptions options_;
};

class HFModelLoaderRecVocabSetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ModelConfig::get_instance().backend("rec");
    RecConfig::get_instance().enable_constrained_decoding(true);
    RecConfig::get_instance().enable_extended_item_info(false);
    RecConfig::get_instance().constrained_decoding_filter_path("a.bin,b.bin");
    root_ = std::filesystem::path(::testing::TempDir()) /
            (std::string("hf_rec_vocab_set_") +
             ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
    std::ofstream(root_ / "config.json")
        << R"({"model_type":"onerec","vocab_size":16,"torch_dtype":"float32"})";
    std::ofstream(root_ / "tokenizer_config.json")
        << R"({"vocab_file":"a.bin"})";
    // These tests construct loaders without loading any model weights.
    std::ofstream weights(root_ / "model.safetensors", std::ios::binary);
    const uint64_t header_size = 2;
    weights.write(reinterpret_cast<const char*>(&header_size),
                  sizeof(header_size));
    weights << "{}";
    write_dictionary("a.bin", {1, 2, 3});
    write_dictionary("b.bin", {7, 8, 9});
  }

  void TearDown() override {
    std::filesystem::remove_all(root_);
    ModelConfig::get_instance().backend(old_backend_);
    RecConfig::get_instance().enable_constrained_decoding(old_decoding_);
    RecConfig::get_instance().enable_extended_item_info(old_extended_);
    RecConfig::get_instance().constrained_decoding_filter_path(old_paths_);
  }

  void write_dictionary(const std::string& filename,
                        const RecTokenTriple& tokens) {
    std::ofstream output(root_ / filename, std::ios::binary);
    const int64_t item = 100;
    output.write(reinterpret_cast<const char*>(&item), sizeof(item));
    output.write(reinterpret_cast<const char*>(tokens.data()),
                 REC_TOKEN_SIZE * sizeof(int32_t));
  }

  std::filesystem::path root_;

 private:
  const std::string old_backend_ = ModelConfig::get_instance().backend();
  const bool old_decoding_ =
      RecConfig::get_instance().enable_constrained_decoding();
  const bool old_extended_ =
      RecConfig::get_instance().enable_extended_item_info();
  const std::string old_paths_ =
      RecConfig::get_instance().constrained_decoding_filter_path();
};

}  // namespace

TEST_F(HFModelLoaderRecVocabSetTest, ReusesTheFullSetWithoutReloadingFiles) {
  const auto dictionaries =
      RecVocabDictSet::load(root_.string(), "b.bin,a.bin");
  ASSERT_NE(dictionaries, nullptr);
  std::filesystem::remove(root_ / "a.bin");
  std::filesystem::remove(root_ / "b.bin");
  auto loader = ModelLoader::create(root_.string(), dictionaries);
  ASSERT_NE(loader, nullptr);
  ASSERT_EQ(loader->rec_vocab_dict_set(), dictionaries);
  EXPECT_EQ(loader->rec_vocab_dict(), dictionaries->get("b.bin"));
  EXPECT_EQ(loader->rec_vocab_dict_set()->entries().size(), 2);
}

TEST_F(HFModelLoaderRecVocabSetTest,
       ReusesSingleEntrySetWithoutReloadingFiles) {
  const auto dictionaries = RecVocabDictSet::load(root_.string(), "a.bin");
  ASSERT_NE(dictionaries, nullptr);
  const auto vocabulary = dictionaries->default_dictionary();
  std::filesystem::remove(root_ / "a.bin");
  auto loader = ModelLoader::create(root_.string(), dictionaries);
  ASSERT_NE(loader, nullptr);
  ASSERT_EQ(loader->rec_vocab_dict_set(), dictionaries);
  EXPECT_EQ(loader->rec_vocab_dict_set()->entries().size(), 1);
  EXPECT_EQ(loader->rec_vocab_dict_set()->default_id(), "a.bin");
  EXPECT_EQ(loader->rec_vocab_dict_set()->default_dictionary(), vocabulary);
  EXPECT_EQ(loader->rec_vocab_dict_set()->get("default"), vocabulary);
  EXPECT_EQ(loader->rec_vocab_dict(), vocabulary);
  auto tokenizer = TokenizerFactory::create_tokenizer(root_.string(),
                                                      loader->tokenizer_args(),
                                                      /*proxy=*/false,
                                                      vocabulary);
  auto* rec_tokenizer = dynamic_cast<RecTokenizer*>(tokenizer.get());
  ASSERT_NE(rec_tokenizer, nullptr);
  EXPECT_EQ(rec_tokenizer->vocab_dict(), vocabulary);
  std::vector<int32_t> tokens;
  ASSERT_TRUE(rec_tokenizer->encode(/*item_id=*/100, &tokens));
  EXPECT_EQ(tokens, (std::vector<int32_t>{1, 2, 3}));
}

TEST_F(HFModelLoaderRecVocabSetTest,
       TokenizerFactoryUsesExplicitVocabularyAndKeepsSelectionsIsolated) {
  const auto dictionaries =
      RecVocabDictSet::load(root_.string(), "b.bin,a.bin");
  ASSERT_NE(dictionaries, nullptr);
  std::filesystem::remove(root_ / "a.bin");
  std::filesystem::remove(root_ / "b.bin");
  auto loader = ModelLoader::create(root_.string(), dictionaries);
  ASSERT_NE(loader, nullptr);
  const auto default_vocabulary =
      loader->rec_vocab_dict_set()->default_dictionary();
  auto tokenizer = TokenizerFactory::create_tokenizer(root_.string(),
                                                      loader->tokenizer_args(),
                                                      /*proxy=*/false,
                                                      default_vocabulary);
  auto* rec_tokenizer = dynamic_cast<RecTokenizer*>(tokenizer.get());
  ASSERT_NE(rec_tokenizer, nullptr);
  EXPECT_EQ(rec_tokenizer->vocab_dict(), default_vocabulary);
  std::vector<int32_t> tokens;
  ASSERT_TRUE(rec_tokenizer->encode(/*item_id=*/100, &tokens));
  EXPECT_EQ(tokens, (std::vector<int32_t>{7, 8, 9}));

  const auto selected_vocabulary = loader->rec_vocab_dict_set()->get("a.bin");
  ASSERT_NE(selected_vocabulary, nullptr);
  auto selected_tokenizer =
      TokenizerFactory::create_tokenizer(root_.string(),
                                         loader->tokenizer_args(),
                                         /*proxy=*/false,
                                         selected_vocabulary);
  auto* selected_rec_tokenizer =
      dynamic_cast<RecTokenizer*>(selected_tokenizer.get());
  ASSERT_NE(selected_rec_tokenizer, nullptr);
  EXPECT_NE(selected_rec_tokenizer, rec_tokenizer);
  EXPECT_EQ(selected_rec_tokenizer->vocab_dict(), selected_vocabulary);
  tokens.clear();
  ASSERT_TRUE(selected_rec_tokenizer->encode(/*item_id=*/100, &tokens));
  EXPECT_EQ(tokens, (std::vector<int32_t>{1, 2, 3}));
  tokens.clear();
  ASSERT_TRUE(rec_tokenizer->encode(/*item_id=*/100, &tokens));
  EXPECT_EQ(tokens, (std::vector<int32_t>{7, 8, 9}));
}

TEST_F(HFModelLoaderRecVocabSetTest, SetDeterminesTheDefaultVocabulary) {
  const auto dictionaries =
      RecVocabDictSet::load(root_.string(), "b.bin,a.bin");
  ASSERT_NE(dictionaries, nullptr);
  auto loader = std::make_unique<HFModelLoader>(root_.string(), dictionaries);
  ASSERT_NE(loader, nullptr);
  EXPECT_EQ(loader->rec_vocab_dict_set(), dictionaries);
  EXPECT_EQ(loader->rec_vocab_dict(), dictionaries->get("b.bin"));
}

TEST_F(HFModelLoaderRecVocabSetTest,
       ExplicitPathsTakePrecedenceAndSupportSingleAndMultipleFiles) {
  std::ofstream(root_ / "tokenizer_config.json")
      << R"({"vocab_file":"missing.bin"})";
  for (const bool enable_decoding : {false, true}) {
    SCOPED_TRACE(enable_decoding);
    RecConfig::get_instance().enable_constrained_decoding(enable_decoding);
    for (const std::string& paths : {"a.bin", " b.bin, a.bin "}) {
      SCOPED_TRACE(paths);
      RecConfig::get_instance().constrained_decoding_filter_path(paths);
      auto loader = ModelLoader::create(root_.string());
      ASSERT_NE(loader, nullptr);
      const auto dictionaries = loader->rec_vocab_dict_set();
      ASSERT_NE(dictionaries, nullptr);
      EXPECT_EQ(dictionaries->entries().size(), paths == "a.bin" ? 1 : 2);
      EXPECT_EQ(dictionaries->default_id(),
                paths == "a.bin" ? "a.bin" : "b.bin");
      EXPECT_EQ(loader->rec_vocab_dict(), dictionaries->default_dictionary());
    }
  }
}

TEST_F(HFModelLoaderRecVocabSetTest,
       TokenizerConfigurationSupportsSingleAndMultipleFiles) {
  for (const bool enable_decoding : {false, true}) {
    SCOPED_TRACE(enable_decoding);
    RecConfig::get_instance().enable_constrained_decoding(enable_decoding);
    for (const std::string& filter_paths : {"", " \t\n"}) {
      SCOPED_TRACE(filter_paths);
      RecConfig::get_instance().constrained_decoding_filter_path(filter_paths);
      for (const std::string& paths : {"a.bin", " b.bin, a.bin "}) {
        SCOPED_TRACE(paths);
        std::ofstream(root_ / "tokenizer_config.json")
            << nlohmann::json{{"vocab_file", paths}};
        auto loader = ModelLoader::create(root_.string());
        ASSERT_NE(loader, nullptr);
        const auto dictionaries = loader->rec_vocab_dict_set();
        ASSERT_NE(dictionaries, nullptr);
        EXPECT_EQ(dictionaries->entries().size(), paths == "a.bin" ? 1 : 2);
        EXPECT_EQ(dictionaries->default_id(),
                  paths == "a.bin" ? "a.bin" : "b.bin");
        EXPECT_EQ(loader->rec_vocab_dict(), dictionaries->default_dictionary());
      }
    }
  }
}

TEST_F(HFModelLoaderRecVocabSetTest,
       SingleVocabularyWithoutConstraintsStillHasOneEntrySet) {
  RecConfig::get_instance().enable_constrained_decoding(false);
  RecConfig::get_instance().constrained_decoding_filter_path("a.bin");
  auto loader = ModelLoader::create(root_.string());
  ASSERT_NE(loader, nullptr);
  const auto dictionaries = loader->rec_vocab_dict_set();
  ASSERT_NE(dictionaries, nullptr);
  EXPECT_EQ(dictionaries->entries().size(), 1);
  EXPECT_EQ(dictionaries->default_id(), "a.bin");
  EXPECT_EQ(dictionaries->get("default"), dictionaries->get("a.bin"));
  EXPECT_EQ(loader->rec_vocab_dict(), dictionaries->default_dictionary());
}

TEST_F(HFModelLoaderRecVocabSetTest,
       NoVocabularyWithoutConstraintsKeepsTheSetAbsent) {
  RecConfig::get_instance().enable_constrained_decoding(false);
  RecConfig::get_instance().constrained_decoding_filter_path("");
  std::ofstream(root_ / "tokenizer_config.json") << "{}";
  auto loader = ModelLoader::create(root_.string());
  ASSERT_NE(loader, nullptr);
  EXPECT_EQ(loader->rec_vocab_dict_set(), nullptr);
  EXPECT_EQ(loader->rec_vocab_dict(), nullptr);
}

TEST_F(HFModelLoaderRecVocabSetTest,
       InvalidModelConfigFailsDuringConstruction) {
  std::ofstream(root_ / "config.json") << "{";
  EXPECT_DEATH(ModelLoader::create(root_.string()),
               "Failed to load model args");
}

TEST_F(HFModelLoaderRecVocabSetTest,
       MissingModelWeightsFailDuringConstruction) {
  std::filesystem::remove(root_ / "model.safetensors");
  EXPECT_DEATH(std::make_unique<HFModelLoader>(root_.string()),
               "Failed to find model weights files");
}

TEST_F(HFModelLoaderRecVocabSetTest, MissingDictionaryFailsDuringConstruction) {
  std::filesystem::remove(root_ / "a.bin");
  EXPECT_DEATH(ModelLoader::create(root_.string()),
               "Failed to load rec content");
}

TEST_F(HFModelLoaderRecVocabSetTest,
       NoVocabularyWithConstraintsFailsDuringConstruction) {
  RecConfig::get_instance().constrained_decoding_filter_path("");
  std::ofstream(root_ / "tokenizer_config.json") << "{}";
  EXPECT_DEATH(ModelLoader::create(root_.string()),
               "Failed to load rec content");
}

TEST_F(HFModelLoaderRecVocabSetTest,
       EmptyVocabularyConfigurationFollowsTheDecodingSetting) {
  RecConfig::get_instance().constrained_decoding_filter_path(" \t\n");
  std::ofstream(root_ / "tokenizer_config.json")
      << nlohmann::json{{"vocab_file", " \t\n"}};
  EXPECT_DEATH(ModelLoader::create(root_.string()),
               "Failed to load rec content");
  RecConfig::get_instance().enable_constrained_decoding(false);
  auto loader = ModelLoader::create(root_.string());
  ASSERT_NE(loader, nullptr);
  EXPECT_EQ(loader->rec_vocab_dict_set(), nullptr);
  EXPECT_EQ(loader->rec_vocab_dict(), nullptr);
}

TEST_F(HFModelLoaderRecVocabSetTest,
       InvalidExplicitPathsDoNotFallbackToTokenizerConfiguration) {
  for (const bool enable_decoding : {false, true}) {
    SCOPED_TRACE(enable_decoding);
    RecConfig::get_instance().enable_constrained_decoding(enable_decoding);
    for (const std::string& paths : {"missing.bin",
                                     "a.bin,missing.bin",
                                     "a.bin,",
                                     ",a.bin",
                                     "a.bin,,b.bin"}) {
      SCOPED_TRACE(paths);
      RecConfig::get_instance().constrained_decoding_filter_path(paths);
      EXPECT_DEATH(ModelLoader::create(root_.string()),
                   "Failed to load rec content");
    }
  }
}

TEST_F(HFModelLoaderRecVocabSetTest,
       InvalidConfiguredPathsFailDuringConstruction) {
  RecConfig::get_instance().constrained_decoding_filter_path("");
  for (const bool enable_decoding : {false, true}) {
    SCOPED_TRACE(enable_decoding);
    RecConfig::get_instance().enable_constrained_decoding(enable_decoding);
    for (const std::string& paths : {"missing.bin",
                                     "a.bin,missing.bin",
                                     "a.bin,",
                                     ",a.bin",
                                     "a.bin,,b.bin"}) {
      SCOPED_TRACE(paths);
      std::ofstream(root_ / "tokenizer_config.json")
          << nlohmann::json{{"vocab_file", paths}};
      EXPECT_DEATH(ModelLoader::create(root_.string()),
                   "Failed to load rec content");
    }
  }
}

TEST_F(HFModelLoaderRecVocabSetTest, NonOneRecModelsDoNotLoadRecDictionaries) {
  std::ofstream(root_ / "config.json")
      << R"({"model_type":"qwen2","vocab_size":16,"torch_dtype":"float32"})";
  std::ofstream(root_ / "tokenizer_config.json")
      << R"({"vocab_file":"a.bin,b.bin"})";
  for (const std::string& paths :
       {"a.bin", "a.bin,b.bin", "missing.bin,other.bin"}) {
    SCOPED_TRACE(paths);
    RecConfig::get_instance().constrained_decoding_filter_path(paths);
    auto loader = ModelLoader::create(root_.string());
    ASSERT_NE(loader, nullptr);
    EXPECT_EQ(loader->rec_vocab_dict_set(), nullptr);
    EXPECT_EQ(loader->rec_vocab_dict(), nullptr);
  }
}

TEST_F(HFModelLoaderRecVocabSetTest,
       SetWithoutDefaultDictionaryFailsDuringConstruction) {
  const auto dictionaries = std::make_shared<RecVocabDictSet>();
  EXPECT_DEATH(ModelLoader::create(root_.string(), dictionaries),
               "REC dictionary set must contain its default dictionary");
}

TEST(HFModelLoaderTest, Qwen35DenseBackendAwareModelTypeSelection) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "image_token_id": 248056,
      "model_type": "qwen3_5",
      "text_config": {
        "model_type": "qwen3_5_text"
      },
      "video_token_id": 248057,
      "vision_config": {
        "model_type": "qwen3_5"
      }
    }
  )json"));

  const std::filesystem::path fake_model_path("/tmp/Qwen3.5-9B");
  EXPECT_EQ(util::get_model_type(reader, fake_model_path), "qwen3_5_text");
  EXPECT_EQ(util::get_model_type(reader, fake_model_path, "llm"),
            "qwen3_5_text");
  EXPECT_EQ(util::get_model_type(reader, fake_model_path, "vlm"), "qwen3_5");
  EXPECT_EQ(ModelRegistry::get_model_backend("qwen3_5_text"), "llm");
}

TEST(HFModelLoaderTest, Qwen35MoeBackendAwareModelTypeSelection) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "architectures": ["Qwen3_5MoeForConditionalGeneration"],
      "image_token_id": 248056,
      "model_type": "qwen3_5_moe",
      "text_config": {
        "model_type": "qwen3_5_moe_text",
        "num_experts": 256,
        "num_experts_per_tok": 8
      },
      "video_token_id": 248057,
      "vision_config": {
        "model_type": "qwen3_5_moe"
      }
    }
  )json"));

  const std::filesystem::path fake_model_path("/tmp/Qwen3.5-MoE");
  EXPECT_EQ(util::get_model_type(reader, fake_model_path), "qwen3_5_moe_text");
  EXPECT_EQ(util::get_model_type(reader, fake_model_path, "llm"),
            "qwen3_5_moe_text");
  EXPECT_EQ(util::get_model_type(reader, fake_model_path, "vlm"),
            "qwen3_5_moe");
  EXPECT_EQ(ModelRegistry::get_model_backend("qwen3_5_moe_text"), "llm");
}

#if defined(USE_MLU)
TEST(HFModelLoaderTest, Qwen35MoeRootTypeHasCausalModelFactory) {
  CausalLMFactory factory = ModelRegistry::get_causallm_factory("qwen3_5_moe");
  EXPECT_TRUE(static_cast<bool>(factory));
}
#endif

TEST(HFModelLoaderTest, LoadCompressedTensorsFp8StaticConfig) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "quantization_config": {
        "config_groups": {
          "group_0": {
            "input_activations": {
              "dynamic": false,
              "num_bits": 8,
              "type": "float"
            },
            "weights": {
              "num_bits": 8,
              "type": "float"
            }
          }
        },
        "ignore": [
          "lm_head",
          "model.layers.1.mlp.down_proj"
        ],
        "quant_method": "compressed-tensors"
      }
    }
  )json"));

  QuantArgs quant_args;
  if (Platform::is_cuda()) {
    ASSERT_TRUE(load_quant_cfg(reader, quant_args));
    EXPECT_EQ(quant_args.quant_method(), kQuantMethodFp8);
    EXPECT_EQ(quant_args.bits(), 8);
    EXPECT_EQ(quant_args.moe_weight_bits(), 8);
    EXPECT_FALSE(quant_args.activation_dynamic());
    ASSERT_EQ(quant_args.ignored_modules().size(), 2);
    EXPECT_EQ(quant_args.ignored_modules()[0], "lm_head");
    EXPECT_EQ(quant_args.ignored_modules()[1], "model.layers.1.mlp.down_proj");
  }
}

TEST(HFModelLoaderTest, KeepLegacyFp8ConfigUnchanged) {
  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "quantization_config": {
        "activation_scheme": "static",
        "quant_method": "fp8"
      }
    }
  )json"));

  QuantArgs quant_args;
  ASSERT_TRUE(load_quant_cfg(reader, quant_args));
  EXPECT_EQ(quant_args.quant_method(), kQuantMethodFp8);
  EXPECT_FALSE(quant_args.activation_dynamic());
}

TEST(HFModelLoaderTest, RegisterRecFactoryAcceptsRecCausalLmReturnType) {
  const std::string factory_name = "rec_causallm_factory_contract_test";
  RecModelFactory unregistered_factory =
      ModelRegistry::get_rec_model_factory(factory_name);
  EXPECT_FALSE(static_cast<bool>(unregistered_factory));

  ModelRegistry::register_rec_model_factory(
      factory_name,
      [](const ModelContext& context) -> std::unique_ptr<RecCausalLM> {
        UNUSED_PARAMETER(context);
        return nullptr;
      });

  RecModelFactory factory = ModelRegistry::get_rec_model_factory(factory_name);
  EXPECT_TRUE(static_cast<bool>(factory));
}

TEST(HFModelLoaderTest, RecFactoryCreatesRecCausalLmInstance) {
  const std::string kFactoryName = "rec_causallm_instance_contract_test";
  ModelRegistry::register_rec_model_factory(
      kFactoryName,
      [](const ModelContext& context) -> std::unique_ptr<RecCausalLM> {
        UNUSED_PARAMETER(context);
        const torch::TensorOptions options =
            torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        return std::make_unique<DummyRecCausalLM>(options);
      });

  RecModelFactory factory = ModelRegistry::get_rec_model_factory(kFactoryName);
  ASSERT_TRUE(static_cast<bool>(factory));

  ModelContext context;
  std::unique_ptr<RecCausalLM> rec_model = factory(context);
  ASSERT_NE(rec_model, nullptr);

  CausalLM* causal_model = dynamic_cast<CausalLM*>(rec_model.get());
  EXPECT_NE(causal_model, nullptr);
  EXPECT_EQ(rec_model->device(), torch::Device(torch::kCPU));
}

#if defined(USE_NPU) || defined(USE_MLU)
#if defined(USE_NPU)
TEST(HFModelLoaderTest, DeepseekV4DSparkModelArgsFrom0731Config) {
  auto loader = ModelRegistry::get_model_args_loader("deepseek_v4");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "deepseek_v4",
      "hidden_size": 4096,
      "num_hidden_layers": 43,
      "num_attention_heads": 32,
      "num_key_value_heads": 1,
      "compress_ratios": [1],
      "dspark_block_size": 5,
      "dspark_markov_rank": 256,
      "dspark_noise_token_id": 128799,
      "dspark_target_layer_ids": [40, 41, 42]
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.model_type(), "deepseek_v4");
  EXPECT_EQ(args.dspark_num_layers(), 3);
  // Base loader leaves this 0; applied later in
  // configure_deepseek_v4_dspark_args.
  EXPECT_EQ(args.dspark_block_size(), 0);
  EXPECT_EQ(args.markov_rank(), 256);
  ASSERT_EQ(args.compress_ratios().size(), 43);
}
#endif

TEST(HFModelLoaderTest, Qwen35MtpModelArgsFromDenseConfig) {
  auto loader = ModelRegistry::get_model_args_loader("qwen3_5_mtp");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "qwen3_5",
      "text_config": {
        "mtp_num_hidden_layers": 1,
        "layer_types": ["linear_attention"]
      }
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.model_type(), "qwen3_5_mtp");
  EXPECT_EQ(args.num_nextn_predict_layers(), 1);
  EXPECT_EQ(args.n_layers(), 1);
  ASSERT_EQ(args.layer_types().size(), 1);
  EXPECT_EQ(args.layer_types()[0], "full_attention");
}

TEST(HFModelLoaderTest, Qwen35MtpModelArgsFromMoeConfig) {
  auto loader = ModelRegistry::get_model_args_loader("qwen3_5_moe_mtp");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "qwen3_5_moe",
      "text_config": {
        "mtp_num_hidden_layers": 2,
        "layer_types": ["linear_attention", "linear_attention"]
      }
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.model_type(), "qwen3_5_moe_mtp");
  EXPECT_EQ(args.num_nextn_predict_layers(), 2);
  EXPECT_EQ(args.n_layers(), 2);
  ASSERT_EQ(args.layer_types().size(), 2);
  EXPECT_EQ(args.layer_types()[0], "full_attention");
  EXPECT_EQ(args.layer_types()[1], "full_attention");
}
#endif

#if defined(USE_CUDA)
TEST(HFModelLoaderTest, MiMoMtpModelArgsFromExportedConfig) {
  // export_mtp.py sets num_hidden_layers = mtp_layer_count (1) in the exported
  // config, matching mtp_layers.0.* weight layout loaded by MiMoMtpModelImpl.
  auto loader = ModelRegistry::get_model_args_loader("mimo_mtp");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "mimo_mtp",
      "num_hidden_layers": 1,
      "num_attention_heads": 32,
      "num_key_value_heads": 8,
      "hidden_size": 4096,
      "intermediate_size": 11008,
      "rope_theta": 640000.0,
      "num_nextn_predict_layers": 1
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.model_type(), "mimo_mtp");
  EXPECT_EQ(args.n_layers(), 1);
  EXPECT_EQ(args.n_heads(), 32);
  EXPECT_EQ(args.n_kv_heads(), std::optional<int64_t>(8));
  EXPECT_EQ(args.hidden_size(), 4096);
  EXPECT_EQ(args.intermediate_size(), 11008);
  EXPECT_FLOAT_EQ(args.rope_theta(), 640000.0f);
  EXPECT_EQ(args.num_nextn_predict_layers(), 1);
  // head_dim is derived from hidden_size / n_heads when absent from config
  EXPECT_EQ(args.head_dim(), 128);
  EXPECT_EQ(args.stop_token_ids(),
            std::unordered_set<int32_t>({args.eos_token_id()}));
}

TEST(HFModelLoaderTest, MiMoMtpModelArgsDefaults) {
  // Verify REGISTER_MODEL_ARGS defaults match MiMo-7B-Base architecture.
  auto loader = ModelRegistry::get_model_args_loader("mimo_mtp");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json({ "model_type": "mimo_mtp" })json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.model_type(), "mimo_mtp");
  EXPECT_EQ(args.n_layers(), 36);
  EXPECT_EQ(args.n_heads(), 32);
  EXPECT_EQ(args.hidden_size(), 4096);
  EXPECT_EQ(args.vocab_size(), 151680);
  EXPECT_FLOAT_EQ(args.rope_theta(), 640000.0f);
  EXPECT_EQ(args.num_nextn_predict_layers(), 1);
  EXPECT_EQ(args.head_dim(), 128);
  EXPECT_EQ(args.eos_token_id(), 151643);
  EXPECT_EQ(args.stop_token_ids(), std::unordered_set<int32_t>({151643}));
}

TEST(HFModelLoaderTest, Rwkv7ModelArgsFromConvertedConfig) {
  auto loader = ModelRegistry::get_model_args_loader("rwkv7");
  ASSERT_NE(loader, nullptr);

  JsonReader reader;
  ASSERT_TRUE(reader.parse_text(R"json(
    {
      "model_type": "rwkv7",
      "torch_dtype": "float16",
      "vocab_size": 65536,
      "hidden_size": 768,
      "num_hidden_layers": 12,
      "head_size": 64,
      "intermediate_size": 3072,
      "num_attention_heads": 12,
      "layer_norm_eps": 1e-5,
      "max_position_embeddings": 4096,
      "bos_token_id": 0,
      "eos_token_id": 0
    }
  )json"));

  ModelArgs args;
  ASSERT_TRUE(loader(reader, &args));
  EXPECT_EQ(args.model_type(), "rwkv7");
  EXPECT_EQ(args.vocab_size(), 65536);
  EXPECT_EQ(args.hidden_size(), 768);
  EXPECT_EQ(args.n_layers(), 12);
  EXPECT_EQ(args.head_dim(), 64);
  EXPECT_EQ(args.intermediate_size(), 3072);
  EXPECT_EQ(args.n_heads(), 12);
  EXPECT_EQ(args.max_position_embeddings(), 4096);
  EXPECT_FLOAT_EQ(args.layer_norm_eps(), 1e-5f);
  EXPECT_EQ(args.linear_conv_kernel_dim(), 2);
  EXPECT_EQ(args.full_attention_interval(), 13);
  EXPECT_TRUE(has_linear_attention_layers(args));
  ASSERT_EQ(args.layer_types().size(), 12U);
  EXPECT_EQ(args.layer_types().front(), "rwkv7");
  EXPECT_EQ(args.stop_token_ids(), std::unordered_set<int32_t>({0}));
}
#endif  // USE_CUDA

#if defined(USE_DCU)
TEST(HFModelLoaderTest, LoadCompressedTensorsInt8Scheme) {
  struct TestCase {
    const char* name;
    const char* config;
    bool is_w8a8_dynamic;
  };
  const TestCase test_cases[] = {
      {"dynamic_activation",
       R"json(
         {
           "quantization_config": {
             "config_groups": {
               "group_0": {
                 "input_activations": {
                   "dynamic": true,
                   "num_bits": 8,
                   "type": "int"
                 },
                 "weights": {
                   "dynamic": false,
                   "num_bits": 8,
                   "type": "int"
                 }
               }
             },
             "ignore": [
               "lm_head",
               "model.layers.0.self_attn.o_proj"
             ],
             "quant_method": "compressed-tensors"
           }
         }
       )json",
       true},
      {"static_activation",
       R"json(
         {
           "quantization_config": {
             "config_groups": {
               "group_0": {
                 "input_activations": {
                   "dynamic": false,
                   "num_bits": 8,
                   "type": "int"
                 },
                 "weights": {
                   "dynamic": false,
                   "num_bits": 8,
                   "type": "int"
                 }
               }
             },
             "quant_method": "compressed-tensors"
           }
         }
       )json",
       false},
  };

  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    JsonReader reader;
    ASSERT_TRUE(reader.parse_text(test_case.config));

    QuantArgs quant_args;
    ASSERT_TRUE(load_quant_cfg(reader, quant_args));
    EXPECT_EQ(quant_args.quant_method(), "compressed-tensors");
    EXPECT_EQ(quant_args.is_compressed_tensors_w8a8_dynamic(),
              test_case.is_w8a8_dynamic);
    if (test_case.is_w8a8_dynamic) {
      EXPECT_EQ(quant_args.bits(), 8);
      EXPECT_EQ(quant_args.moe_weight_bits(), 8);
      EXPECT_TRUE(quant_args.activation_dynamic());
      ASSERT_EQ(quant_args.ignored_modules().size(), 2);
      EXPECT_EQ(quant_args.ignored_modules()[0], "lm_head");
      EXPECT_EQ(quant_args.ignored_modules()[1],
                "model.layers.0.self_attn.o_proj");
    }
  }
}
#endif

}  // namespace xllm
