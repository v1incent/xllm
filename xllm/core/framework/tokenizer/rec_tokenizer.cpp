/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "core/framework/tokenizer/rec_tokenizer.h"

#include "core/framework/config/rec_config.h"
#include "core/framework/state_dict/rec_dictionary_set.h"
#include "core/framework/state_dict/rec_vocab_dict.h"

namespace xllm {
RecTokenizer::RecTokenizer(
    const std::string_view& dir_path,
    const TokenizerArgs& args,
    std::shared_ptr<const RecVocabDict> vocab_dict,
    std::shared_ptr<const RecDictionarySet> dictionary_set)
    : args_(args),
      dir_path_(dir_path),
      dictionary_set_(std::move(dictionary_set)) {
  if (vocab_dict != nullptr) {
    vocab_dict_ = std::move(vocab_dict);
    dictionary_id_ =
        dictionary_set_ != nullptr ? dictionary_set_->default_id() : "default";
  } else if (dictionary_set_ != nullptr) {
    vocab_dict_ = dictionary_set_->get("");
    dictionary_id_ = dictionary_set_->default_id();
  } else {
    dictionary_id_ = "default";
  }
  CHECK(vocab_dict_ != nullptr || dictionary_set_ == nullptr)
      << "REC dictionary set must contain its default dictionary";
}

bool RecTokenizer::encode(int64_t item_id,
                          std::vector<int32_t>* token_ids) const {
  const auto& base = vocab_dict_;
  return base != nullptr && base->get_tokens_by_item(item_id, token_ids);
}

bool RecTokenizer::decode(const Slice<int32_t>& token_ids,
                          bool skip_special_tokens,
                          std::vector<int64_t>* item_ids) const {
  (void)skip_special_tokens;
  CHECK_EQ(token_ids.size(), REC_TOKEN_SIZE);

  RecTokenTriple rec_token_triple;
  std::copy(token_ids.begin(), token_ids.end(), rec_token_triple.begin());

  return vocab_dict_ != nullptr &&
         vocab_dict_->get_items_by_tokens(rec_token_triple, item_ids);
}

bool RecTokenizer::decode_item_infos(
    const Slice<int32_t>& token_ids,
    std::vector<RecItemInfo>* item_infos) const {
  CHECK_EQ(token_ids.size(), REC_TOKEN_SIZE);

  RecTokenTriple rec_token_triple;
  std::copy(token_ids.begin(), token_ids.end(), rec_token_triple.begin());

  return vocab_dict_ != nullptr &&
         vocab_dict_->get_item_infos_by_tokens(rec_token_triple, item_infos);
}

size_t RecTokenizer::vocab_size() const {
  // currently, there is no voice size set in the tokenizer configuration. The
  // voice size can be obtained from the model args
  return 0;
}

std::unique_ptr<Tokenizer> RecTokenizer::clone() const {
  return std::make_unique<RecTokenizer>(*this);
}

std::unique_ptr<RecTokenizer> RecTokenizer::with_dictionary(
    const std::string& dict_id) const {
  if (dictionary_set_ == nullptr) {
    if (!dict_id.empty() && dict_id != "default" && dict_id != dictionary_id_) {
      return nullptr;
    }
    return std::make_unique<RecTokenizer>(*this);
  }
  auto dictionary = dictionary_set_->get(dict_id);
  if (dictionary == nullptr) {
    return nullptr;
  }
  auto tokenizer = std::make_unique<RecTokenizer>(
      dir_path_, args_, std::move(dictionary), dictionary_set_);
  tokenizer->dictionary_id_ = dictionary_set_->resolve_id(dict_id);
  return tokenizer;
}

size_t RecTokenizer::first_token_count() const {
  return vocab_dict_ != nullptr ? vocab_dict_->first_token_count() : 0;
}

bool RecTokenizer::has_prefix(const Slice<int32_t>& token_ids) const {
  return vocab_dict_ != nullptr &&
         !vocab_dict_->get_next_tokens_by_prefix_tokens(token_ids).empty();
}

}  // namespace xllm
