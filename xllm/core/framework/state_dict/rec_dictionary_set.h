#pragma once

#include <map>
#include <memory>
#include <string>

#include "core/framework/state_dict/rec_vocab_dict.h"

namespace xllm {

class RecDictionarySet final {
 public:
  static std::shared_ptr<const RecDictionarySet> load(
      const std::string& model_path,
      const std::string& filter_paths = "");

  // Preserve the legacy default ID when reusing a preloaded vocabulary.
  static std::shared_ptr<const RecDictionarySet> from_vocab_dict(
      std::shared_ptr<const RecVocabDict> vocab_dict);

  const std::string& resolve_id(const std::string& dict_id) const {
    return dict_id.empty() || dict_id == "default" ? default_id_ : dict_id;
  }

  std::shared_ptr<const RecVocabDict> get(const std::string& dict_id) const {
    const auto found = entries_.find(resolve_id(dict_id));
    return found == entries_.end() ? nullptr : found->second;
  }

  std::shared_ptr<const RecVocabDict> default_dictionary() const {
    return get(default_id_);
  }

  const auto& entries() const { return entries_; }
  const auto& default_id() const { return default_id_; }

 private:
  std::string default_id_;
  std::map<std::string, std::shared_ptr<const RecVocabDict>> entries_;
};

}  // namespace xllm
