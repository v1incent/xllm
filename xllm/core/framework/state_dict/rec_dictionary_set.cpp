#include "core/framework/state_dict/rec_dictionary_set.h"

#include <absl/strings/ascii.h>
#include <absl/strings/str_split.h>

#include <exception>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xllm {

std::shared_ptr<const RecDictionarySet> RecDictionarySet::from_vocab_dict(
    std::shared_ptr<const RecVocabDict> vocab_dict) {
  if (vocab_dict == nullptr) {
    return nullptr;
  }
  auto dictionaries = std::make_shared<RecDictionarySet>();
  dictionaries->default_id_ = "default";
  dictionaries->entries_.emplace(dictionaries->default_id_,
                                 std::move(vocab_dict));
  return dictionaries;
}

std::shared_ptr<const RecDictionarySet> RecDictionarySet::load(
    const std::string& model_path,
    const std::string& filter_paths) {
  try {
    const std::filesystem::path root(model_path);
    nlohmann::json config;
    std::ifstream config_input(root / "config.json");
    config_input >> config;
    const int32_t vocab_size = config.at("vocab_size").get<int32_t>();
    std::string paths = filter_paths;
    absl::StripAsciiWhitespace(&paths);
    std::vector<std::string> files;
    if (!paths.empty()) {
      files = absl::StrSplit(paths, ',');
    } else {
      nlohmann::json tokenizer_config;
      std::ifstream tokenizer_input(root / "tokenizer_config.json");
      tokenizer_input >> tokenizer_config;
      files.emplace_back(tokenizer_config.value("vocab_file", std::string()));
    }
    if (files.empty()) {
      LOG(ERROR) << "Empty REC dictionary path list: " << model_path;
      return nullptr;
    }

    auto dictionaries = std::make_shared<RecDictionarySet>();
    std::unordered_set<std::filesystem::path> unique_files;
    unique_files.reserve(files.size());
    for (std::string& file : files) {
      absl::StripAsciiWhitespace(&file);
      if (file.empty()) {
        LOG(ERROR) << "Empty entry in REC dictionary path list: " << model_path;
        return nullptr;
      }
      const std::filesystem::path path(file);
      const std::string dict_id = path.filename().string();
      // The existing raw tensor C API represents dictionary IDs in 128 bytes.
      constexpr size_t kDictionaryIdCapacity = 128;
      if (dict_id.empty() || dict_id == "default" ||
          dict_id.size() >= kDictionaryIdCapacity) {
        LOG(ERROR) << "Invalid REC dictionary ID: " << dict_id;
        return nullptr;
      }
      const std::filesystem::path resolved =
          std::filesystem::weakly_canonical(root / path);
      if (!unique_files.insert(resolved).second ||
          dictionaries->entries_.find(dict_id) !=
              dictionaries->entries_.end()) {
        LOG(ERROR) << "Duplicate REC dictionary path or ID: " << file;
        return nullptr;
      }
      if (!std::filesystem::is_regular_file(resolved)) {
        LOG(ERROR) << "REC dictionary is not a regular file: " << resolved;
        return nullptr;
      }
      auto dictionary = std::make_shared<RecVocabDict>();
      if (!dictionary->initialize(resolved.string()) ||
          !dictionary->validate_tokens(vocab_size)) {
        LOG(ERROR) << "Invalid REC dictionary: " << resolved;
        return nullptr;
      }
      if (dictionaries->default_id_.empty()) {
        dictionaries->default_id_ = dict_id;
      }
      dictionaries->entries_.emplace(dict_id, std::move(dictionary));
    }
    LOG(INFO) << "Loaded REC dictionary set, count=" << files.size()
              << ", default_dict_id=" << dictionaries->default_id_;
    return dictionaries;
  } catch (const std::exception& error) {
    LOG(ERROR) << "Failed to load REC dictionaries: " << error.what();
    return nullptr;
  }
}

}  // namespace xllm
