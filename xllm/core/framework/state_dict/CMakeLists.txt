include(cc_library)

include_directories(..)

add_subdirectory(safetensors)

cc_library(
  NAME 
    state_dict
  HDRS
    state_dict.h
    utils.h
    rec_vocab_dict.h
    rec_dictionary_set.h
  SRCS
    state_dict.cpp
    utils.cpp
    rec_vocab_dict.cpp
    rec_dictionary_set.cpp
  DEPS
    rust_safetensors
    torch
    glog::glog
    absl::strings
    OpenSSL::Crypto
    Folly::folly
    util
)
