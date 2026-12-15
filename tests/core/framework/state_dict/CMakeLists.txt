include(cc_test)

cc_test(
  NAME rec_vocab_dict_set_test
  NO_NPU_INIT
  SRCS rec_vocab_dict_set_test.cpp
  DEPS
    :config :state_dict :tokenizer :util rec_fixed_prefix_utils
    GTest::gtest_main glog::glog
)

cc_test(
  NAME
    rec_vocab_dict_test
  SRCS
    rec_vocab_dict_test.cpp
  DEPS
    :config
    :state_dict
    GTest::gtest_main
    glog::glog
)

cc_test(
  NAME
    state_dict_utils_test
  SRCS
    state_dict_utils_test.cpp
  DEPS
    :config
    :state_dict
    GTest::gtest_main
    glog::glog
)
