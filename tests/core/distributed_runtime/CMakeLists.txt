# vlm_master_test is a standalone manual test binary and has no registered
# CTest target yet.

include(cc_test)

cc_test(
  NAME
    spawn_worker_protocol_test
  SRCS
    spawn_worker_protocol_test.cpp
  DEPS
    GTest::gtest_main
)

cc_test(
  NAME
    rec_engine_test
  NO_NPU_INIT
  SRCS
    rec_engine_test.cpp
  DEPS
    :distributed_runtime
    :model_loader
    :xllm_server
    GTest::gtest_main
)
# Use archive paths to avoid CMake dependency cycles in the rescan group.
target_link_libraries(rec_engine_test PRIVATE
  "$<LINK_GROUP:RESCAN,xtensor,xllm_server,$<TARGET_FILE:batch>,$<TARGET_FILE:request>>")
