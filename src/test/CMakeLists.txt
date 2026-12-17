# Copyright 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

cmake_minimum_required(VERSION 3.31.8)

#
# Unit tests
#
# The targets below use imported targets from these packages directly. Find
# them here rather than relying on the calls in ../CMakeLists.txt: those are
# inherited only because this directory is added after them, which is not a
# dependency this file declares anywhere. Repeat calls are cheap -- the result
# is already in the cache. The signatures and the TRITON_ENABLE_* guards must
# stay in step with ../CMakeLists.txt; an unguarded REQUIRED find here would
# break the CPU-only build.
find_package(GTest REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
if(${TRITON_ENABLE_GPU})
  find_package(CUDAToolkit REQUIRED)
endif() # TRITON_ENABLE_GPU
if(${TRITON_ENABLE_METRICS})
  find_package(prometheus-cpp CONFIG REQUIRED)
endif() # TRITON_ENABLE_METRICS

#
# Test-only view of the server.
#
# Built from the same objects as libtritonserver.so but without a version
# script, so every internal C++ symbol is visible to the unit tests. It is
# built only when a test asks for it. The shipped library keeps exporting the
# C API only; this library is installed next to it because the tests
# themselves are installed and must be able to start.
#
add_library(
  triton-core-test SHARED EXCLUDE_FROM_ALL
  $<TARGET_OBJECTS:triton-core-objects>
)
set_target_properties(
  triton-core-test
  PROPERTIES
    OUTPUT_NAME tritonserver_test
)
# Same settings as the shipped library: this is a shared library built from the
# same objects, and it resolves its own dependencies. PRIVATE, so consumers do
# not link core's dependencies again -- the tests below declare what they use.
target_link_libraries(
  triton-core-test
  PRIVATE
    triton-core-build-settings
    triton-core-link-settings
)

install(
  TARGETS triton-core-test
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

#
# Unit test for TritonCache
#
if(${TRITON_ENABLE_GPU})
  add_executable(
    response_cache_test
    response_cache_test.cc
  )

  set_target_properties(
    response_cache_test
    PROPERTIES
      SKIP_BUILD_RPATH TRUE
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH_USE_LINK_PATH FALSE
      INSTALL_RPATH ""
  )

  target_include_directories(
    response_cache_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/..
      ${CMAKE_CURRENT_SOURCE_DIR}/../../include
      ${GTEST_INCLUDE_DIRS}
      ${CNMEM_PATH}/include
      ${Boost_INCLUDE_DIRS}
  )

  target_compile_definitions(
    response_cache_test
    PRIVATE
      TRITON_ENABLE_LOGGING=1
      TRITON_ENABLE_GPU=1
      TRITON_MIN_COMPUTE_CAPABILITY=${TRITON_MIN_COMPUTE_CAPABILITY}
  )

  find_library(CNMEM_LIBRARY NAMES cnmem PATHS ${CNMEM_PATH}/lib)

  target_link_libraries(
    response_cache_test
    PRIVATE
      triton-common-error        # from repo-common
      triton-common-logging      # from repo-common
      triton-common-model-config # from repo-common
      proto-library              # from repo-common
      triton-core-test
      GTest::gtest
      GTest::gtest_main
      protobuf::libprotobuf
      OpenSSL::Crypto
      ${CNMEM_LIBRARY}
      CUDA::cudart
  )

  target_link_libraries(
    response_cache_test
    PRIVATE
      dl
      numa
  )

  # Linked bare above, so this target needs the search paths numa was found
  # through. Declared here rather than inherited from triton-core-test.
  target_link_directories(
    response_cache_test
    PRIVATE ${TRITON_EXTRA_LIB_PATHS}
  )

  install(
    TARGETS response_cache_test
    RUNTIME DESTINATION bin
  )
endif() # TRITON_ENABLE_GPU

#
# Unit test for Query
#
add_executable(
  query_test
  query_test.cc
  )

set_target_properties(
  query_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  query_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  query_test
  PRIVATE
    triton-common-error # from repo-common
    triton-core
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
)

install(
  TARGETS query_test
  RUNTIME DESTINATION bin
)

#
# Unit test for Memory
#
if(${TRITON_ENABLE_GPU})
  add_executable(
    memory_test
    memory_test.cc
  )

  set_target_properties(
    memory_test
    PROPERTIES
      SKIP_BUILD_RPATH TRUE
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH_USE_LINK_PATH FALSE
      INSTALL_RPATH ""
  )

  target_include_directories(
    memory_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/..
      ${CMAKE_CURRENT_SOURCE_DIR}/../../include
      ${GTEST_INCLUDE_DIRS}
      ${CNMEM_PATH}/include
  )

  target_compile_definitions(
    memory_test
    PRIVATE
      TRITON_ENABLE_LOGGING=1
      TRITON_ENABLE_GPU=1
      TRITON_MIN_COMPUTE_CAPABILITY=${TRITON_MIN_COMPUTE_CAPABILITY}
  )

  find_library(CNMEM_LIBRARY NAMES cnmem PATHS ${CNMEM_PATH}/lib)

  target_link_libraries(
    memory_test
    PRIVATE
      triton-common-error        # from repo-common
      triton-common-logging      # from repo-common
      proto-library              # from repo-common
      triton-core-test
      GTest::gtest
      GTest::gtest_main
      protobuf::libprotobuf
      ${CNMEM_LIBRARY}
      CUDA::cudart
  )

  target_link_libraries(
    memory_test
    PRIVATE
      dl
      numa
  )

  # Linked bare above, so this target needs the search paths numa was found
  # through. Declared here rather than inherited from triton-core-test.
  target_link_directories(
    memory_test
    PRIVATE ${TRITON_EXTRA_LIB_PATHS}
  )

  install(
    TARGETS memory_test
    RUNTIME DESTINATION bin
  )
endif() # TRITON_ENABLE_GPU

#
# Unit test for PinnedMemoryManager
#
if(${TRITON_ENABLE_GPU})
  add_executable(
    pinned_memory_manager_test
    pinned_memory_manager_test.cc
  )

  set_target_properties(
    pinned_memory_manager_test
    PROPERTIES
      SKIP_BUILD_RPATH TRUE
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH_USE_LINK_PATH FALSE
      INSTALL_RPATH ""
  )

  target_include_directories(
    pinned_memory_manager_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/..
      ${CMAKE_CURRENT_SOURCE_DIR}/../../include
      ${GTEST_INCLUDE_DIRS}
      ${CNMEM_PATH}/include
  )

  target_compile_definitions(
    pinned_memory_manager_test
    PRIVATE
      TRITON_ENABLE_LOGGING=1
      TRITON_ENABLE_GPU=1
      TRITON_MIN_COMPUTE_CAPABILITY=${TRITON_MIN_COMPUTE_CAPABILITY}
  )

  find_library(CNMEM_LIBRARY NAMES cnmem PATHS ${CNMEM_PATH}/lib)

  target_link_libraries(
    pinned_memory_manager_test
    PRIVATE
      triton-common-error        # from repo-common
      triton-common-logging      # from repo-common
      proto-library              # from repo-common
      triton-core-test
      GTest::gtest
      GTest::gtest_main
      protobuf::libprotobuf
      ${CNMEM_LIBRARY}
      CUDA::cudart
  )

  target_link_libraries(
    pinned_memory_manager_test
    PRIVATE
      dl
      numa
  )

  # Linked bare above, so this target needs the search paths numa was found
  # through. Declared here rather than inherited from triton-core-test.
  target_link_directories(
    pinned_memory_manager_test
    PRIVATE ${TRITON_EXTRA_LIB_PATHS}
  )

  install(
    TARGETS pinned_memory_manager_test
    RUNTIME DESTINATION bin
  )
endif() # TRITON_ENABLE_GPU

#
# Unit test for AsycWorkQueue
#
add_executable(
  async_work_queue_test
  async_work_queue_test.cc
)

set_target_properties(
  async_work_queue_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  async_work_queue_test
  PRIVATE
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  async_work_queue_test
  PRIVATE
    triton-common-thread-pool        # from repo-common
    triton-common-async-work-queue   # from repo-common
    triton-common-error              # from repo-common
    GTest::gtest
    GTest::gtest_main
)

install(
  TARGETS async_work_queue_test
  RUNTIME DESTINATION bin
)

#
# Unit test for TritonRepoAgent ... (TODO specify the other classes)
#
add_executable(
  repo_agent_test
  repo_agent_test.cc
)

set_target_properties(
  repo_agent_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  repo_agent_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
    ${Boost_INCLUDE_DIRS}
)

target_link_libraries(
  repo_agent_test
  PRIVATE
    triton-common-error        # from repo-common
    triton-common-model-config # from repo-common
    triton-common-json         # from repo-common
    triton-common-logging      # from repo-common
    proto-library              # from repo-common
    triton-core-test
    GTest::gtest
    GTest::gtest_main
    protobuf::libprotobuf
)

install(
  TARGETS repo_agent_test
  RUNTIME DESTINATION bin
)


if(${TRITON_ENABLE_METRICS})
  #
  # Unit test for Generic Metrics API
  #
  add_executable(
    metrics_api_test
    metrics_api_test.cc
  )

  set_target_properties(
    metrics_api_test
    PROPERTIES
      SKIP_BUILD_RPATH TRUE
      BUILD_WITH_INSTALL_RPATH TRUE
      INSTALL_RPATH_USE_LINK_PATH FALSE
      INSTALL_RPATH ""
  )

  target_include_directories(
    metrics_api_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/..
      ${CMAKE_CURRENT_SOURCE_DIR}/../../include
      ${GTEST_INCLUDE_DIRS}
  )

  target_compile_definitions(
    metrics_api_test
    PRIVATE
      TRITON_ENABLE_LOGGING=1
      TRITON_ENABLE_METRICS=1
  )

  target_link_libraries(
    metrics_api_test
    PRIVATE
      triton-common-error   # from repo-common
      triton-common-logging # from repo-common
      proto-library         # from repo-common
      triton-core-test
      GTest::gtest
      GTest::gtest_main
      GTest::gmock
      prometheus-cpp::core
      protobuf::libprotobuf
  )

  if (TRITON_ENABLE_GPU)
    target_link_libraries(
      metrics_api_test
      PRIVATE
        ${CNMEM_LIBRARY}
        CUDA::cudart
    )
  endif()

  target_link_libraries(
    metrics_api_test
    PRIVATE
      dl
      numa
  )

  # Linked bare above, so this target needs the search paths numa was found
  # through. Declared here rather than inherited from triton-core-test.
  target_link_directories(
    metrics_api_test
    PRIVATE ${TRITON_EXTRA_LIB_PATHS}
  )

  install(
    TARGETS metrics_api_test
    RUNTIME DESTINATION bin
  )
endif() # TRITON_ENABLE_METRICS

#
# Lock-free latency histogram. Does not link libtritonserver.
#
add_executable(
  latency_histogram_test
  latency_histogram_test.cc
  ../latency_histogram.cc
  ../latency_histogram.h
)

set_target_properties(
  latency_histogram_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  latency_histogram_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  latency_histogram_test
  PRIVATE
    GTest::gtest
    GTest::gtest_main
)

install(
  TARGETS latency_histogram_test
  RUNTIME DESTINATION bin
)

#
# Unit test for Model Repository Register API
#
add_executable(
  register_api_test
  register_api_test.cc
)

set_target_properties(
  register_api_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  register_api_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  register_api_test
  PRIVATE
    triton-common-error   # from repo-common
    triton-common-logging # from repo-common
    triton-core
    GTest::gtest
    GTest::gtest_main
)

install(
  TARGETS register_api_test
  RUNTIME DESTINATION bin
)

#
# InstanceQueue and payload-slot wait regression tests
#
set(INSTANCE_QUEUE_TEST_MODELS ${CMAKE_CURRENT_BINARY_DIR}/instance_queue_test_models)
file(MAKE_DIRECTORY ${INSTANCE_QUEUE_TEST_MODELS}/empty ${INSTANCE_QUEUE_TEST_MODELS}/test/1)
add_library(payload_slot_test_backend SHARED instance_queue_test.cc)
target_compile_definitions(payload_slot_test_backend PRIVATE TRITON_INSTANCE_QUEUE_TEST_BACKEND)
target_include_directories(payload_slot_test_backend PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
set_target_properties(
  payload_slot_test_backend
  PROPERTIES
    OUTPUT_NAME triton_test
    LIBRARY_OUTPUT_DIRECTORY ${INSTANCE_QUEUE_TEST_MODELS}/test
)

# Internal C++ symbols are hidden by triton-core's export script, so link
# 'triton-core-test' above: the same objects without the version script.
add_executable(
  instance_queue_test
  instance_queue_test.cc
)
add_dependencies(instance_queue_test payload_slot_test_backend)
# The test includes internal headers whose layout is guarded by TRITON_ENABLE_*,
# so this translation unit is compiled with the same settings as the objects it
# links against. That also holds core's warning flags.
target_link_libraries(instance_queue_test PRIVATE triton-core-build-settings)

set_target_properties(
  instance_queue_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  instance_queue_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  instance_queue_test
  PRIVATE
    triton-common-error         # from repo-common
    triton-common-model-config  # from repo-common
    proto-library               # from repo-common
    triton-core-test
    GTest::gtest
    GTest::gtest_main
    protobuf::libprotobuf
)

install(TARGETS instance_queue_test RUNTIME DESTINATION bin)
install(TARGETS payload_slot_test_backend LIBRARY DESTINATION bin/instance_queue_test_models/test)
install(DIRECTORY ${INSTANCE_QUEUE_TEST_MODELS}/empty DESTINATION bin/instance_queue_test_models)
install(DIRECTORY ${INSTANCE_QUEUE_TEST_MODELS}/test/1 DESTINATION bin/instance_queue_test_models/test)

#
# Unit test for Payload
#
add_executable(
  payload_test
  payload_test.cc
)

set_target_properties(
  payload_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  payload_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  payload_test
  PRIVATE
    triton-common-error         # from repo-common
    triton-common-model-config  # from repo-common
    proto-library               # from repo-common
    triton-core-test
    GTest::gtest
    GTest::gtest_main
    protobuf::libprotobuf
)

install(
  TARGETS payload_test
  RUNTIME DESTINATION bin
)

#
# Backend Output Detail Unittest
#
add_executable(
  backend_output_detail_test
  backend_output_detail_test.cc
)

target_include_directories(
  backend_output_detail_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

set_target_properties(
  backend_output_detail_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_link_libraries(
  backend_output_detail_test
  PRIVATE
    triton-common-error   # from repo-common
    triton-common-logging # from repo-common
    triton-core
    GTest::gtest
    GTest::gtest_main
)

install(
  TARGETS backend_output_detail_test
  RUNTIME DESTINATION bin
)

#
# Request Cancellation Unittest
#
add_executable(
  request_cancellation_test
  request_cancellation_test.cc
)

set_target_properties(
  request_cancellation_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  request_cancellation_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  request_cancellation_test
  PRIVATE
    triton-common-error   # from repo-common
    triton-common-logging # from repo-common
    triton-core
    GTest::gtest
    GTest::gtest_main
)

install(
  TARGETS request_cancellation_test
  RUNTIME DESTINATION bin
)

#
# Dynamic Batch Scheduler Unittest
#
add_executable(
  dynamic_batch_scheduler_test
  dynamic_batch_scheduler_test.cc
)

set_target_properties(
  dynamic_batch_scheduler_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  dynamic_batch_scheduler_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  dynamic_batch_scheduler_test
  PRIVATE
    triton-common-error   # from repo-common
    triton-common-logging # from repo-common
    triton-core
    GTest::gtest
    GTest::gtest_main
)

install(
  TARGETS dynamic_batch_scheduler_test
  RUNTIME DESTINATION bin
)

#
# Unit test for Input Byte Size Validation
#
if(${TRITON_ENABLE_GPU})
  add_executable(
    input_byte_size_test
    input_byte_size_test.cc
  )
  target_include_directories(
    input_byte_size_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/..
      ${CMAKE_CURRENT_SOURCE_DIR}/../../include
      ${GTEST_INCLUDE_DIRS}
      ${CNMEM_PATH}/include
  )

  target_compile_definitions(
    input_byte_size_test
    PRIVATE
      TRITON_ENABLE_LOGGING=1
      TRITON_ENABLE_GPU=1
      TRITON_MIN_COMPUTE_CAPABILITY=${TRITON_MIN_COMPUTE_CAPABILITY}
  )

  find_library(CNMEM_LIBRARY NAMES cnmem PATHS ${CNMEM_PATH}/lib)

  target_link_libraries(
    input_byte_size_test
    PRIVATE
      dl
      triton-common-error        # from repo-common
      triton-core-test
      triton-common-logging      # from repo-common
      proto-library              # from repo-common
      GTest::gtest
      GTest::gtest_main
      GTest::gmock
      protobuf::libprotobuf
      CUDA::cudart
      ${CNMEM_LIBRARY}
  )
else()
  add_executable(
    input_byte_size_test
    input_byte_size_test.cc
  )
  target_include_directories(
    input_byte_size_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/..
      ${CMAKE_CURRENT_SOURCE_DIR}/../../include
      ${GTEST_INCLUDE_DIRS}
  )
  target_link_libraries(
    input_byte_size_test
    PRIVATE
      triton-common-error # from repo-common
      triton-core-test
      GTest::gtest
      GTest::gtest_main
      GTest::gmock
  )
endif() # TRITON_ENABLE_GPU

set_target_properties(
  input_byte_size_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

install(
  TARGETS input_byte_size_test
  RUNTIME DESTINATION bin
)

# Internal C++ symbols are hidden by triton-core's export script, so link
# 'triton-core-test' above: the same objects without the version script.
add_executable(scheduler_regression_test EXCLUDE_FROM_ALL
  scheduler_regression_test.cc)
# The test includes internal headers whose layout is guarded by TRITON_ENABLE_*,
# so this translation unit is compiled with the same settings as the objects it
# links against. That also holds core's warning flags (-Wall -Wextra -Werror),
# so the test is held to the same standard as the code it exercises.
target_link_libraries(scheduler_regression_test
  PRIVATE triton-core-build-settings)
target_include_directories(scheduler_regression_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS})
# 'scheduler_test_backend' is linked, not merely depended on: the test calls
# SchedulerTestWaitForBatchIncludes() directly, and the executable's copy
# interposes for the backend the server dlopen's, so both share one state.
target_link_libraries(scheduler_regression_test
  PRIVATE
    triton-common-error         # from repo-common
    triton-common-model-config  # from repo-common
    proto-library               # from repo-common
    triton-core-test
    GTest::gtest
    GTest::gtest_main
    protobuf::libprotobuf
    scheduler_test_backend)

set(scheduler_test_models "${CMAKE_CURRENT_BINARY_DIR}/scheduler_test_models")
target_compile_definitions(scheduler_regression_test
  PRIVATE SCHEDULER_TEST_MODEL_REPOSITORY="${scheduler_test_models}")
file(MAKE_DIRECTORY "${scheduler_test_models}/empty"
  "${scheduler_test_models}/scheduler_test/1")
add_library(scheduler_test_backend SHARED EXCLUDE_FROM_ALL scheduler_test_backend.cc)
target_include_directories(scheduler_test_backend
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
set_target_properties(scheduler_test_backend PROPERTIES
  OUTPUT_NAME triton_scheduler_test
  LIBRARY_OUTPUT_DIRECTORY "${scheduler_test_models}/scheduler_test")

enable_testing()
include(GoogleTest)
gtest_add_tests(TARGET scheduler_regression_test
  SOURCES scheduler_regression_test.cc TEST_LIST scheduler_regression_tests)
set_tests_properties(${scheduler_regression_tests} PROPERTIES TIMEOUT 30)

#
# Unit test for ensemble output buffer sizing
#
add_executable(
  ensemble_output_buffer_test
  ensemble_output_buffer_test.cc
  )

set_target_properties(
  ensemble_output_buffer_test
  PROPERTIES
    SKIP_BUILD_RPATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE
    INSTALL_RPATH ""
)

target_include_directories(
  ensemble_output_buffer_test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${GTEST_INCLUDE_DIRS}
)

target_link_libraries(
  ensemble_output_buffer_test
  PRIVATE
    triton-common-error # from repo-common
    triton-core
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
)

install(
  TARGETS ensemble_output_buffer_test
  RUNTIME DESTINATION bin
)
