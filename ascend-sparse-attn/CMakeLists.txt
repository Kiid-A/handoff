cmake_minimum_required(VERSION 3.18)
project(ascend_sparse_attn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ASA_BUILD_STANDALONE "Build standalone Ascend 950 debug/bench binary" OFF)
option(ASA_BUILD_TORCH_EXT "Build torch_npu extension" OFF)

add_library(asa_abi INTERFACE)
target_include_directories(asa_abi INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/csrc/common)

if(ASA_BUILD_STANDALONE)
    message(STATUS "Standalone arch35 build enabled (configure CANN/AscendC toolchain here)")
endif()

if(ASA_BUILD_TORCH_EXT)
    message(STATUS "torch_npu extension build enabled")
endif()
