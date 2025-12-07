cmake_minimum_required(VERSION 3.14)
project(example_lora LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# llama.cpp 최상위 경로
set(LLAMA_CPP_DIR "${CMAKE_SOURCE_DIR}/..")

# include 경로 추가
include_directories(${LLAMA_CPP_DIR}/include)       # llama.h
include_directories(${LLAMA_CPP_DIR}/ggml/include)  # ggml.h
include_directories(${LLAMA_CPP_DIR}/common)        # common utilities

# executable 생성
set(TARGET example-lora)
add_executable(${TARGET} example_lora.cpp)

# llama 라이브러리 링크
target_link_libraries(${TARGET} PRIVATE
    ${LLAMA_CPP_DIR}/build/bin/libllama.so
    ${LLAMA_CPP_DIR}/build/bin/libggml.so
    ${LLAMA_CPP_DIR}/build/bin/libggml-base.so
    pthread
    m
    dl
)

# RPATH 설정 (실행 시 라이브러리 찾기)
set_target_properties(${TARGET} PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# 최적화 옵션
target_compile_options(${TARGET} PRIVATE -O3 -march=native)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# OpenMP (선택)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(${TARGET} PRIVATE OpenMP::OpenMP_CXX)
endif()

install(TARGETS ${TARGET} RUNTIME)
