cmake_minimum_required(VERSION 3.20)
project(llama_benchmark)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp 최상위 경로
set(LLAMA_CPP_DIR "${CMAKE_SOURCE_DIR}/..")   # benchmark/ 기준

# include 경로 추가
include_directories(${LLAMA_CPP_DIR}/include)      # llama.h 있는 경로
include_directories(${LLAMA_CPP_DIR}/ggml/include) # ggml.h 있는 경로
include_directories(${LLAMA_CPP_DIR}/common)       # common utilities

# main executable 생성 (LLMEngine 클래스 사용)
add_executable(main main.cpp LLMEngine.cpp experiment_utils.cpp)

# Add vendor/nlohmann directory for json.hpp (needed by experiment_utils)
target_include_directories(main PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)

# main에 라이브러리 링크
target_link_libraries(main 
    ${LLAMA_CPP_DIR}/build/common/libcommon.a
    ${LLAMA_CPP_DIR}/build/bin/libllama.so
    ${LLAMA_CPP_DIR}/build/bin/libggml.so
    ${LLAMA_CPP_DIR}/build/bin/libggml-base.so
    curl
    pthread
    m
    dl
)

# RPATH 설정
set_target_properties(main PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(main PRIVATE -O3 -march=native)

# OpenMP (선택)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(main OpenMP::OpenMP_CXX)
endif()



# main executable 생성 (LLMEngine 클래스 사용)
add_executable(save_kvcache save_kvcache.cpp LLMEngine.cpp)

# save_kvcache에 라이브러리 링크
target_link_libraries(save_kvcache 
    ${LLAMA_CPP_DIR}/build/common/libcommon.a
    ${LLAMA_CPP_DIR}/build/bin/libllama.so
    ${LLAMA_CPP_DIR}/build/bin/libggml.so
    ${LLAMA_CPP_DIR}/build/bin/libggml-base.so
    curl
    pthread
    m
    dl
)

# RPATH 설정
set_target_properties(save_kvcache PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(save_kvcache PRIVATE -O3 -march=native)

# OpenMP (선택)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(save_kvcache OpenMP::OpenMP_CXX)
endif()



# read_metadata executable (JSON metadata reader example)
add_executable(run_sequence run_sequence.cpp LLMEngine.cpp experiment_utils.cpp)

# Add vendor/nlohmann directory for json.hpp
target_include_directories(run_sequence PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)

target_link_libraries(run_sequence 
    ${LLAMA_CPP_DIR}/build/common/libcommon.a
    ${LLAMA_CPP_DIR}/build/bin/libllama.so
    ${LLAMA_CPP_DIR}/build/bin/libggml.so
    ${LLAMA_CPP_DIR}/build/bin/libggml-base.so
    curl
    pthread
    m
    dl
)

# RPATH 설정
set_target_properties(run_sequence PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(run_sequence PRIVATE -O3 -march=native)

# OpenMP (선택)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(run_sequence OpenMP::OpenMP_CXX)
endif()



# run_sequence_distributed executable (multi-threaded context processing)
add_executable(run_sequence_distributed 
    run_sequence_distributed.cpp 
    distributed_utils.cpp
    context_queue_manager.cpp 
    LLMEngine.cpp 
    experiment_utils.cpp
)

# Add vendor/nlohmann directory for json.hpp
target_include_directories(run_sequence_distributed PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)

target_link_libraries(run_sequence_distributed 
    ${LLAMA_CPP_DIR}/build/common/libcommon.a
    ${LLAMA_CPP_DIR}/build/bin/libllama.so
    ${LLAMA_CPP_DIR}/build/bin/libggml.so
    ${LLAMA_CPP_DIR}/build/bin/libggml-base.so
    curl
    pthread
    m
    dl
)

# RPATH 설정
set_target_properties(run_sequence_distributed PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(run_sequence_distributed PRIVATE -O3 -march=native)

# OpenMP (선택)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(run_sequence_distributed OpenMP::OpenMP_CXX)
endif()



# agent_main executable (agent-based distributed processing)
add_executable(agent_main
    agent_main.cpp
    senderAgent.cpp
    receiverAgent.cpp
    context_queue_manager.cpp
    LLMEngine.cpp
    experiment_utils.cpp
)

# Add vendor/nlohmann directory for json.hpp
target_include_directories(agent_main PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)

target_link_libraries(agent_main
    ${LLAMA_CPP_DIR}/build/common/libcommon.a
    ${LLAMA_CPP_DIR}/build/bin/libllama.so
    ${LLAMA_CPP_DIR}/build/bin/libggml.so
    ${LLAMA_CPP_DIR}/build/bin/libggml-base.so
    curl
    pthread
    m
    dl
)

# RPATH 설정
set_target_properties(agent_main PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(agent_main PRIVATE -O3 -march=native)

# OpenMP (선택)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(agent_main OpenMP::OpenMP_CXX)
endif()