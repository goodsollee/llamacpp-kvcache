cmake_minimum_required(VERSION 3.20)
project(llama_benchmark)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp path - configurable via:
#   1. cmake -DLLAMA_CPP_DIR=/path/to/llama.cpp
#   2. Environment variable LLAMA_CPP_DIR
#   3. Default: sibling directory ../llama.cpp
if(NOT DEFINED LLAMA_CPP_DIR)
    if(DEFINED ENV{LLAMA_CPP_DIR})
        set(LLAMA_CPP_DIR "$ENV{LLAMA_CPP_DIR}")
    else()
        set(LLAMA_CPP_DIR "${CMAKE_SOURCE_DIR}/../llama.cpp")
    endif()
endif()

# Verify llama.cpp exists
if(NOT EXISTS "${LLAMA_CPP_DIR}/include/llama.h")
    message(FATAL_ERROR
        "llama.cpp not found at: ${LLAMA_CPP_DIR}\n"
        "Please set LLAMA_CPP_DIR via:\n"
        "  cmake -DLLAMA_CPP_DIR=/path/to/llama.cpp ..\n"
        "  or export LLAMA_CPP_DIR=/path/to/llama.cpp")
endif()

message(STATUS "Using llama.cpp at: ${LLAMA_CPP_DIR}")

# include 경로 추가
include_directories(${LLAMA_CPP_DIR}/include)      # llama.h 있는 경로
include_directories(${LLAMA_CPP_DIR}/ggml/include) # ggml.h 있는 경로
include_directories(${LLAMA_CPP_DIR}/common)       # common utilities

# load_kvcache executable 생성 (LLMEngine 클래스 사용)
add_executable(load_kvcache load_kvcache.cpp LLMEngine.cpp utils.cpp)

# Add vendor/nlohmann directory for json.hpp (needed by utils)
target_include_directories(load_kvcache PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)

# load_kvcache에 라이브러리 링크
target_link_libraries(load_kvcache 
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
set_target_properties(load_kvcache PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(load_kvcache PRIVATE -O3 -march=native)

# OpenMP (선택)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(load_kvcache OpenMP::OpenMP_CXX)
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





# sender_main executable (socket-based sender)
add_executable(sender_main
    sender_main.cpp
    senderAgent.cpp
    socket_communication.cpp
    message_serializer.cpp
)

# Add vendor/nlohmann directory for json.hpp
target_include_directories(sender_main PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)

target_link_libraries(sender_main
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
set_target_properties(sender_main PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(sender_main PRIVATE -O3 -march=native)

# OpenMP (선택)
if(OpenMP_CXX_FOUND)
    target_link_libraries(sender_main OpenMP::OpenMP_CXX)
endif()




# receiver_main executable (socket-based receiver)
add_executable(receiver_main
    receiver_main.cpp
    receiverAgent.cpp
    context_queue_manager.cpp
    socket_communication.cpp
    message_serializer.cpp
    LLMEngine.cpp
    utils.cpp
)

# Add vendor/nlohmann directory for json.hpp
target_include_directories(receiver_main PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)

target_link_libraries(receiver_main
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
set_target_properties(receiver_main PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_DIR}/build/bin"
    INSTALL_RPATH "${LLAMA_CPP_DIR}/build/bin"
)

# CPU 최적화
target_compile_options(receiver_main PRIVATE -O3 -march=native)

# OpenMP (선택)
if(OpenMP_CXX_FOUND)
    target_link_libraries(receiver_main OpenMP::OpenMP_CXX)
endif()
add_executable(gen_kv gen_kv.cpp LLMEngine.cpp)
target_include_directories(gen_kv PRIVATE ${LLAMA_CPP_DIR}/vendor/nlohmann)
target_link_libraries(gen_kv llama ggml ggml-base common)
set_target_properties(gen_kv PROPERTIES BUILD_RPATH "${LLAMA_CPP_DIR}/build_libcxx/bin" INSTALL_RPATH "${LLAMA_CPP_DIR}/build_libcxx/bin")
target_compile_options(gen_kv PRIVATE -O3)

