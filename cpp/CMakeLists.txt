# libaflyx_drako.so — Aflyx Drako 2.0-0.8B sobre llama.cpp
#
# Requisitos:
#   1. Copiar el fuente de llama.cpp en app/src/main/cpp/llama.cpp
#      git clone --depth 1 https://github.com/ggml-org/llama.cpp app/src/main/cpp/llama.cpp
#   2. En app/build.gradle, dentro de android { defaultConfig { ... } }:
#        ndk { abiFilters "arm64-v8a" }
#        externalNativeBuild { cmake { arguments "-DANDROID_STL=c++_shared" } }
#      y en android { ... }:
#        externalNativeBuild { cmake { path "src/main/cpp/CMakeLists.txt" } }
#   3. Compilar: ./gradlew assembleRelease

cmake_minimum_required(VERSION 3.22.1)
project(aflyx_drako CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp: solo lo necesario, sin ejemplos/servidor/pruebas.
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE        OFF CACHE BOOL "" FORCE)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp
                 ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp)

add_library(aflyx_drako SHARED aflyx_drako.cpp)

target_link_libraries(aflyx_drako
        llama
        ggml
        android
        log)
