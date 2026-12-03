cmake_minimum_required(VERSION 3.24)
project(duplex_qwen LANGUAGES C CXX)
include(FetchContent)
find_package(Git REQUIRED)

set(qwen_revision 6fae92914045cd83364d2845ceaa0f7969727319)
FetchContent_Declare(qwentts
    URL https://codeload.github.com/ServeurpersoCom/qwentts.cpp/tar.gz/${qwen_revision}
    URL_HASH SHA256=986b2c527ebedb47e374bcece0d35f35f9bafca1b802a221ce109ad5fcf0119c
    SOURCE_SUBDIR unused
    PATCH_COMMAND ${GIT_EXECUTABLE} apply --no-index -- ${CMAKE_CURRENT_SOURCE_DIR}/stream-input.patch)
FetchContent_Declare(ggml
    URL https://codeload.github.com/ServeurpersoCom/ggml/tar.gz/40e16e4a814f7fe851a0c486fb9e8c722e957830
    URL_HASH SHA256=9ba712bf29246f8d0b5965bd3f46d79eae3ff028841340c60dfedf8dcae9dab7)

set(BUILD_SHARED_LIBS OFF)
set(GGML_NATIVE OFF)
set(GGML_METAL ON)
set(GGML_METAL_EMBED_LIBRARY ON)
set(GGML_BUILD_TESTS OFF)
set(GGML_BUILD_EXAMPLES OFF)
add_compile_definitions(GGML_MAX_NAME=128)
FetchContent_MakeAvailable(qwentts ggml)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/version.h "#define QWEN_VERSION \"${qwen_revision} (duplex text input)\"\n")
add_library(duplex_qwen SHARED
    ${qwentts_SOURCE_DIR}/src/qwen.cpp
    ${qwentts_SOURCE_DIR}/src/pipeline-tts.cpp
    ${qwentts_SOURCE_DIR}/src/pipeline-codec.cpp)
target_compile_features(duplex_qwen PRIVATE cxx_std_17)
target_compile_definitions(duplex_qwen PRIVATE QWEN_BUILD)
target_include_directories(duplex_qwen PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${qwentts_SOURCE_DIR}/src)
target_link_libraries(duplex_qwen PRIVATE ggml ggml-base ggml-cpu ggml-metal ggml-blas)
install(TARGETS duplex_qwen LIBRARY DESTINATION duplex_qwen_native COMPONENT duplex)
install(FILES ${qwentts_SOURCE_DIR}/LICENSE DESTINATION duplex_qwen_native/licenses RENAME qwentts.txt COMPONENT duplex)
install(FILES ${ggml_SOURCE_DIR}/LICENSE DESTINATION duplex_qwen_native/licenses RENAME ggml.txt COMPONENT duplex)
