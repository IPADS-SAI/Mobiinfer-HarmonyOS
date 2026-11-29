cmake_minimum_required(VERSION 3.16)
project(mobi_inference_sdk LANGUAGES CXX)
if(NOT OHOS_ARCH STREQUAL "arm64-v8a")
    message(FATAL_ERROR "The HarmonyOS SDK requires -DOHOS_ARCH=arm64-v8a")
endif()
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(ENGINE "${ROOT}/transformers/llm/engine")
set(FULL "${ROOT}/transformers/llm/export/kirin_llm_offline/runtime")
set(HYBRID "${ROOT}/transformers/llm/export/kirin_hybrid_offline/runtime")
set(MNN_LIBRARY "" CACHE FILEPATH "Matching HarmonyOS ARM64 libMNN.so")
set(HMS_SYSROOT "" CACHE PATH "DevEco hms/native/sysroot")
if(NOT EXISTS "${MNN_LIBRARY}" OR NOT EXISTS "${HMS_SYSROOT}/usr/include/CANNKit/hiai_options.h")
    message(FATAL_ERROR "Supply MNN_LIBRARY and the HarmonyOS HMS_SYSROOT")
endif()
add_library(MNN SHARED IMPORTED)
set_target_properties(MNN PROPERTIES IMPORTED_LOCATION "${MNN_LIBRARY}")
set(FULL_SOURCES ${FULL}/FullNpuRuntime.cpp ${FULL}/FullNpuCache.cpp ${FULL}/NnrtBackend.cpp
    compat/tokenizer/tokenizer.cpp compat/tokenizer/unicode.cpp ${ENGINE}/src/tokenizer/unicode_data.cpp)
set(HYBRID_SOURCES ${HYBRID}/OfflineNpu2.cpp ${HYBRID}/Vision.cpp ${HYBRID}/Protocol.cpp)
add_library(mobi_inference SHARED Inference.cpp HIAIModelManager.cpp OfflineNpuChunkExecutor.cpp
    ${FULL_SOURCES} ${HYBRID_SOURCES})
set_source_files_properties(${FULL_SOURCES} PROPERTIES COMPILE_OPTIONS "-fno-rtti;-fno-exceptions")
set_source_files_properties(${HYBRID_SOURCES} PROPERTIES COMPILE_OPTIONS "-fno-rtti")
target_compile_features(mobi_inference PRIVATE cxx_std_17)
target_include_directories(mobi_inference PRIVATE include compat ${ROOT}/include ${ENGINE}/include
    ${ENGINE}/src ${FULL} ${HYBRID} ${ROOT}/3rd_party "${HMS_SYSROOT}/usr/include")
target_compile_options(mobi_inference PRIVATE -fvisibility=hidden)
target_link_libraries(mobi_inference PRIVATE MNN hilog_ndk.z neural_network_core
    "${HMS_SYSROOT}/usr/lib/aarch64-linux-ohos/libhiai_foundation.so" dl)
target_link_options(mobi_inference PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
    "-Wl,--no-undefined" "-Wl,--exclude-libs,ALL")
set_target_properties(mobi_inference PROPERTIES SKIP_BUILD_RPATH TRUE
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(SDK_VERSION "1.0.1" CACHE STRING "Immutable release version")
set(SDK_OUTPUT "${ROOT}/outputs/inference-sdk" CACHE PATH "Release archive directory")
add_custom_target(package_sdk
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/package_sdk.py"
        --version "${SDK_VERSION}" --runtime "$<TARGET_FILE:mobi_inference>" --mnn "${MNN_LIBRARY}"
        --hiai "${ROOT}/source/backend/hiai/3rdParty/arm64-v8a" --strip "${CMAKE_STRIP}"
        --output "${SDK_OUTPUT}"
    DEPENDS mobi_inference VERBATIM)
