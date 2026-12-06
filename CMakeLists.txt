cmake_minimum_required(VERSION 3.24)
project(onnx_light_viewer LANGUAGES C CXX)

if(MSVC)
  # Override cmake-js's static CRT before creating CPU dependency targets.
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

include(FetchContent)

option(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK "Use the sibling onnx-light and onnx-light-cpu checkouts" OFF)
set(ONNX_LIGHT_VIEWER_SDK_VERSION "OFF" CACHE STRING
  "Use the prebuilt GitHub C++ releases of both SDKs at this version, or OFF")
if(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK AND ONNX_LIGHT_VIEWER_SDK_VERSION)
  message(FATAL_ERROR "A GitHub SDK version cannot be combined with local SDKs.")
endif()
set(ONNX_LIGHT_VERSION "0.2.8")
if(ONNX_LIGHT_VIEWER_SDK_VERSION)
  if(NOT ONNX_LIGHT_VIEWER_SDK_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+(\\.[0-9]+)*([-+][0-9A-Za-z._-]+)?$")
    message(FATAL_ERROR "Invalid GitHub release version: ${ONNX_LIGHT_VIEWER_SDK_VERSION}")
  endif()
  set(ONNX_LIGHT_VERSION "${ONNX_LIGHT_VIEWER_SDK_VERSION}")
endif()
if(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK)
  foreach(_sdk onnx-light onnx-light-cpu)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../${_sdk}/CMakeLists.txt")
      message(FATAL_ERROR "Required local SDK not found: ${CMAKE_CURRENT_SOURCE_DIR}/../${_sdk}")
    endif()
  endforeach()
  set(onnx_light_cpp_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../onnx-light")
  set(onnx_light_cpu_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../onnx-light-cpu")
  if(NOT EXISTS "${onnx_light_cpp_SOURCE_DIR}/lib/cmake/onnx_light/onnx_lightConfig.cmake")
    message(FATAL_ERROR "Build and install the local onnx-light C++ package into ${onnx_light_cpp_SOURCE_DIR} first (lib/cmake/onnx_light is missing).")
  endif()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  set(_asset "onnx-light-cpp-linux-x86_64.tar.gz")
  set(_sha256 "4acb2069fe2fb0ad9f3a5569807d3d1c500fb2dbc9cd39fc97b1157e923f1d29")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set(_asset "onnx-light-cpp-linux-aarch64.tar.gz")
  set(_sha256 "b2d2a75223e2b7b36e128d40921f39fcd1307123af86a8c19b5c6ef72f40c088")
elseif(APPLE)
  set(_asset "onnx-light-cpp-macos-universal2.tar.gz")
  set(_sha256 "454e6f4dc524302f37b16d2dd7a9b529f9a4da8918751ec0e41aaf96cd2763d3")
elseif(WIN32 AND NODE_ARCH STREQUAL "x64")
  set(_asset "onnx-light-cpp-windows-AMD64.zip")
  set(_sha256 "22283ea014ba0429b5e57b728ac19c9a099edc355827cf8608f2f38fb3b36373")
elseif(WIN32 AND NODE_ARCH STREQUAL "arm64")
  set(_asset "onnx-light-cpp-windows-ARM64.zip")
  set(_sha256 "bdec9d9b152f461f125971f70277c5bd093e67eb75b1e7c4c5acb406f9e226c8")
else()
  message(FATAL_ERROR "No published onnx-light C++ release for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}/${NODE_ARCH}.")
endif()

if(ONNX_LIGHT_VIEWER_SDK_VERSION)
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/onnx-light-release.cmake")
  string(REPLACE "onnx-light-cpp-" "onnx-light-cpu-cpp-" _cpu_asset "${_asset}")
  onnx_light_viewer_release_sha256("onnx-light" "${ONNX_LIGHT_VERSION}" "${_asset}" _sha256)
  onnx_light_viewer_release_sha256("onnx-light-cpu" "${ONNX_LIGHT_VERSION}" "${_cpu_asset}" _cpu_sha256)
endif()

if(NOT ONNX_LIGHT_VIEWER_USE_LOCAL_SDK)
  # A release archive must not be added as a source project.
  FetchContent_Declare(
    onnx_light_cpp
    URL "https://github.com/xadupre/onnx-light/releases/download/${ONNX_LIGHT_VERSION}/${_asset}"
    URL_HASH "SHA256=${_sha256}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    TLS_VERIFY TRUE
    SOURCE_SUBDIR __prebuilt__
  )
  FetchContent_MakeAvailable(onnx_light_cpp)
endif()
foreach(_package onnx_light onnx_proto onnx_threads)
  set(${_package}_DIR "${onnx_light_cpp_SOURCE_DIR}/lib/cmake/${_package}" CACHE PATH "" FORCE)
endforeach()
find_package(onnx_light CONFIG REQUIRED
  PATHS "${onnx_light_cpp_SOURCE_DIR}/lib/cmake/onnx_light"
  NO_DEFAULT_PATH
)
if(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK)
  set(ONNX_LIGHT_VERSION "${onnx_light_VERSION}")
endif()

set(ONNX_LIGHT_CPU_VERSION "0.2.8")
if(ONNX_LIGHT_VIEWER_SDK_VERSION)
  set(ONNX_LIGHT_CPU_VERSION "${ONNX_LIGHT_VIEWER_SDK_VERSION}")
endif()
if(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK)
  set(ONNX_LIGHT_VIEWER_LOCAL_CPU_BUILD_DIR "${onnx_light_cpu_SOURCE_DIR}/build/temp" CACHE PATH
    "Build directory of the local onnx-light-cpu checkout")
  find_library(_cpu_kernels NAMES lib_onnx_light_cpu_kernels
    PATHS "${ONNX_LIGHT_VIEWER_LOCAL_CPU_BUILD_DIR}" PATH_SUFFIXES Release lib NO_DEFAULT_PATH NO_CACHE)
  find_library(_cpu_compute NAMES ml_cpu_compute
    PATHS "${ONNX_LIGHT_VIEWER_LOCAL_CPU_BUILD_DIR}/ml_cpu_compute" "${ONNX_LIGHT_VIEWER_LOCAL_CPU_BUILD_DIR}"
    PATH_SUFFIXES Release lib NO_DEFAULT_PATH NO_CACHE)
  foreach(_library _cpu_kernels _cpu_compute)
    if(NOT ${_library})
      message(FATAL_ERROR "Prebuilt onnx-light-cpu libraries not found in ${ONNX_LIGHT_VIEWER_LOCAL_CPU_BUILD_DIR}. Build onnx-light-cpu with ONNX_LIGHT_CPU_WITH_ONNX_LIGHT=ON or set ONNX_LIGHT_VIEWER_LOCAL_CPU_BUILD_DIR to its existing build directory.")
    endif()
  endforeach()
  add_library(ml_cpu_compute UNKNOWN IMPORTED)
  set_target_properties(ml_cpu_compute PROPERTIES
    IMPORTED_LOCATION "${_cpu_compute}"
    INTERFACE_INCLUDE_DIRECTORIES "${onnx_light_cpu_SOURCE_DIR}/ml_cpu_compute/include")
  add_library(lib_onnx_light_cpu_kernels UNKNOWN IMPORTED)
  set_target_properties(lib_onnx_light_cpu_kernels PROPERTIES
    IMPORTED_LOCATION "${_cpu_kernels}"
    INTERFACE_INCLUDE_DIRECTORIES "${onnx_light_cpu_SOURCE_DIR}"
    INTERFACE_LINK_LIBRARIES
      "ml_cpu_compute;onnx_light::lib_onnx_core;onnx_light::lib_onnx_kernels;onnx_light::lib_onnx_shape")
elseif(ONNX_LIGHT_VIEWER_SDK_VERSION)
  FetchContent_Declare(
    onnx_light_cpu
    URL "https://github.com/xadupre/onnx-light-cpu/releases/download/${ONNX_LIGHT_CPU_VERSION}/${_cpu_asset}"
    URL_HASH "SHA256=${_cpu_sha256}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    TLS_VERIFY TRUE
    SOURCE_SUBDIR __prebuilt__
  )
  FetchContent_MakeAvailable(onnx_light_cpu)
  set(onnx_light_cpu_DIR "${onnx_light_cpu_SOURCE_DIR}/lib/cmake/onnx_light_cpu" CACHE PATH "" FORCE)
  find_package(onnx_light_cpu CONFIG REQUIRED
    PATHS "${onnx_light_cpu_SOURCE_DIR}/lib/cmake/onnx_light_cpu"
    NO_DEFAULT_PATH
  )
  if(NOT TARGET onnx_light_cpu::lib_onnx_light_cpu_kernels)
    message(FATAL_ERROR
      "The onnx-light-cpu ${ONNX_LIGHT_CPU_VERSION} C++ release is missing "
      "onnx_light_cpu::lib_onnx_light_cpu_kernels. A release containing the CPU integration is required.")
  endif()
  add_library(lib_onnx_light_cpu_kernels ALIAS onnx_light_cpu::lib_onnx_light_cpu_kernels)
else()
  set(ONNX_LIGHT_CPU_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
  set(ONNX_LIGHT_CPU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(ONNX_LIGHT_CPU_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(ONNX_LIGHT_CPU_INSTALL OFF CACHE BOOL "" FORCE)
  set(ONNX_LIGHT_CPU_WITH_ONNX_LIGHT ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    onnx_light_cpu
    URL "https://github.com/xadupre/onnx-light-cpu/archive/refs/tags/${ONNX_LIGHT_CPU_VERSION}.tar.gz"
    URL_HASH "SHA256=7d30542c1fa829397f1fd6125700223f14c987b792a2337f94a414528e91b93c"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(onnx_light_cpu)
  set_target_properties(lib_onnx_light_cpu_backend_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

add_library(onnx_light_viewer SHARED
  native/addon.cc
  native/model.cc
  native/model_io.cc
  native/pipeline.cc
  native/model_storage.cc
  native/model_tensors.cc
  native/model_serialization.cc
  native/fusion.cc
  native/model_diff.cc
  native/graph_analysis.cc
  native/memory_profile.cc
  native/model_dimensions.cc
  native/graph_snapshot.cc
  native/tensor_preview.cc
  native/tensor_statistics.cc
  native/run.cc
  ${CMAKE_JS_SRC}
)
target_compile_features(onnx_light_viewer PRIVATE cxx_std_20)
target_compile_definitions(onnx_light_viewer PRIVATE
  NAPI_VERSION=8
  ONNX_LIGHT_VERSION="${ONNX_LIGHT_VERSION}"
)
target_include_directories(onnx_light_viewer PRIVATE ${CMAKE_JS_INC})
target_link_libraries(onnx_light_viewer PRIVATE
  onnx_light::lib_onnx_op onnx_light::lib_onnx_shape
  onnx_light::lib_onnx_patterns
  onnx_light::lib_onnx_manipulations
  onnx_light::lib_onnx_lib
  onnx_light::lib_onnx_kernels
  lib_onnx_light_cpu_kernels
  onnx_light::lib_onnx_backend_test ${CMAKE_JS_LIB}
)
set(_output "${CMAKE_CURRENT_SOURCE_DIR}/dist/native")
set_target_properties(onnx_light_viewer PROPERTIES
  PREFIX ""
  SUFFIX ".node"
  LIBRARY_OUTPUT_DIRECTORY "${_output}"
  LIBRARY_OUTPUT_DIRECTORY_RELEASE "${_output}"
  RUNTIME_OUTPUT_DIRECTORY "${_output}"
  RUNTIME_OUTPUT_DIRECTORY_RELEASE "${_output}"
)
# Remove only SDK libraries staged by the previous SDK selection.
set(_sdk_selection "${ONNX_LIGHT_VIEWER_USE_LOCAL_SDK}:${ONNX_LIGHT_VIEWER_SDK_VERSION}")
file(GLOB _sdk_manifests "${CMAKE_CURRENT_BINARY_DIR}/local-sdk-runtime-*.txt")
if(NOT "${ONNX_LIGHT_VIEWER_STAGED_SDK_SELECTION}" STREQUAL "${_sdk_selection}")
  foreach(_manifest IN LISTS _sdk_manifests)
    file(STRINGS "${_manifest}" _staged_libraries)
    foreach(_library IN LISTS _staged_libraries)
      get_filename_component(_name "${_library}" NAME)
      file(REMOVE "${_output}/${_name}")
    endforeach()
    file(REMOVE "${_manifest}")
  endforeach()
endif()
set(ONNX_LIGHT_VIEWER_STAGED_SDK_SELECTION "${_sdk_selection}" CACHE INTERNAL "Staged SDK selection" FORCE)
if(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK OR ONNX_LIGHT_VIEWER_SDK_VERSION)
  if(APPLE)
    set_property(TARGET onnx_light_viewer PROPERTY INSTALL_RPATH "@loader_path")
  elseif(UNIX)
    set_property(TARGET onnx_light_viewer PROPERTY INSTALL_RPATH "$ORIGIN")
  endif()
  set_property(TARGET onnx_light_viewer PROPERTY BUILD_WITH_INSTALL_RPATH TRUE)
  foreach(_runtime IN ITEMS
      onnx_light::lib_onnx_core onnx_light::lib_onnx_manipulations
      onnx_light::lib_onnx_lib onnx_light::lib_onnx_op
      onnx_light::lib_onnx_shape onnx_light::lib_onnx_patterns
      onnx_light::lib_onnx_kernels onnx_light::lib_onnx_backend_test
      onnx_proto::lib_onnx_proto onnx_threads::lib_onnx_threads)
    get_target_property(_runtime_type ${_runtime} TYPE)
    if(_runtime_type STREQUAL "SHARED_LIBRARY")
      list(APPEND _sdk_runtime "$<TARGET_FILE:${_runtime}>")
    endif()
  endforeach()
  if(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK)
    foreach(_runtime IN ITEMS "${_cpu_kernels}" "${_cpu_compute}")
      if(_runtime MATCHES "\\.(so(\\.[0-9]+)*|dylib|dll)$")
        list(APPEND _sdk_runtime "${_runtime}")
      endif()
    endforeach()
  else()
    foreach(_runtime IN ITEMS onnx_light_cpu::lib_onnx_light_cpu_kernels onnx_light_cpu::ml_cpu_compute)
      if(TARGET ${_runtime})
        get_target_property(_runtime_type ${_runtime} TYPE)
        if(_runtime_type STREQUAL "SHARED_LIBRARY")
          list(APPEND _sdk_runtime "$<TARGET_FILE:${_runtime}>")
        endif()
      endif()
    endforeach()
  endif()
  if(_sdk_runtime)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/local-sdk-runtime-$<CONFIG>.txt"
      CONTENT "$<JOIN:${_sdk_runtime},\n>\n")
    add_custom_target(stage_sdk_runtime
      COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:onnx_light_viewer>"
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        ${_sdk_runtime} "$<TARGET_FILE_DIR:onnx_light_viewer>"
      VERBATIM)
    add_dependencies(onnx_light_viewer stage_sdk_runtime)
  endif()
endif()
if(MSVC)
  set_property(TARGET onnx_light_viewer PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
  target_compile_options(onnx_light_viewer PRIVATE /EHsc /W4)
  if(CMAKE_JS_NODELIB_DEF AND CMAKE_JS_NODELIB_TARGET)
    execute_process(
      COMMAND "${CMAKE_AR}" "/def:${CMAKE_JS_NODELIB_DEF}" "/out:${CMAKE_JS_NODELIB_TARGET}" ${CMAKE_STATIC_LINKER_FLAGS}
      COMMAND_ERROR_IS_FATAL ANY
    )
  endif()
else()
  target_compile_options(onnx_light_viewer PRIVATE -Wall -Wextra -Werror)
endif()

add_library(test_locale SHARED test/locale-addon.cc ${CMAKE_JS_SRC})
target_compile_features(test_locale PRIVATE cxx_std_20)
target_include_directories(test_locale PRIVATE ${CMAKE_JS_INC})
target_link_libraries(test_locale PRIVATE ${CMAKE_JS_LIB})
set_target_properties(test_locale PROPERTIES PREFIX "" SUFFIX ".node")
if(MSVC)
  set_property(TARGET test_locale PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
  target_compile_options(test_locale PRIVATE /EHsc)
endif()

add_library(test_model_storage SHARED test/model-storage-addon.cc native/model_tensors.cc ${CMAKE_JS_SRC})
target_compile_features(test_model_storage PRIVATE cxx_std_20)
target_include_directories(test_model_storage PRIVATE ${CMAKE_JS_INC})
target_link_libraries(test_model_storage PRIVATE
  onnx_light::lib_onnx_op onnx_light::lib_onnx_shape onnx_light::lib_onnx_patterns
  onnx_light::lib_onnx_kernels ${CMAKE_JS_LIB})
set_target_properties(test_model_storage PROPERTIES PREFIX "" SUFFIX ".node")
if(MSVC)
  set_property(TARGET test_model_storage PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
  target_compile_options(test_model_storage PRIVATE /EHsc)
endif()

file(MAKE_DIRECTORY "${_output}")
if(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK)
  configure_file("${onnx_light_cpp_SOURCE_DIR}/LICENSE" "${_output}/onnx-light.LICENSE" COPYONLY)
elseif(ONNX_LIGHT_VIEWER_SDK_VERSION)
  onnx_light_viewer_download_license("onnx-light" "${ONNX_LIGHT_VERSION}"
    "LICENSE" "${_output}/onnx-light.LICENSE")
else()
  file(DOWNLOAD
    "https://raw.githubusercontent.com/xadupre/onnx-light/${ONNX_LIGHT_VERSION}/LICENSE"
    "${_output}/onnx-light.LICENSE"
    EXPECTED_HASH "SHA256=d495ab111fc496d1cd0291b4451da584d15c64b8af0895655e9fa52f801ea2c4"
  )
endif()
configure_file(node_modules/node-addon-api/LICENSE.md "${_output}/node-addon-api.LICENSE" COPYONLY)
if(ONNX_LIGHT_VIEWER_SDK_VERSION)
  onnx_light_viewer_download_license("onnx-light-cpu" "${ONNX_LIGHT_CPU_VERSION}"
    "LICENSE" "${_output}/onnx-light-cpu.LICENSE")
  onnx_light_viewer_download_license("onnx-light-cpu" "${ONNX_LIGHT_CPU_VERSION}"
    "ml_cpu_compute/LICENSE" "${_output}/ml-cpu-compute.LICENSE")
else()
  configure_file("${onnx_light_cpu_SOURCE_DIR}/LICENSE" "${_output}/onnx-light-cpu.LICENSE" COPYONLY)
  configure_file("${onnx_light_cpu_SOURCE_DIR}/ml_cpu_compute/LICENSE" "${_output}/ml-cpu-compute.LICENSE" COPYONLY)
endif()
file(COPY "${onnx_light_cpp_SOURCE_DIR}/share/licenses/" DESTINATION "${_output}/licenses")
