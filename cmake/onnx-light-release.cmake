function(onnx_light_viewer_release_asset_sha256 repository version asset metadata output)
  string(JSON _tag ERROR_VARIABLE _error GET "${metadata}" tag_name)
  if(NOT _error STREQUAL "NOTFOUND" OR NOT _tag STREQUAL version)
    message(FATAL_ERROR "Invalid GitHub release metadata for ${repository} ${version}.")
  endif()
  string(JSON _count ERROR_VARIABLE _error LENGTH "${metadata}" assets)
  if(NOT _error STREQUAL "NOTFOUND")
    message(FATAL_ERROR "GitHub release ${repository} ${version} has invalid asset metadata: ${_error}")
  endif()
  if(_count GREATER 0)
    math(EXPR _last "${_count} - 1")
    foreach(_index RANGE 0 ${_last})
      string(JSON _name ERROR_VARIABLE _error GET "${metadata}" assets ${_index} name)
      if(NOT _error STREQUAL "NOTFOUND")
        message(FATAL_ERROR "GitHub release ${repository} ${version} has invalid asset metadata: ${_error}")
      endif()
      if(_name STREQUAL asset)
        string(JSON _digest ERROR_VARIABLE _error GET "${metadata}" assets ${_index} digest)
        string(LENGTH "${_digest}" _digest_length)
        if(NOT _error STREQUAL "NOTFOUND" OR
           NOT _digest MATCHES "^sha256:[0-9a-fA-F]+$" OR
           NOT _digest_length EQUAL 71)
          message(FATAL_ERROR "GitHub release asset ${repository} ${version}/${asset} has no valid SHA256 digest.")
        endif()
        string(SUBSTRING "${_digest}" 7 -1 _sha256)
        string(TOLOWER "${_sha256}" _sha256)
        set(${output} "${_sha256}" PARENT_SCOPE)
        return()
      endif()
    endforeach()
  endif()
  message(FATAL_ERROR "GitHub release ${repository} ${version} does not contain ${asset}.")
endfunction()

function(onnx_light_viewer_release_sha256 repository version asset output)
  if(version STREQUAL "0.2.13")
    set(_pinned_assets
      "onnx-light/onnx-light-cpp-linux-aarch64.tar.gz=148e5dd9502e964f01ad7ae124e0e5de36de6d66b47c6e1d63e9241de647897f"
      "onnx-light/onnx-light-cpp-linux-x86_64.tar.gz=a4c43a24fae90af9559a64eb8b937b8091f8bfbddf06b1fa95a90def8026a53e"
      "onnx-light/onnx-light-cpp-macos-universal2.tar.gz=273347284d65b15c495cbb1d6539ae4b5ff12b3c19b9600fc42952febec607f8"
      "onnx-light/onnx-light-cpp-windows-AMD64.zip=1d021c75e9354380b44084bd14ccc75f3e639c290da6301166a93391bfc7fdea"
      "onnx-light/onnx-light-cpp-windows-ARM64.zip=1b3caf1f39b60c58baa7d20fb3117618cdd47900efe900b482e089263c638b3a"
      "onnx-light-cpu/onnx-light-cpu-cpp-linux-aarch64.tar.gz=1e968f86d199e6135e182bba042cb3302a47e9df3e98363c49d5c70620fd83f3"
      "onnx-light-cpu/onnx-light-cpu-cpp-linux-x86_64.tar.gz=9ebd26b0051bbf083d6e76bb4271786801c55447f70832716f66dd8c5a0c7cf7"
      "onnx-light-cpu/onnx-light-cpu-cpp-macos-universal2.tar.gz=f79da0410340c3af14c2c58ad2b5920ec3bf8ded4d5e5465abd69584b184f6df"
      "onnx-light-cpu/onnx-light-cpu-cpp-windows-AMD64.zip=7859d4e886689a68b780b2d9fb9ea917a041551ed02b875bb7eac3081f7c4169"
      "onnx-light-cpu/onnx-light-cpu-cpp-windows-ARM64.zip=03f4c6f441f20323d876679b7954be45b3ea4bb933be7106aeba2e847b77a259")
    foreach(_entry IN LISTS _pinned_assets)
      string(REPLACE "=" ";" _parts "${_entry}")
      list(GET _parts 0 _pinned_asset)
      if(_pinned_asset STREQUAL "${repository}/${asset}")
        list(GET _parts 1 _sha256)
        set(${output} "${_sha256}" PARENT_SCOPE)
        return()
      endif()
    endforeach()
  endif()

  string(REPLACE "-" "_" _repository_key "${repository}")
  string(TOUPPER "${_repository_key}" _repository_key)
  set(_key_var "ONNX_LIGHT_VIEWER_${_repository_key}_RELEASE_KEY")
  set(_hash_var "ONNX_LIGHT_VIEWER_${_repository_key}_RELEASE_SHA256")
  set(_key "${version}/${asset}")
  if(DEFINED ${_key_var} AND DEFINED ${_hash_var} AND "${${_key_var}}" STREQUAL "${_key}")
    set(${output} "${${_hash_var}}" PARENT_SCOPE)
    return()
  endif()

  set(_url "https://api.github.com/repos/xadupre/${repository}/releases/tags/${version}")
  set(_metadata_file "${CMAKE_BINARY_DIR}/${repository}-release.json")
  file(DOWNLOAD "${_url}" "${_metadata_file}" TLS_VERIFY ON
    HTTPHEADER "User-Agent: onnx-light-viewer" STATUS _status)
  list(GET _status 0 _status_code)
  list(GET _status 1 _status_message)
  if(NOT _status_code EQUAL 0)
    message(FATAL_ERROR "Cannot retrieve GitHub release ${repository} ${version} (${_url}): ${_status_message}")
  endif()

  file(READ "${_metadata_file}" _metadata)
  onnx_light_viewer_release_asset_sha256("${repository}" "${version}" "${asset}" "${_metadata}" _sha256)
  set(${_key_var} "${_key}" CACHE INTERNAL "SDK release asset" FORCE)
  set(${_hash_var} "${_sha256}" CACHE INTERNAL "SDK release asset SHA256" FORCE)
  set(${output} "${_sha256}" PARENT_SCOPE)
endfunction()

function(onnx_light_viewer_download_license repository version file destination)
  set(_url "https://raw.githubusercontent.com/xadupre/${repository}/${version}/${file}")
  file(DOWNLOAD "${_url}" "${destination}" TLS_VERIFY ON STATUS _status)
  list(GET _status 0 _status_code)
  list(GET _status 1 _status_message)
  if(NOT _status_code EQUAL 0)
    message(FATAL_ERROR "Cannot retrieve ${repository} ${version}/${file} (${_url}): ${_status_message}")
  endif()
endfunction()
