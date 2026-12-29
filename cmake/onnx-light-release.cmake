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
  if(version STREQUAL "0.3.0")
    set(_pinned_assets
      "onnx-light/onnx-light-cpp-linux-aarch64.tar.gz=9ef1cdfe353f62ede0cecdef77c9177764a1493dde710f5a9a00fd8f0e8c1a99"
      "onnx-light/onnx-light-cpp-linux-x86_64.tar.gz=4a22a1a95260526cef6132266e3d36bed28ae5f9effb9362c8caae3aa9d2beb2"
      "onnx-light/onnx-light-cpp-macos-universal2.tar.gz=74435d215127a40501cfe9c29efdc54210291a44cc96f747ddd3d05bdfcbca41"
      "onnx-light/onnx-light-cpp-windows-AMD64.zip=80f15d3d88cb590eaa855b46deb72bd236f6b9d9c1c4f57c6b0a3a5e07b2c030"
      "onnx-light/onnx-light-cpp-windows-ARM64.zip=3f9ec1f7e32ea09663ff9d6d9fa9698074a63eea2937b1d056d83ddd8819cac5"
      "onnx-light-cpu/onnx-light-cpu-cpp-linux-aarch64.tar.gz=bee61eb751a42f61b033538d1c45d167338b4c802c2d9ac84a8be37d535f9572"
      "onnx-light-cpu/onnx-light-cpu-cpp-linux-x86_64.tar.gz=ecb0ccf5d8269fbbc02344242dfe0cd827f41dfd47318968a5425b9c033fbff3"
      "onnx-light-cpu/onnx-light-cpu-cpp-macos-universal2.tar.gz=4c2eb9500f9efb403d79de25a7fd5ef8cdf2265a7e0f88dcbd9aac4b1bfb7152"
      "onnx-light-cpu/onnx-light-cpu-cpp-windows-AMD64.zip=b7a4156655ae113982ee698c63c4197d5975c975f854faee8ff81f9a63cbc5a7"
      "onnx-light-cpu/onnx-light-cpu-cpp-windows-ARM64.zip=c04ea1f8da0698397ab730289fc132b6647a94665cc0d4077b3ee74a6220f1c3")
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
