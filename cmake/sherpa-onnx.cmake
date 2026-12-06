# Resolve sherpa-onnx for sherpa-plugins.
#
# Compilation uses the vendored C API header; the shared libraries are dlopened,
# never linked into the plugin. Runtime resolution, in precedence order:
#   1. SHERPA_ONNX_DIR: an existing install with lib/ (fully offline).
#   2. score + OSSIA_USE_SYSTEM_LIBRARIES: build pinned sherpa and the local
#      phonemizer against the actual system ONNX Runtime.
#   3. SHERPA_ONNX_FETCH_LIBS: download the matching prebuilt release.
#
# Exposes sherpa::headers, SHERPA_SUPPORT_FILES, SHERPA_ORT_SUPPORT_FILES and,
# for a generated runtime, SHERPA_RUNTIME_TARGET (build/install dependency).
# Only standalone packages bundle ONNX Runtime; score uses its host runtime.
# Missing optional prebuilts warn; SHERPA_ONNX_REQUIRE_LIBS makes them fatal.

set(SHERPA_ONNX_DIR "" CACHE PATH
    "Existing sherpa-onnx install (with lib/); takes precedence over automatic runtime resolution.")
# A k2-fsa/sherpa-onnx release ("1.13.8"), or <last release>-<commit> for an
# unreleased master snapshot ("1.13.8-a63f821"): the prebuilt workflow checks out
# v<release> or <commit> accordingly. The pinned snapshot is the first with the
# espeak-ng-free TTS frontend (k2-fsa/sherpa-onnx#4055), which we complete with
# phonemizer/ in this repo.
set(SHERPA_ONNX_VERSION "1.13.8-a63f821" CACHE STRING "sherpa-onnx version (matches the vendored header)")
if(AVND_ADDON_SCORE)
  set(_sherpa_fetch_default ON)
else()
  set(_sherpa_fetch_default OFF)
endif()
set(SHERPA_ONNX_FETCH_LIBS ${_sherpa_fetch_default} CACHE BOOL
    "Download a prebuilt sherpa-onnx release to obtain the runtime libraries")

# A deployment build is the one case where missing runtime libraries are fatal:
# the package would install a plugin whose every object reports unavailable, and
# nothing downstream would notice. Ordinary dev/CI builds keep configuring.
if(SCORE_DEPLOYMENT_BUILD)
  set(_sherpa_require_default ON)
else()
  set(_sherpa_require_default OFF)
endif()
set(SHERPA_ONNX_REQUIRE_LIBS ${_sherpa_require_default} CACHE BOOL
    "Fail configuration when the sherpa-onnx runtime libraries cannot be located")

# The onnxruntime the prebuilt libsherpa-onnx-c-api is linked against. Must be the
# release ossia score deploys (ONNXRUNTIME_VERSION in score-addon-onnx's
# cmake/onnxruntime.cmake), or its library cannot bind to it. One version on every
# platform: score-addon-onnx and the prebuilt workflow both take it from ossia/sdk's
# onnxruntime-<version>-<platform>.tar.xz, which also exists for Intel Macs.
set(SHERPA_ONNXRUNTIME_VERSION "1.32.0" CACHE STRING
    "onnxruntime version the prebuilt sherpa-onnx links (must match ossia score)")
set(SHERPA_ONNXRUNTIME_API_VERSION "32" CACHE STRING
    "ORT_API_VERSION of SHERPA_ONNXRUNTIME_VERSION")
# The ossia/sdk release .github/workflows/sherpa-prebuilt.yml takes that onnxruntime
# from: the same as OSSIA_SDK_RELEASE in score-addon-onnx's cmake/onnxruntime.cmake.
# Not used by the build itself.
# TODO: set to the first ossia/sdk release carrying the 1.32.0 assets (ossia/sdk#62).
set(SHERPA_ONNXRUNTIME_SDK_RELEASE "sdk46")

set(_sherpa_macos_x64 0)
if(APPLE)
  if(CMAKE_OSX_ARCHITECTURES MATCHES ".*x86.*")
    set(_sherpa_macos_x64 1)
  elseif(NOT CMAKE_OSX_ARCHITECTURES
         AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(_sherpa_macos_x64 1)
  endif()
endif()

set(_sherpa_ort_version "${SHERPA_ONNXRUNTIME_VERSION}")
set(_sherpa_ort_api "${SHERPA_ONNXRUNTIME_API_VERSION}")

# --- Agreement with score-addon-onnx --------------------------------------------
# score-addon-onnx is the addon that actually brings onnxruntime into score (its
# cmake/onnxruntime.cmake fetches it under the FetchContent name `onnxruntime` and
# installs it), and the one we bind to at run time. Its ONNXRUNTIME_VERSION is a
# directory-scope variable, so a sibling addon cannot read it -- but FetchContent
# properties are global, and the package it fetched says which release will really
# be in the process: VERSION_NUMBER (written by score-addon-onnx), else the
# ORT_API_VERSION of its header. Cross-check against it: sherpa's imported
# OrtGetApiBase carries the symbol version of the release it was BUILT against
# (OrtGetApiBase@VERS_<x> on Linux), so a host on a different release can leave it
# unable to bind -- the objects then report unavailable, silently, at run time.
# Advisory only, and skipped when score-addon-onnx has not been configured yet
# (addons are configured in directory order, score-addon-onnx before this one).
if(AVND_ADDON_SCORE AND NOT OSSIA_USE_SYSTEM_LIBRARIES)
  include(FetchContent)
  FetchContent_GetProperties(onnxruntime)
  set(_sherpa_host_ort_dir "${onnxruntime_SOURCE_DIR}")
  if(NOT _sherpa_host_ort_dir)
    set(_sherpa_host_ort_dir "${CMAKE_BINARY_DIR}/_deps/onnxruntime-src")
  endif()
  set(_sherpa_host_ort "")
  set(_sherpa_want "")
  if(EXISTS "${_sherpa_host_ort_dir}/VERSION_NUMBER")
    file(READ "${_sherpa_host_ort_dir}/VERSION_NUMBER" _sherpa_host_ort)
    string(STRIP "${_sherpa_host_ort}" _sherpa_host_ort)
    set(_sherpa_want "${_sherpa_ort_version}")
  elseif(EXISTS "${_sherpa_host_ort_dir}/include/onnxruntime_c_api.h")
    file(STRINGS "${_sherpa_host_ort_dir}/include/onnxruntime_c_api.h" _sherpa_host_ort
         REGEX "^#define[ \t]+ORT_API_VERSION[ \t]+[0-9]+")
    string(REGEX REPLACE ".*ORT_API_VERSION[ \t]+([0-9]+).*" "API \\1"
           _sherpa_host_ort "${_sherpa_host_ort}")
    set(_sherpa_want "API ${_sherpa_ort_api}")
  endif()
  if(_sherpa_host_ort AND NOT _sherpa_host_ort STREQUAL _sherpa_want)
    message(WARNING
        "sherpa-plugins: onnxruntime version mismatch. score deploys "
        "${_sherpa_host_ort} (score-addon-onnx), the prebuilt sherpa-onnx here is "
        "built against ${_sherpa_want}. sherpa's library may not bind to "
        "score's copy, in which case every sherpa object reports unavailable. Set "
        "SHERPA_ONNXRUNTIME_VERSION (+ SHERPA_ONNXRUNTIME_API_VERSION) to match "
        "ONNXRUNTIME_VERSION in score-addon-onnx/cmake/onnxruntime.cmake and "
        "publish the matching prebuilt release.")
  endif()
endif()

# The release holding the prebuilt archives (.github/workflows/sherpa-prebuilt.yml
# publishes them):
#   prebuilt-v<sherpa>-ort<onnxruntime>  one per version pair, never rebuilt: the
#                                        default.
#   v<x.y.z>                             the addon's own release: a source package
#                                        made from that tag says so in
#                                        cmake/sherpa-onnx-prebuilt-tag.txt
#                                        (written by release.sh)
#   prebuilt-continuous                  the latest build from main
# A tag that has no archives (yet: they take a while to build after the tag is
# pushed) falls back to the version-pair release.
set(_sherpa_pair_tag "prebuilt-v${SHERPA_ONNX_VERSION}-ort${SHERPA_ONNXRUNTIME_VERSION}")
set(_sherpa_default_tag "${_sherpa_pair_tag}")
if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/sherpa-onnx-prebuilt-tag.txt")
  file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/sherpa-onnx-prebuilt-tag.txt"
       _sherpa_default_tag LIMIT_COUNT 1)
endif()
set(SHERPA_ONNX_PREBUILT_TAG "${_sherpa_default_tag}"
    CACHE STRING "Release tag holding the prebuilt sherpa-onnx C API archives")

# Resolve the system runtime before emitting the loader's API/version checks.
set(SHERPA_RUNTIME_TARGET "")
if(AVND_ADDON_SCORE AND OSSIA_USE_SYSTEM_LIBRARIES AND NOT SHERPA_ONNX_DIR)
  include("${CMAKE_CURRENT_LIST_DIR}/sherpa-onnx-system.cmake")
endif()

# --- Headers: always the vendored copy. No runtime link dependency. ---
add_library(sherpa_headers INTERFACE)
target_include_directories(sherpa_headers INTERFACE
    "${CMAKE_CURRENT_LIST_DIR}/../3rdparty/sherpa-onnx/include"
    "${CMAKE_CURRENT_LIST_DIR}/../phonemizer/include")
target_compile_definitions(sherpa_headers INTERFACE
    SHERPA_PLUGINS_ORT_API_VERSION=${_sherpa_ort_api}
    SHERPA_PLUGINS_ORT_VERSION="${_sherpa_ort_version}")
if(SHERPA_RUNTIME_TARGET)
  target_compile_definitions(sherpa_headers INTERFACE
    SHERPA_PLUGINS_ORT_LIBRARY_NAME="${_sherpa_system_ort_name}")
endif()
add_library(sherpa::headers ALIAS sherpa_headers)

# --- Runtime libraries (optional): only needed to run/package the modules. ---
set(_sherpa_root "")
if(SHERPA_ONNX_DIR)
  set(_sherpa_root "${SHERPA_ONNX_DIR}")
elseif(NOT SHERPA_RUNTIME_TARGET AND SHERPA_ONNX_FETCH_LIBS)
  # Prebuilt C-API libraries produced by .github/workflows/sherpa-prebuilt.yml and
  # published to this repo's releases (see SHERPA_ONNX_PREBUILT_TAG above). Each
  # archive's root is include/ + lib/ (+ bin/ on Windows).
  if(WIN32)
    set(_triplet "windows-x64")
    set(_ext "zip")
  elseif(APPLE)
    if(_sherpa_macos_x64)
      set(_triplet "macos-x64")
    else()
      set(_triplet "macos-arm64")
    endif()
    set(_ext "tar.gz")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64.*|arm64")
    set(_triplet "linux-arm64")
    set(_ext "tar.gz")
  else()
    set(_triplet "linux-x64")
    set(_ext "tar.gz")
  endif()
  set(_sherpa_tags "${SHERPA_ONNX_PREBUILT_TAG}")
  if(NOT SHERPA_ONNX_PREBUILT_TAG STREQUAL _sherpa_pair_tag)
    list(APPEND _sherpa_tags "${_sherpa_pair_tag}")
  endif()

  # Downloaded by hand rather than through FetchContent: FetchContent turns any
  # download failure into a FATAL_ERROR, and this addon is configured as part of
  # score -- a release that has not been published yet (or an offline machine)
  # must not take the entire score configure down with it. The stamp carries the
  # tag so a version bump re-downloads and a reconfigure does not.
  set(_sherpa_dl "${CMAKE_BINARY_DIR}/_deps/sherpa_onnx-prebuilt")
  set(_sherpa_tried "")
  foreach(_sherpa_tag IN LISTS _sherpa_tags)
    set(_sherpa_url
        "https://github.com/sat-mtl/sherpa-plugins/releases/download/${_sherpa_tag}/sherpa-onnx-cabi-${_triplet}.${_ext}")
    set(_sherpa_tree "${_sherpa_dl}/${_sherpa_tag}")
    set(_sherpa_stamp "${_sherpa_tree}/.extracted")
    if(EXISTS "${_sherpa_stamp}")
      break()
    endif()
    set(_sherpa_archive "${_sherpa_dl}/sherpa-onnx-cabi-${_triplet}.${_ext}")
    message(STATUS "sherpa-plugins: downloading ${_sherpa_url}")
    file(DOWNLOAD "${_sherpa_url}" "${_sherpa_archive}"
         STATUS _sherpa_dl_status TLS_VERIFY ON)
    list(GET _sherpa_dl_status 0 _sherpa_dl_code)
    # file(ARCHIVE_EXTRACT) is fatal on a malformed archive, which would put us
    # back to taking score's configure down; treat a zero-byte body (what a failed
    # download leaves behind) as a failed download instead of feeding it in.
    set(_sherpa_dl_size 0)
    if(EXISTS "${_sherpa_archive}")
      file(SIZE "${_sherpa_archive}" _sherpa_dl_size)
    endif()
    if(_sherpa_dl_size EQUAL 0)
      set(_sherpa_dl_code 22)
      set(_sherpa_dl_status "22;\"empty archive\"")
    endif()
    if(_sherpa_dl_code EQUAL 0)
      file(REMOVE_RECURSE "${_sherpa_tree}")
      file(ARCHIVE_EXTRACT INPUT "${_sherpa_archive}"
           DESTINATION "${_sherpa_tree}")
      file(REMOVE "${_sherpa_archive}")
      file(TOUCH "${_sherpa_stamp}")
      break()
    endif()
    list(GET _sherpa_dl_status 1 _sherpa_dl_message)
    # An empty/partial file is left behind on failure; do not keep it around.
    file(REMOVE "${_sherpa_archive}")
    list(APPEND _sherpa_tried "${_sherpa_url} (${_sherpa_dl_message})")
    message(STATUS "sherpa-plugins: not available: ${_sherpa_url} (${_sherpa_dl_message})")
  endforeach()

  if(NOT EXISTS "${_sherpa_stamp}")
    list(JOIN _sherpa_tried ", " _sherpa_tried)
    set(_sherpa_dl_error
        "sherpa-plugins: could not download the prebuilt sherpa-onnx runtime "
        "libraries: ${_sherpa_tried}. They are published by "
        ".github/workflows/sherpa-prebuilt.yml (on each push to main, and per "
        "tag). Meanwhile, build sherpa-onnx ${SHERPA_ONNX_VERSION} against "
        "onnxruntime ${_sherpa_ort_version}, with BUILD_SHARED_LIBS=ON and "
        "SHERPA_ONNX_ENABLE_C_API=ON, and pass -DSHERPA_ONNX_DIR=<install>.")
    string(JOIN "" _sherpa_dl_error ${_sherpa_dl_error})
    if(SHERPA_ONNX_REQUIRE_LIBS)
      message(FATAL_ERROR "${_sherpa_dl_error}")
    endif()
    message(WARNING
        "${_sherpa_dl_error} Configuring anyway: the plugin builds, but every "
        "sherpa object reports unavailable at run time.")
    set(_sherpa_reported 1)
  endif()
  if(EXISTS "${_sherpa_stamp}")
    set(_sherpa_root "${_sherpa_tree}")
    # The published archives are rooted at include/ + lib/ directly, but tolerate
    # one wrapping directory (the shape `tar czf` gives when handed a directory
    # instead of `.`), so a repackaged asset does not silently resolve to nothing.
    if(NOT IS_DIRECTORY "${_sherpa_root}/lib")
      file(GLOB _sherpa_sub LIST_DIRECTORIES true "${_sherpa_tree}/*")
      foreach(_d IN LISTS _sherpa_sub)
        if(IS_DIRECTORY "${_d}/lib")
          set(_sherpa_root "${_d}")
          break()
        endif()
      endforeach()
    endif()
  endif()
endif()

if(NOT SHERPA_RUNTIME_TARGET)
  set(SHERPA_SUPPORT_FILES "")
  set(SHERPA_ORT_SUPPORT_FILES "")
endif()
if(_sherpa_root)
  if(APPLE)
    file(GLOB _sherpa_all "${_sherpa_root}/lib/*.dylib")
  elseif(WIN32)
    file(GLOB _sherpa_all
         "${_sherpa_root}/lib/*.dll" "${_sherpa_root}/bin/*.dll")
  else()
    file(GLOB _sherpa_all "${_sherpa_root}/lib/*.so*")
  endif()

  foreach(_f IN LISTS _sherpa_all)
    get_filename_component(_n "${_f}" NAME)
    if(_n MATCHES "onnxruntime")
      list(APPEND SHERPA_ORT_SUPPORT_FILES "${_f}")
    else()
      list(APPEND SHERPA_SUPPORT_FILES "${_f}")
    endif()
  endforeach()

  # Keep only the SONAME out of the libonnxruntime.so -> .so.1 -> .so.1.x.y chain,
  # plus its target when it is a link, so a standalone package carries one copy
  # under the name libsherpa-onnx-c-api asks for.
  if(NOT APPLE AND NOT WIN32 AND SHERPA_ORT_SUPPORT_FILES)
    set(_ort_keep "")
    foreach(_f IN LISTS SHERPA_ORT_SUPPORT_FILES)
      get_filename_component(_n "${_f}" NAME)
      if(_n STREQUAL "libonnxruntime.so.1")
        list(APPEND _ort_keep "${_f}")
        if(IS_SYMLINK "${_f}")
          file(REAL_PATH "${_f}" _ort_real)
          list(APPEND _ort_keep "${_ort_real}")
        endif()
      endif()
    endforeach()
    if(_ort_keep)
      set(SHERPA_ORT_SUPPORT_FILES ${_ort_keep})
    endif()
  endif()

  # The dump/standalone introspection executables run at build time and dlopen the
  # library; let them find it in the prebuilt tree. Standalone only -- in a score
  # build the host manages rpath and bundles the libraries itself.
  # include()'d into the top-level scope, so these already land where the
  # CMakeLists that included us can see them -- no PARENT_SCOPE (which would refer
  # above the top level and warn "current scope has no parent").
  if(NOT AVND_ADDON_SCORE)
    list(APPEND CMAKE_BUILD_RPATH   "${_sherpa_root}/lib")
    list(APPEND CMAKE_INSTALL_RPATH "${_sherpa_root}/lib")
  endif()
endif()

# A tree without libsherpa-onnx-c-api in it is as good as no tree at all (a
# mistyped SHERPA_ONNX_DIR, an install built with SHERPA_ONNX_ENABLE_C_API=OFF,
# or a static build): report it the same way rather than silently shipping
# nothing.
if(NOT SHERPA_SUPPORT_FILES)
  set(_sherpa_none
      "sherpa-plugins: no runtime sherpa-onnx libraries located. Objects "
      "compile but report unavailable at run time until libsherpa-onnx-c-api is "
      "found next to the module. Pass -DSHERPA_ONNX_DIR=<install with lib/> (a "
      "BUILD_SHARED_LIBS=ON + SHERPA_ONNX_ENABLE_C_API=ON sherpa build) or "
      "-DSHERPA_ONNX_FETCH_LIBS=ON to run/package.")
  string(JOIN "" _sherpa_none ${_sherpa_none})
  if(SHERPA_ONNX_REQUIRE_LIBS)
    message(FATAL_ERROR "${_sherpa_none}")
  elseif(NOT _sherpa_reported)
    message(STATUS "${_sherpa_none}")
  endif()
endif()
