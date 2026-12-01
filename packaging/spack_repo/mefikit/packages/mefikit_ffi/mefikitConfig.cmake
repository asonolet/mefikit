# CMake package for the mefikit C++ bindings installed by Spack.
#
# Usage:
#   find_package(mefikit CONFIG REQUIRED)
#   target_link_libraries(my_app PRIVATE mefikit::mefikit)

get_filename_component(_mefikit_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

find_library(MEFIKIT_FFI_SHARED
  NAMES mefikit_ffi
  PATHS "${_mefikit_prefix}/lib"
  NO_DEFAULT_PATH)
find_library(MEFIKIT_FFI_GLUE
  NAMES mefikit_cxx_glue
  PATHS "${_mefikit_prefix}/lib"
  NO_DEFAULT_PATH)

if(NOT MEFIKIT_FFI_SHARED OR NOT MEFIKIT_FFI_GLUE)
  message(FATAL_ERROR
    "mefikit-ffi is incomplete: expected libmefikit_ffi and libmefikit_cxx_glue "
    "under ${_mefikit_prefix}/lib")
endif()

if(NOT TARGET mefikit::mefikit)
  add_library(mefikit::mefikit INTERFACE IMPORTED)
  set_target_properties(mefikit::mefikit PROPERTIES
    INTERFACE_COMPILE_FEATURES "cxx_std_17"
    INTERFACE_INCLUDE_DIRECTORIES "${_mefikit_prefix}/include"
    INTERFACE_LINK_LIBRARIES "${MEFIKIT_FFI_GLUE};${MEFIKIT_FFI_SHARED}")
endif()

unset(_mefikit_prefix)
