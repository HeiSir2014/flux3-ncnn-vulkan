cmake_policy(SET CMP0091 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

cmake_minimum_required(VERSION 3.10)
project(flux3-ncnn-vulkan)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE release CACHE STRING "Choose the type of build" FORCE)
endif()

set(FLUX3_CORE_SOURCES
    flux3_pipeline.cpp
    flux3_ops.cpp
    flux2_vae.cpp
    edit_input.cpp
    rope_4d.cpp
    time_mod.cpp
    scheduler.cpp
    bpe_tokenizer.cpp
    image_io.cpp
    quant_gemm.cpp
)

add_executable(flux3-ncnn-vulkan main.cpp ${FLUX3_CORE_SOURCES})
add_library(flux3_c SHARED c_api.cpp ${FLUX3_CORE_SOURCES})
target_compile_definitions(flux3_c PRIVATE FLUX3_C_API_EXPORTS)

include(${CMAKE_CURRENT_SOURCE_DIR}/deps_ncnn.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/deps_codec.cmake)

set(FLUX3_LINK_LIBRARIES ncnn ${DEPS_CODEC_LIBRARIES})

target_link_libraries(flux3-ncnn-vulkan ${FLUX3_LINK_LIBRARIES})
target_include_directories(flux3_c PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/deps-install/${CMAKE_INSTALL_INCLUDEDIR}")
target_link_directories(flux3_c PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/deps-install/${CMAKE_INSTALL_LIBDIR}")
foreach(_dep deps-libjpeg-turbo deps-zlib-ng deps-libpng deps-libwebp)
    if(TARGET ${_dep})
        add_dependencies(flux3_c ${_dep})
    endif()
endforeach()
target_link_libraries(flux3_c ${FLUX3_LINK_LIBRARIES})

include(GNUInstallDirs)
install(TARGETS flux3-ncnn-vulkan flux3_c RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
