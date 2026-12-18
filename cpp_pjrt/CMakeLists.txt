cmake_minimum_required(VERSION 3.18)
project(wedetect_pjrt_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED PJRT_INCLUDE_DIR)
  set(PJRT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()

find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
find_package(OpenMP)

add_executable(wedetect_pjrt_runner wedetect_pjrt_runner.cpp)
target_include_directories(wedetect_pjrt_runner PRIVATE "${PJRT_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(wedetect_pjrt_runner PRIVATE -O3 -Wall -Wextra)
target_link_libraries(wedetect_pjrt_runner PRIVATE JPEG::JPEG PNG::PNG ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
  target_link_libraries(wedetect_pjrt_runner PRIVATE OpenMP::OpenMP_CXX)
endif()
