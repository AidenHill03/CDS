cmake_minimum_required(VERSION 3.15)
project(cdx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # needed for the Python module
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -O3 plus warnings. Deliberately NOT -ffast-math: the escape and NaN guards
# rely on IEEE semantics.
#
# -ffp-contract=off: no fused multiply-add contraction. Without it the result
# of the same arithmetic depends on the target, not the source: AppleClang on
# arm64 contracts by default, and so does GCC (GNU mode) wherever the baseline
# ISA has FMA (Ubuntu 26.04's GCC 15), while x86-64 macOS and MSVC do not.
# Different evaluation forms of one polynomial (the built-in Family formula
# 2*a*b vs CompiledMap's Horner zr*zi + zi*zr) are bit-identical in plain
# IEEE double but not once one side is fused, and the renders and tests that
# compare them (test_rational_pq's BYTE-IDENTICAL acceptance check) then
# differ per platform. Every operation rounds once, as written, everywhere.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  add_compile_options(-O3 -Wall -Wextra -ffp-contract=off)
endif()

# MSVC defines M_PI (used by several tests) only with _USE_MATH_DEFINES.
# /utf-8: read the sources as UTF-8 and keep narrow literals UTF-8. Without it
# MSVC encodes "\u221e" in the ANSI code page (where there is no infinity
# sign), so the bindings' "∞" target never matched what Python sends.
if(MSVC)
  add_compile_definitions(_USE_MATH_DEFINES)
  add_compile_options(/utf-8)
endif()

# ---- core library -----------------------------------------------------------
add_library(cdx_core STATIC src/renderer.cpp src/expr.cpp src/rational.cpp src/roots.cpp src/analysis.cpp src/rational_parser.cpp src/special_polys.cpp src/composed.cpp src/critical_orbits.cpp src/detection.cpp src/forms.cpp src/lyapunov.cpp)
target_include_directories(cdx_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(Threads REQUIRED)
target_link_libraries(cdx_core PUBLIC Threads::Threads)

# ---- C++ tests ----------------------------------------------------------------
add_executable(cdx_test test/test_renderer.cpp)
target_link_libraries(cdx_test PRIVATE cdx_core)

add_executable(cdx_test_expr test/test_expr.cpp)
target_link_libraries(cdx_test_expr PRIVATE cdx_core)

add_executable(cdx_test_rational test/test_rational.cpp)
target_link_libraries(cdx_test_rational PRIVATE cdx_core)

add_executable(cdx_test_roots test/test_roots.cpp)
target_link_libraries(cdx_test_roots PRIVATE cdx_core)

add_executable(cdx_test_custom test/test_custom.cpp)
target_link_libraries(cdx_test_custom PRIVATE cdx_core)

add_executable(cdx_test_analysis test/test_analysis.cpp)
target_link_libraries(cdx_test_analysis PRIVATE cdx_core)

add_executable(cdx_test_rational_parser test/test_rational_parser.cpp)
target_link_libraries(cdx_test_rational_parser PRIVATE cdx_core)

add_executable(cdx_test_rational_pq test/test_rational_pq.cpp)
target_link_libraries(cdx_test_rational_pq PRIVATE cdx_core)

add_executable(cdx_test_rational_params test/test_rational_params.cpp)
target_link_libraries(cdx_test_rational_params PRIVATE cdx_core)

add_executable(cdx_test_special_polys test/test_special_polys.cpp)
target_link_libraries(cdx_test_special_polys PRIVATE cdx_core)

add_executable(cdx_test_composed test/test_composed.cpp)
target_link_libraries(cdx_test_composed PRIVATE cdx_core)

# Measurement tool, not a PASS/FAIL suite -- see its own header comment.
# Diagnoses the Parameter_basin unresolved/slow problem on a Nova-style
# family; prints a report rather than asserting production behavior.
add_executable(cdx_diagnose_parameter_basin test/diagnose_parameter_basin.cpp)
target_link_libraries(cdx_diagnose_parameter_basin PRIVATE cdx_core)

# ---- Python module (optional) ----------------------------------------------
# Enable with:  cmake -B build -DCDX_BUILD_PYTHON=ON
# Requires:     pip install pybind11
option(CDX_BUILD_PYTHON "Build the Python bindings" OFF)

if(CDX_BUILD_PYTHON)
  find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

  # locate pybind11 via the installed Python package
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_FOUND_RC)

  if(NOT PYBIND11_FOUND_RC EQUAL 0)
    message(FATAL_ERROR
      "pybind11 not found. Install it with:  pip install pybind11")
  endif()

  list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
  find_package(pybind11 CONFIG REQUIRED)

  pybind11_add_module(cdx python/bindings.cpp)
  target_link_libraries(cdx PRIVATE cdx_core)
  message(STATUS "Python bindings enabled -> module 'cdx'")
endif()
