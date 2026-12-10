# armctrl：9-DoF differential IK（DLS / QP）的 C++ 实时版本，和 controllers/{dls,qp}.py 逐 tick 等价。
#
#   cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$HOME/arm-env/bin/python
#   cmake --build cpp/build -j
#
# 依赖：Eigen / pybind11 / DAQP 都用 FetchContent 拉（版本固定）；MuJoCo 默认用 Python 里 pip 装的那份
# （wheel 自带 include/ 和 libmujoco），保证 C++ 和 Python 是同一个 MuJoCo。也可以 -DMUJOCO_DIR=<release 根目录>。
cmake_minimum_required(VERSION 3.18)
project(armctrl LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

option(ARMCTRL_BUILD_PYTHON "pybind11 模块 armctrl_cpp" ON)
option(ARMCTRL_BUILD_BENCH "bench_tick（纯 C++ 计时）" ON)
option(ARMCTRL_NATIVE "针对本机 CPU 优化（-march/-mcpu=native）" OFF)
set(MUJOCO_DIR "" CACHE PATH "MuJoCo 根目录（include/mujoco/*.h + lib/）。空 = 用 Python 的 mujoco 包")

include(FetchContent)

# ---------------------------------------------------------------- Python（找 mujoco 包 + pybind11）
if(ARMCTRL_BUILD_PYTHON)
  find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
elseif(NOT MUJOCO_DIR)
  find_package(Python 3.8 REQUIRED COMPONENTS Interpreter)
endif()

# ---------------------------------------------------------------- MuJoCo
if(MUJOCO_DIR)
  find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h PATHS "${MUJOCO_DIR}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(MUJOCO_LIBRARY NAMES mujoco PATHS "${MUJOCO_DIR}/lib" "${MUJOCO_DIR}" NO_DEFAULT_PATH REQUIRED)
else()
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import mujoco, os; print(os.path.dirname(mujoco.__file__)); print(mujoco.__version__)"
    OUTPUT_VARIABLE _mj_out RESULT_VARIABLE _mj_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _mj_rc EQUAL 0)
    message(FATAL_ERROR "找不到 Python 的 mujoco 包（${Python_EXECUTABLE}）。pip install mujoco，或者给 -DMUJOCO_DIR=")
  endif()
  string(REPLACE "\n" ";" _mj_out "${_mj_out}")
  list(GET _mj_out 0 _mj_pkg)
  list(GET _mj_out 1 MUJOCO_PY_VERSION)
  set(MUJOCO_INCLUDE_DIR "${_mj_pkg}/include")
  # macOS: libmujoco.X.Y.Z.dylib；Linux: libmujoco.so.X.Y.Z
  file(GLOB _mj_libs "${_mj_pkg}/libmujoco*${CMAKE_SHARED_LIBRARY_SUFFIX}*")
  if(NOT _mj_libs OR NOT EXISTS "${MUJOCO_INCLUDE_DIR}/mujoco/mujoco.h")
    message(FATAL_ERROR "mujoco 包 ${_mj_pkg} 里没有 include/ 或 libmujoco，请改用 -DMUJOCO_DIR=<MuJoCo release>")
  endif()
  list(GET _mj_libs 0 MUJOCO_LIBRARY)
  message(STATUS "MuJoCo ${MUJOCO_PY_VERSION}（来自 Python 包）: ${MUJOCO_LIBRARY}")
endif()
get_filename_component(MUJOCO_LIB_DIR "${MUJOCO_LIBRARY}" DIRECTORY)
get_filename_component(MUJOCO_LIB_NAME "${MUJOCO_LIBRARY}" NAME)

add_library(armctrl_mujoco SHARED IMPORTED)
set_target_properties(armctrl_mujoco PROPERTIES
  IMPORTED_LOCATION "${MUJOCO_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_INCLUDE_DIR}")

# pip wheel 的 dylib install name 是 @rpath/mujoco.framework/...，而 Python 的 mujoco 用 @rpath/libmujoco.X.dylib
# 加载同一个文件。链接后把引用改成后者，这样 Python 进程里只会有一份 libmujoco。
set(_mj_fix_install_name "")
if(APPLE)
  execute_process(COMMAND otool -D "${MUJOCO_LIBRARY}" OUTPUT_VARIABLE _mj_id OUTPUT_STRIP_TRAILING_WHITESPACE)
  string(REGEX MATCH "@rpath/[^\n]*" _mj_id "${_mj_id}")
  if(_mj_id AND NOT _mj_id STREQUAL "@rpath/${MUJOCO_LIB_NAME}" AND NOT EXISTS "${MUJOCO_LIB_DIR}/mujoco.framework")
    set(_mj_fix_install_name "${_mj_id}")
  endif()
endif()

function(armctrl_mujoco_runtime tgt)
  set_property(TARGET ${tgt} APPEND PROPERTY BUILD_RPATH "${MUJOCO_LIB_DIR}")
  if(_mj_fix_install_name)
    add_custom_command(TARGET ${tgt} POST_BUILD
      COMMAND install_name_tool -change "${_mj_fix_install_name}" "@rpath/${MUJOCO_LIB_NAME}" "$<TARGET_FILE:${tgt}>"
      COMMAND codesign --force --sign - "$<TARGET_FILE:${tgt}>"
      VERBATIM)
  endif()
endfunction()

# ---------------------------------------------------------------- Eigen 3.4.0（header-only，不跑它的 CMakeLists）
FetchContent_Declare(eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR _header_only)
FetchContent_MakeAvailable(eigen)
add_library(armctrl_eigen INTERFACE)
target_include_directories(armctrl_eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")
target_compile_definitions(armctrl_eigen INTERFACE EIGEN_MPL2_ONLY)

# ---------------------------------------------------------------- DAQP v0.12.0（和 pip 的 daqp 0.12.0 同一版本）
FetchContent_Declare(daqp
  URL https://github.com/darnstrom/daqp/archive/refs/tags/v0.12.0.tar.gz
  URL_HASH SHA256=8d046601f680b3884b4d28dc25b10d73fdb37f9e2773e729014edeb7a3d795f1
  SOURCE_SUBDIR _sources_only)
FetchContent_MakeAvailable(daqp)
set(_daqp_files api avi auxiliary bnb daqp daqp_prox eq_elim factorization hierarchical presolve utils)
list(TRANSFORM _daqp_files PREPEND "${daqp_SOURCE_DIR}/src/")
list(TRANSFORM _daqp_files APPEND ".c")
add_library(armctrl_daqp STATIC ${_daqp_files})
target_include_directories(armctrl_daqp PUBLIC "${daqp_SOURCE_DIR}/include")
# 编译选项和 DAQP 官方 / Python wheel 一样（不开 PROFILING：实时循环里不要计时器）
target_compile_options(armctrl_daqp PRIVATE -O3 -fassociative-math -fno-signed-zeros -fno-trapping-math -w)
if(UNIX AND NOT APPLE)
  target_link_libraries(armctrl_daqp PUBLIC m)
endif()

# ---------------------------------------------------------------- 核心库
add_library(armctrl STATIC
  src/ik_controller.cpp
  src/dls_controller.cpp
  src/qp_controller.cpp)
target_include_directories(armctrl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(armctrl PUBLIC armctrl_mujoco armctrl_eigen PRIVATE armctrl_daqp)
target_compile_options(armctrl PRIVATE -Wall -Wextra)
if(ARMCTRL_NATIVE)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(armctrl PUBLIC -march=native)
  else()
    target_compile_options(armctrl PUBLIC -mcpu=native)
  endif()
endif()

# ---------------------------------------------------------------- pybind11 模块
if(ARMCTRL_BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  FetchContent_Declare(pybind11
    URL https://github.com/pybind/pybind11/archive/refs/tags/v2.13.6.tar.gz
    URL_HASH SHA256=e08cb87f4773da97fa7b5f035de8763abc656d87d5773e62f6da0587d1f0ec20)
  FetchContent_MakeAvailable(pybind11)
  pybind11_add_module(armctrl_cpp python/bindings.cpp)
  target_link_libraries(armctrl_cpp PRIVATE armctrl)
  # 输出到 build 根目录：controllers/_cpp_base.py 在 cpp/build/ 里找它
  set_target_properties(armctrl_cpp PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  armctrl_mujoco_runtime(armctrl_cpp)
endif()

# ---------------------------------------------------------------- 计时
if(ARMCTRL_BUILD_BENCH)
  add_executable(bench_tick bench/bench_tick.cpp bench/alloc_hook.c)
  target_link_libraries(bench_tick PRIVATE armctrl)
  target_compile_definitions(bench_tick PRIVATE
    ARMCTRL_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../models/rizon4s-wrist-9dof-mujoco")
  set_target_properties(bench_tick PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  armctrl_mujoco_runtime(bench_tick)
endif()
