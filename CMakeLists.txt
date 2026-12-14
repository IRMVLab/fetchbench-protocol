cmake_minimum_required(VERSION 3.18)
project(fetchbench_core VERSION 2.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(OpenMP)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FCL REQUIRED IMPORTED_TARGET fcl)
# Ubuntu's libfcl-dev ships `-std=c++11` in fcl.pc Cflags, which overrides
# CMAKE_CXX_STANDARD 17 on GCC/Clang when propagated via PkgConfig::FCL.
get_target_property(_fcl_opts PkgConfig::FCL INTERFACE_COMPILE_OPTIONS)
if(_fcl_opts)
    list(FILTER _fcl_opts EXCLUDE REGEX "^-std=")
    set_target_properties(PkgConfig::FCL PROPERTIES INTERFACE_COMPILE_OPTIONS "${_fcl_opts}")
endif()

# Pure C++ core shared library + C ABI (usable from Python 3.8 ig_worker via ctypes AND Python 3.10+ pybind11)
add_library(fetchbench_core SHARED
    cpp/fetchbench_core/fr3_kinematics.cpp
    cpp/fetchbench_core/mesh_loader.cpp
    cpp/fetchbench_core/exact_auditor.cpp
    cpp/fetchbench_core/geometry_ops.cpp
    cpp/fetchbench_core/trajectory.cpp
    cpp/fetchbench_core/c_api.cpp
)

target_include_directories(fetchbench_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)

target_link_libraries(fetchbench_core PUBLIC
    Eigen3::Eigen
    PkgConfig::FCL
    OpenSSL::Crypto
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(fetchbench_core PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(fetchbench_core PRIVATE FB_HAS_OPENMP=1)
endif()

target_compile_features(fetchbench_core PUBLIC cxx_std_17)
target_compile_options(fetchbench_core PRIVATE
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
)

set_target_properties(fetchbench_core PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

# Python 3.10+ pybind11 extension module: fetchbench_protocol._core
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core MODULE
    cpp/fetchbench_core/pybind_module.cpp
)

target_link_libraries(_core PRIVATE fetchbench_core)
set_target_properties(_core PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
