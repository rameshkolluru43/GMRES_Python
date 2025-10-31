cmake_minimum_required(VERSION 3.16)
project(SpectralPoissonSolver VERSION 1.0.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find required packages
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Add compiler flags for optimization and warnings
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3 -march=native")
endif()

# Include directories
include_directories(include)

# Create the main library
add_library(SpectralPoissonSolver
    src/SpectralPoissonSolver.cpp
)

target_link_libraries(SpectralPoissonSolver Eigen3::Eigen)
target_include_directories(SpectralPoissonSolver PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Examples
add_executable(simple_example examples/simple_example.cpp)
target_link_libraries(simple_example SpectralPoissonSolver)

# Tests
enable_testing()
add_executable(test_spectral_solver tests/test_spectral_solver.cpp)
target_link_libraries(test_spectral_solver SpectralPoissonSolver)
add_test(NAME SpectralSolverTests COMMAND test_spectral_solver)

# Installation
install(TARGETS SpectralPoissonSolver
    EXPORT SpectralPoissonSolverTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(FILES include/SpectralPoissonSolver.hpp
    DESTINATION include
)

install(EXPORT SpectralPoissonSolverTargets
    FILE SpectralPoissonSolverTargets.cmake
    NAMESPACE SpectralPoissonSolver::
    DESTINATION lib/cmake/SpectralPoissonSolver
)

# Configure package config file
include(CMakePackageConfigHelpers)
configure_package_config_file(
    cmake/SpectralPoissonSolverConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/SpectralPoissonSolverConfig.cmake
    INSTALL_DESTINATION lib/cmake/SpectralPoissonSolver
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/SpectralPoissonSolverConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/SpectralPoissonSolverConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/SpectralPoissonSolverConfigVersion.cmake
    DESTINATION lib/cmake/SpectralPoissonSolver
)