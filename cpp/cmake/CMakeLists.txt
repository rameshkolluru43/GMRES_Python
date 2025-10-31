cmake_minimum_required(VERSION 3.16)
project(SpectralPoissonSolver VERSION 1.0.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Set build type if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra -Wpedantic")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")

# Find required packages
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Create library
add_library(SpectralPoissonSolver
    SpectralPoissonSolver.cpp
)

target_link_libraries(SpectralPoissonSolver
    PUBLIC Eigen3::Eigen
)

target_include_directories(SpectralPoissonSolver
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)

# Set properties for the library
set_target_properties(SpectralPoissonSolver PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

# Create test executable
add_executable(test_spectral_solver
    test_spectral_solver.cpp
)

target_link_libraries(test_spectral_solver
    PRIVATE SpectralPoissonSolver
)

# Create simple example executable
add_executable(simple_example
    simple_example.cpp
)

target_link_libraries(simple_example
    PRIVATE SpectralPoissonSolver
)

# Enable testing
enable_testing()
add_test(NAME SpectralSolverTests COMMAND test_spectral_solver)

# Installation rules
install(TARGETS SpectralPoissonSolver
    EXPORT SpectralPoissonSolverTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(FILES SpectralPoissonSolver.hpp
    DESTINATION include
)

install(EXPORT SpectralPoissonSolverTargets
    FILE SpectralPoissonSolverTargets.cmake
    NAMESPACE SpectralMethods::
    DESTINATION lib/cmake/SpectralPoissonSolver
)

# Create package config files
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    SpectralPoissonSolverConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/SpectralPoissonSolverConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/SpectralPoissonSolverConfig.cmake
    INSTALL_DESTINATION lib/cmake/SpectralPoissonSolver
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/SpectralPoissonSolverConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/SpectralPoissonSolverConfigVersion.cmake
    DESTINATION lib/cmake/SpectralPoissonSolver
)

# Print configuration information
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
if(Eigen3_FOUND)
    message(STATUS "Eigen3 version: ${Eigen3_VERSION}")
endif()

# Optional: Add compiler-specific optimizations
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(SpectralPoissonSolver PRIVATE
        $<$<CONFIG:Release>:-ffast-math -funroll-loops>
    )
endif()

# Optional: Add OpenMP support if available
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(SpectralPoissonSolver PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP found and enabled")
endif()

# Optional: Add memory sanitizer for debug builds
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(SpectralPoissonSolver PRIVATE
            -fsanitize=address -fno-omit-frame-pointer
        )
        target_link_options(SpectralPoissonSolver PRIVATE
            -fsanitize=address
        )
    endif()
endif()