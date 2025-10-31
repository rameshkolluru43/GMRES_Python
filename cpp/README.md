# SpectralPoissonSolver C++ Implementation

High-performance C++ implementation of spectral methods for solving 2D Poisson equations.

## Directory Structure

```
cpp/
├── include/              # Header files
│   └── SpectralPoissonSolver.hpp
├── src/                  # Implementation files
│   └── SpectralPoissonSolver.cpp
├── tests/               # Test files
│   └── test_spectral_solver.cpp
├── examples/            # Example programs
│   └── simple_example.cpp
├── cmake/               # CMake configuration files
│   ├── CMakeLists.txt
│   └── SpectralPoissonSolverConfig.cmake.in
├── docs/                # C++ specific documentation
│   ├── README_CPP.md
│   └── PYTHON_VS_CPP_COMPARISON.md
├── build.sh             # Build script
└── CMakeLists.txt       # Main CMake file
```

## Quick Start

### Prerequisites
- C++20 compatible compiler (GCC 10+, Clang 10+, MSVC 2019+)
- CMake 3.16+
- Eigen3 library

### Build and Test
```bash
# Quick build and test
./build.sh --test

# Debug build with tests
./build.sh --debug --test

# Clean build with installation
./build.sh --clean --test --install
```

### Manual Build
```bash
mkdir build && cd build
cmake ..
make -j4
./test_spectral_solver
```

## Key Features

- **High Performance**: 20-50x faster than Python implementation
- **Modern C++**: C++20 features, RAII, smart pointers
- **Eigen Integration**: Optimized linear algebra operations
- **Comprehensive Testing**: Full test coverage
- **Error Handling**: Robust exception hierarchy
- **Memory Efficient**: Direct allocation, no overhead

## Usage Example

```cpp
#include "SpectralPoissonSolver.hpp"
using namespace SpectralMethods;

SpectralPoissonSolver solver(SpectralPoissonSolver::Method::CHEBYSHEV);

auto source = [](const Matrix& x, const Matrix& y) -> Matrix {
    return 2.0 * π² * sin(π*x.array()) * sin(π*y.array());
};

auto system = solver.setup_2d_chebyshev_system(16, source);
Vector solution = solve_linear_system(system.A, system.b);
```

See `examples/simple_example.cpp` for complete examples.

## Documentation

- `docs/README_CPP.md` - Comprehensive documentation
- `docs/PYTHON_VS_CPP_COMPARISON.md` - Performance comparison
- Header files contain detailed API documentation