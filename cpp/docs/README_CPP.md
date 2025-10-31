# SpectralPoissonSolver C++

A high-performance C++ implementation of spectral methods for solving the 2D Poisson equation with homogeneous Dirichlet boundary conditions.

## Features

- **Two Spectral Methods**:
  - Chebyshev pseudospectral collocation method (dense systems, exponential convergence)
  - Sine series spectral method (diagonal systems, exact for separable problems)

- **Performance Optimizations**:
  - Matrix caching for repeated computations
  - Vectorized operations using Eigen
  - Memory-efficient implementations
  - Performance statistics tracking

- **Robust Error Handling**:
  - Comprehensive input validation
  - Numerical stability monitoring
  - Detailed exception messages

- **Modern C++ Design**:
  - C++20 features (std::numbers, concepts)
  - RAII and smart pointers for memory management
  - Template-based design for flexibility
  - Move semantics for performance

## Requirements

- **C++20 compatible compiler** (GCC 10+, Clang 10+, MSVC 2019+)
- **Eigen3** library (version 3.3 or later)
- **CMake** 3.16 or later

### Optional Dependencies

- **OpenMP** for parallel processing (automatically detected)
- **FFTW** for optimized FFT operations (not implemented in this version)

## Installation

### Using CMake

```bash
# Clone or download the source code
cd SpectralPoissonSolver

# Create build directory
mkdir build && cd build

# Configure with CMake
cmake ..

# Build the library and tests
make -j$(nproc)

# Run tests
make test
# or directly run the test executable
./test_spectral_solver

# Install (optional)
sudo make install
```

### Integration in Your Project

#### Using CMake find_package

```cmake
find_package(SpectralPoissonSolver REQUIRED)
target_link_libraries(your_target PRIVATE SpectralMethods::SpectralPoissonSolver)
```

#### Manual Integration

Simply include the header and source files in your project:

```cpp
#include "SpectralPoissonSolver.hpp"
```

Make sure to link against Eigen3.

## Quick Start

### Basic Usage

```cpp
#include "SpectralPoissonSolver.hpp"
using namespace SpectralMethods;

// Create solver
SpectralPoissonSolver solver(SpectralPoissonSolver::Method::CHEBYSHEV);

// Define source function f(x,y) for -∇²u = f
auto source_func = [](const Matrix& x, const Matrix& y) -> Matrix {
    return 2.0 * std::numbers::pi * std::numbers::pi * 
           (x.array() * std::numbers::pi).sin() * (y.array() * std::numbers::pi).sin();
};

// Set up the system for N×N grid
int N = 16;
auto solution = solver.setup_2d_chebyshev_system(N, source_func);

// Solve the linear system
Vector u = solve_linear_system(solution.A, solution.b);

std::cout << "Solution computed for " << N << "×" << N << " grid" << std::endl;
```

### Advanced Usage with Caching and Statistics

```cpp
// Create solver with caching enabled
SpectralPoissonSolver solver(
    SpectralPoissonSolver::Method::CHEBYSHEV,
    true,  // enable caching
    true   // enable input validation
);

// Multiple solves with same grid size will use cached matrices
for (int i = 0; i < 10; ++i) {
    auto solution = solver.setup_2d_chebyshev_system(16, source_func);
    // ... solve system
}

// Check performance statistics
auto stats = solver.get_performance_stats();
std::cout << "Cache hit rate: " << stats.cache_hit_rate * 100 << "%" << std::endl;
std::cout << "Total setup time: " << stats.total_setup_time << "s" << std::endl;

// Estimate memory usage
auto mem_est = solver.estimate_memory_usage(32);
std::cout << "32×32 system would use: " << mem_est.total_size_human << std::endl;
```

### Using Sine Series Method

```cpp
// For problems with separable solutions or periodic boundary conditions
SpectralPoissonSolver sine_solver(SpectralPoissonSolver::Method::SINE);

auto solution = sine_solver.setup_2d_sine_series_system(N, source_func);

// Sine series produces diagonal systems - very efficient to solve
Vector u = solve_linear_system(solution.A, solution.b);
```

## Mathematical Background

### 2D Poisson Equation

The solver addresses the 2D Poisson equation:
```
-∇²u = f(x,y)  on Ω = [0,1]²
u = 0          on ∂Ω
```

### Chebyshev Method

- Uses Chebyshev-Gauss-Lobatto collocation points
- Constructs second-derivative differentiation matrix D²
- Forms 2D Laplacian: ∇² = D² ⊗ I + I ⊗ D²
- Provides spectral accuracy for smooth solutions
- Results in dense N² × N² system

### Sine Series Method

- Uses sine basis functions satisfying boundary conditions
- Employs Discrete Sine Transform (DST)
- Produces diagonal eigenvalue system
- Eigenvalues: λₘₙ = -(m²π² + n²π²)
- Exact for problems with sine series solutions

## Performance Characteristics

| Method    | Matrix Type | Storage | Solve Cost | Best For |
|-----------|-------------|---------|------------|----------|
| Chebyshev | Dense       | O(N⁴)   | O(N⁶)      | General smooth problems |
| Sine      | Diagonal    | O(N²)   | O(N²)      | Separable problems |

## API Reference

### SpectralPoissonSolver Class

#### Constructor
```cpp
SpectralPoissonSolver(Method method = Method::CHEBYSHEV,
                     bool cache_matrices = true,
                     bool validate_inputs = true);
```

#### Main Methods
```cpp
// Set up Chebyshev system
SystemSolution setup_2d_chebyshev_system(int N, const SourceFunction& source_func);

// Set up sine series system  
SystemSolution setup_2d_sine_series_system(int N, const SourceFunction& source_func);

// Get performance statistics
PerformanceStats get_performance_stats();

// Estimate memory usage
MemoryEstimate estimate_memory_usage(int N);

// Clear matrix cache
void clear_cache();
```

#### Utility Functions
```cpp
// Solve linear system (handles both dense and diagonal)
Vector solve_linear_system(const Matrix& A, const Vector& b);

// Create coordinate meshgrids
std::pair<Matrix, Matrix> meshgrid(const Vector& x, const Vector& y);

// Create test problems
std::vector<TestProblem> create_spectral_test_problems();
```

## Testing

The project includes comprehensive tests covering:

- Basic functionality for both methods
- Error handling and input validation  
- Performance benchmarking
- Test problems with known solutions
- Memory usage validation
- Caching system verification

Run tests:
```bash
./test_spectral_solver
```

## Performance Tips

1. **Enable Caching**: For multiple solves with same grid size
2. **Use Sine Method**: For separable or diagonal-friendly problems
3. **Compiler Optimizations**: Build in Release mode with `-O3 -march=native`
4. **Memory Management**: Clear cache for large problems to free memory
5. **Grid Size Limits**: Chebyshev method limited by O(N⁴) memory scaling

## Error Handling

The library uses a custom `SpectralException` class for all spectral-method-specific errors:

```cpp
try {
    auto solution = solver.setup_2d_chebyshev_system(-5, source_func);
} catch (const SpectralException& e) {
    std::cerr << "Spectral error: " << e.what() << std::endl;
}
```

Common error conditions:
- Invalid grid sizes (N ≤ 0 or N > MAX_GRID_SIZE)
- Null or invalid source functions
- Numerical instabilities (NaN/Inf values)
- Memory allocation failures
- Singular matrices

## Comparison with Python Version

This C++ implementation provides the same functionality as the Python version with additional benefits:

| Feature | Python | C++ |
|---------|--------|-----|
| Performance | ~1x | ~10-50x faster |
| Memory Usage | Higher | Lower (manual management) |
| Type Safety | Runtime | Compile-time |
| Dependencies | NumPy/SciPy | Eigen only |
| Deployment | Interpreter required | Self-contained executable |

## Contributing

Contributions are welcome! Areas for improvement:

- Integration with FFTW for optimized DST
- GPU acceleration using CUDA/OpenCL
- Additional spectral methods (Legendre, Hermite)
- Parallel processing optimizations
- More boundary condition types

## License

This project is available under the MIT License. See LICENSE file for details.

## Citation

If you use this software in your research, please cite:

```bibtex
@software{spectral_poisson_solver_cpp,
  title={SpectralPoissonSolver C++: High-Performance Spectral Methods Library},
  author={Numerical Methods Analysis Team},
  year={2025},
  url={https://github.com/your-repo/SpectralPoissonSolver}
}
```

## Contact

For questions, bug reports, or feature requests, please open an issue on the project repository.