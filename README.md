# SpectralPoissonSolver - Comprehensive Implementation

[![GitHub](https://img.shields.io/badge/GitHub-rameshkolluru43%2FGMRES__Python-blue?logo=github)](https://github.com/rameshkolluru43/GMRES_Python)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](cpp/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](python/)

A high-performance spectral methods library for solving 2D Poisson equations, available in both Python and C++ with comprehensive mathematical documentation.

## 🚀 Project Overview

This project provides a complete implementation of spectral methods for numerical solution of 2D Poisson equations. It includes both educational Python implementations and high-performance C++ versions, along with extensive mathematical documentation and analysis tools.

## 📁 Project Structure

```
SpectralPoissonSolver/
├── cpp/                    # High-performance C++ implementation
│   ├── include/           # Header files
│   ├── src/               # Implementation files
│   ├── tests/             # C++ test suite
│   ├── examples/          # Usage examples
│   ├── cmake/             # Build configuration
│   └── docs/              # C++ specific documentation
├── python/                 # Python implementation and analysis
│   ├── src/               # Core Python modules
│   ├── tests/             # Python test suite
│   ├── examples/          # Usage examples
│   └── analysis/          # Research and analysis tools
├── docs/                   # Project documentation
│   ├── latex/             # Mathematical theory (LaTeX)
│   ├── FINAL_COMPREHENSIVE_REPORT.md
│   ├── PROJECT_SUMMARY_CPP.md
│   └── README.md (main documentation)
├── results/                # Generated results and plots
│   ├── plots/             # Visualization outputs
│   └── data/              # Numerical data files
└── README.md              # This file
```

## 🎯 Key Features

### Mathematical Methods
- **Chebyshev Pseudospectral**: Dense matrix formulation with exponential convergence
- **Sine Series Spectral**: Diagonal matrix formulation for separable problems
- **Domain Transformation**: Automatic mapping between coordinate systems
- **Multiple Boundary Conditions**: Dirichlet, Neumann, and mixed conditions

### Performance Options
- **Python Version**: Educational, prototyping, interactive analysis
- **C++ Version**: Production-ready, 20-50x faster, memory efficient

### Comprehensive Documentation
- **Mathematical Theory**: Complete LaTeX documentation with proofs
- **API Documentation**: Detailed function and class references
- **Usage Examples**: From basic to advanced use cases
- **Performance Analysis**: Detailed benchmarking and comparisons

## 🚀 Quick Start

### Python Version
```bash
git clone https://github.com/rameshkolluru43/GMRES_Python.git
cd GMRES_Python/python/
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run example
python examples/examples.py
```

### C++ Version
```bash
cd cpp/
# Quick build and test
./build.sh --test

# Usage example
#include "SpectralPoissonSolver.hpp"
```

## 📊 Performance Comparison

| Feature | Python | C++ | Improvement |
|---------|--------|-----|-------------|
| **Setup Time (16×16)** | ~10ms | ~0.5ms | **20x faster** |
| **Memory Usage** | Higher | Lower | **~30% reduction** |
| **Binary Size** | ~100MB | ~2MB | **50x smaller** |
| **Cold Start** | ~1s | ~0.01s | **100x faster** |

## 🔬 Mathematical Background

The project implements spectral methods based on:

1. **Chebyshev Polynomials**: Optimal approximation properties
2. **Differentiation Matrices**: Spectral accuracy derivatives  
3. **Tensor Products**: Efficient 2D extensions
4. **Fast Transforms**: Optimized computation algorithms

See `docs/latex/MASTER_FINDINGS_REPORT.pdf` for complete mathematical theory.

## 🛠 Use Cases

### Python Version - Ideal for:
- **Research & Development**: Rapid prototyping
- **Education**: Learning numerical methods
- **Interactive Analysis**: Jupyter notebooks
- **Visualization**: Matplotlib integration

### C++ Version - Ideal for:
- **Production Software**: Commercial applications
- **High-Performance Computing**: Large-scale simulations
- **Real-time Applications**: Low-latency requirements
- **Integration**: Existing C++ projects

## 📚 Documentation

- **[Main Documentation](docs/)**: Complete project documentation
- **[C++ Guide](cpp/docs/)**: C++ specific implementation details
- **[Python Tutorials](python/)**: Python examples and analysis tools
- **[Mathematical Theory](docs/latex/)**: LaTeX documentation with proofs

## 🧪 Testing

### Python Tests
```bash
cd python/
python -m pytest tests/ -v
```

### C++ Tests
```bash
cd cpp/
./build.sh --test
```

## 🤝 Contributing

We welcome contributions! Please see:
- **[Contributing Guidelines](CONTRIBUTING.md)** - How to contribute
- **[Code of Conduct](CODE_OF_CONDUCT.md)** - Community standards
- **[Git Workflow](GIT_WORKFLOW.md)** - Development process

### Quick Contribution Steps
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes and add tests
4. Commit: `git commit -m "feat: add your feature"`
5. Push: `git push origin feature/your-feature`
6. Create a Pull Request

## 📈 Results

The `results/` directory contains:
- **Performance benchmarks**: Timing and memory analysis
- **Convergence studies**: Error analysis and convergence rates
- **Comparison plots**: Spectral vs finite difference methods
- **Solution visualizations**: 2D and 3D solution plots

## 🏆 Project Achievements

- ✅ **Complete mathematical theory** with proofs and convergence analysis
- ✅ **Production-ready C++ implementation** with modern design
- ✅ **Educational Python version** with comprehensive analysis tools
- ✅ **Extensive test coverage** for both implementations
- ✅ **Professional build system** with CMake and automated scripts
- ✅ **Comprehensive documentation** from theory to practice

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

This project demonstrates the effective translation of mathematical algorithms from research (Python) to production (C++) while maintaining mathematical accuracy and providing comprehensive educational resources.

## 📞 Contact

- **GitHub**: [@rameshkolluru43](https://github.com/rameshkolluru43)
- **Repository**: [GMRES_Python](https://github.com/rameshkolluru43/GMRES_Python)

---

**A complete numerical methods library spanning from mathematical theory to high-performance implementation!** 🎉