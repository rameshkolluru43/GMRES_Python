# Contributing to SpectralPoissonSolver

We welcome contributions to the SpectralPoissonSolver project! This document provides guidelines for contributing.

## 🎯 Ways to Contribute

### 1. Code Contributions
- **C++ Implementation**: Performance improvements, new features, bug fixes
- **Python Implementation**: Analysis tools, visualization enhancements
- **Build System**: CMake improvements, cross-platform support
- **Testing**: Additional test cases, performance benchmarks

### 2. Documentation
- **Mathematical Theory**: LaTeX documentation improvements
- **API Documentation**: Code comments and examples
- **Tutorials**: Usage guides and educational content
- **Performance Analysis**: Benchmarking and comparison studies

### 3. Research & Analysis
- **New Methods**: Additional spectral methods implementation
- **Boundary Conditions**: Extended boundary condition support
- **Convergence Studies**: Mathematical analysis and validation
- **Performance Optimization**: Algorithm improvements

## 🔧 Development Setup

### C++ Development
```bash
cd cpp/
# Install dependencies (Eigen3, CMake)
./build.sh --debug --test
```

### Python Development
```bash
cd python/
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/ -v
```

## 📝 Coding Standards

### C++ Code Style
- **C++20 Standard**: Use modern C++ features
- **Eigen3 Integration**: Leverage Eigen for linear algebra
- **Error Handling**: Use custom exception hierarchy
- **Documentation**: Doxygen-style comments
- **Naming**: CamelCase for classes, snake_case for functions

### Python Code Style
- **PEP 8**: Follow Python style guidelines
- **Type Hints**: Use comprehensive type annotations
- **Documentation**: Google-style docstrings
- **Testing**: pytest with comprehensive coverage
- **Dependencies**: Minimal external dependencies

## 🧪 Testing Requirements

### For C++ Contributions
- All new features must include tests
- Tests should pass on GCC 10+, Clang 10+
- Performance tests for optimization contributions
- Memory safety validation (Valgrind clean)

### For Python Contributions
- pytest test suite must pass
- Type checking with mypy
- Coverage should not decrease
- Cross-platform compatibility (Windows, macOS, Linux)

## 📋 Pull Request Process

1. **Fork the Repository**
   ```bash
   git clone https://github.com/yourusername/SpectralPoissonSolver.git
   cd SpectralPoissonSolver
   ```

2. **Create Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Changes**
   - Follow coding standards
   - Add appropriate tests
   - Update documentation

4. **Test Your Changes**
   ```bash
   # C++ testing
   cd cpp && ./build.sh --test
   
   # Python testing
   cd python && python -m pytest tests/ -v
   ```

5. **Commit Changes**
   ```bash
   git add .
   git commit -m "feat: add your feature description"
   ```

6. **Submit Pull Request**
   - Clear description of changes
   - Reference any related issues
   - Include test results

## 🏷 Commit Message Format

Use conventional commits format:
```
type(scope): description

[optional body]

[optional footer]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes
- `refactor`: Code refactoring
- `test`: Adding or modifying tests
- `perf`: Performance improvements

Examples:
```
feat(cpp): add GPU acceleration support
fix(python): resolve memory leak in solver
docs(readme): update installation instructions
test(cpp): add comprehensive boundary condition tests
```

## 🐛 Bug Reports

When reporting bugs, please include:
- **Environment**: OS, compiler version, dependencies
- **Steps to Reproduce**: Minimal example demonstrating the issue
- **Expected Behavior**: What should happen
- **Actual Behavior**: What actually happens
- **Additional Context**: Error messages, logs, screenshots

## 💡 Feature Requests

For new features, please provide:
- **Use Case**: Why is this feature needed?
- **Proposed Solution**: How should it work?
- **Alternatives**: Other solutions considered
- **Mathematical Background**: For algorithm changes

## 📚 Documentation Contributions

- **LaTeX**: Mathematical theory improvements
- **Code Comments**: API documentation
- **Examples**: Usage demonstrations
- **Tutorials**: Educational content

## 🎓 Research Contributions

- **New Algorithms**: Spectral method variations
- **Performance Analysis**: Benchmarking studies
- **Mathematical Validation**: Convergence proofs
- **Comparison Studies**: Against other methods

## 🔍 Code Review Process

All contributions will be reviewed for:
- **Correctness**: Mathematical and algorithmic accuracy
- **Performance**: Efficiency considerations
- **Style**: Coding standard compliance
- **Documentation**: Adequate comments and examples
- **Testing**: Comprehensive test coverage

## 🏆 Recognition

Contributors will be acknowledged in:
- **README.md**: Contributors section
- **Documentation**: Author attribution
- **Release Notes**: Feature credits
- **Academic Publications**: Co-authorship for significant contributions

## 📞 Getting Help

- **Issues**: GitHub issues for bugs and features
- **Discussions**: GitHub discussions for questions
- **Email**: [Add contact email if desired]
- **Documentation**: Check existing docs first

## 📄 License

By contributing, you agree that your contributions will be licensed under the same license as the project.

Thank you for contributing to SpectralPoissonSolver! 🚀