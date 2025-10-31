# SpectralPoissonSolver Python Implementation

Comprehensive Python implementation with analysis tools and examples.

## Directory Structure

```
python/
├── src/                 # Core Python modules
│   ├── spectral_methods_analysis.py  # Main spectral solver
│   ├── gmres.py                      # GMRES implementation
│   └── iterative_solvers.py          # Various iterative solvers
├── tests/               # Test files
│   ├── test_gmres.py
│   ├── test_boundary.py
│   └── test_poisson_initial_guess.py
├── examples/            # Example scripts
│   └── examples.py
├── analysis/            # Analysis and research scripts
│   └── (various analysis scripts)
└── README.md           # This file
```

## Quick Start

### Prerequisites
- Python 3.8+
- NumPy
- SciPy
- Matplotlib (for visualization)

### Installation
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install numpy scipy matplotlib
```

### Basic Usage
```python
from src.spectral_methods_analysis import SpectralPoissonSolver

solver = SpectralPoissonSolver()
solution = solver.solve_poisson_2d(
    source_func=lambda x, y: np.sin(np.pi*x) * np.sin(np.pi*y),
    grid_size=16,
    method='chebyshev'
)
```

## Key Features

- **Spectral Methods**: Chebyshev and sine series implementations
- **Multiple Solvers**: Direct and iterative solvers
- **Comprehensive Analysis**: Performance analysis and comparison tools
- **Visualization**: Built-in plotting capabilities
- **Educational**: Well-commented code for learning

## Testing
```bash
# Run specific tests
python -m pytest tests/test_gmres.py -v

# Run all tests
python -m pytest tests/ -v
```

## Analysis Tools

The `analysis/` directory contains various research and analysis scripts:
- Convergence analysis
- Performance comparisons
- Boundary condition studies
- Initial guess optimization

## Documentation

See the main project documentation in `../docs/` for detailed mathematical background and API reference.