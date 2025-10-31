# GMRES Implementation in Python

A comprehensive implementation of the GMRES (Generalized Minimal Residual) iterative method for solving linear systems Ax = b.

## Overview

GMRES is a Krylov subspace method that solves nonsymmetric linear systems. It minimizes the residual norm over a Krylov subspace and is particularly effective for:

- Nonsymmetric and indefinite matrices
- Large sparse systems
- Systems where direct methods are impractical

## Features

- **Full GMRES implementation** with restart capability
- **Arnoldi process** for building orthonormal Krylov subspace basis
- **Givens rotations** for solving least squares problems
- **Preconditioner support** (including Jacobi preconditioner)
- **Convergence monitoring** with callback functions
- **Comprehensive examples** and test suite
- **Well-documented code** with mathematical background

## Files

- `gmres.py` - Main GMRES implementation
- `examples.py` - Comprehensive examples and demonstrations
- `test_gmres.py` - Test suite for verification
- `README.md` - This documentation file

## Installation and Dependencies

Required packages:
```bash
pip install numpy matplotlib
```

## Usage

### Basic Example

```python
import numpy as np
from gmres import gmres

# Create a linear system
n = 100
A = np.random.randn(n, n)
A = A + A.T + 10 * np.eye(n)  # Make symmetric positive definite
x_exact = np.random.randn(n)
b = A @ x_exact

# Solve with GMRES
x_solution, iterations, residual_norm = gmres(A, b, tol=1e-10)

print(f"Solved in {iterations} iterations")
print(f"Final residual norm: {residual_norm:.2e}")
print(f"Solution error: {np.linalg.norm(x_solution - x_exact):.2e}")
```

### With Preconditioner

```python
from gmres import gmres, jacobi_preconditioner

# Create Jacobi preconditioner
precond = jacobi_preconditioner(A)

# Solve with preconditioning
x_solution, iterations, residual_norm = gmres(
    A, b, 
    preconditioner=precond,
    tol=1e-10
)
```

### With Convergence Monitoring

```python
def monitor_convergence(x, residual_norm, iteration):
    if iteration % 10 == 0:
        print(f"Iteration {iteration}: residual = {residual_norm:.2e}")

x_solution, iterations, residual_norm = gmres(
    A, b,
    callback=monitor_convergence,
    tol=1e-10
)
```

## Function Reference

### `gmres(A, b, x0=None, restart=50, max_iter=100, tol=1e-6, preconditioner=None, callback=None)`

Main GMRES solver function.

**Parameters:**
- `A`: Coefficient matrix (n×n numpy array)
- `b`: Right-hand side vector (n×1 numpy array)
- `x0`: Initial guess (optional, default: zero vector)
- `restart`: Restart parameter (default: 50)
- `max_iter`: Maximum number of iterations (default: 100)
- `tol`: Convergence tolerance (default: 1e-6)
- `preconditioner`: Preconditioner function (optional)
- `callback`: Callback function for monitoring (optional)

**Returns:**
- `x`: Solution vector
- `iterations`: Number of iterations performed
- `residual_norm`: Final residual norm

### `create_test_matrix(n, condition_number=1e3)`

Creates a test matrix with specified condition number.

### `jacobi_preconditioner(A)`

Creates a Jacobi (diagonal) preconditioner.

## Algorithm Details

### GMRES Method

1. **Initialization**: Start with initial guess x₀ and compute residual r₀ = b - Ax₀
2. **Arnoldi Process**: Build orthonormal basis V for Krylov subspace K_m(A, r₀)
3. **Least Squares**: Solve min ||βe₁ - Hy|| where H is upper Hessenberg
4. **Update**: Compute x_m = x₀ + V_m y
5. **Restart**: If not converged, restart with x_m as new initial guess

### Key Components

- **Arnoldi Process**: Modified Gram-Schmidt orthogonalization
- **Givens Rotations**: QR factorization of Hessenberg matrix
- **Restart Strategy**: Limits memory usage and improves convergence

## Running Examples

```bash
# Run all examples
python examples.py

# Run test suite
python test_gmres.py
```

The examples include:
1. Basic GMRES usage
2. Preconditioner comparison
3. Convergence monitoring with plots
4. Restart parameter effects
5. Finite difference problem simulation
- Basic functionality tests
- Identity and diagonal matrix tests
- Preconditioner effectiveness tests
- Restart parameter validation
- Convergence tolerance verification
- Initial guess handling tests

Run tests with:
```bash
python test_gmres.py
```

## Mathematical Background

GMRES minimizes the residual norm ||b - Ax|| over the Krylov subspace:

K_m(A, r₀) = span{r₀, Ar₀, A²r₀, ..., A^(m-1)r₀}

The method builds an orthonormal basis V_m for this subspace using the Arnoldi process, leading to the relation:

AV_m = V_(m+1)H_m

where H_m is upper Hessenberg. The approximate solution is:

x_m = x₀ + V_m y

where y solves the least squares problem:

min ||βe₁ - H_m y||

## Performance Characteristics

- **Memory**: O(nm) where n is matrix size, m is restart parameter
- **Computation**: O(nm²) per restart cycle
- **Convergence**: Depends on eigenvalue distribution and conditioning
- **Restart effects**: Smaller restart saves memory but may slow convergence

## Tips for Best Performance

1. **Choose appropriate restart**: Balance memory usage vs. convergence speed
2. **Use preconditioning**: Especially for ill-conditioned systems
3. **Monitor convergence**: Use callback function to track progress
4. **Adjust tolerance**: Based on application requirements
5. **Consider matrix properties**: GMRES works best for nonsymmetric systems

## Limitations

- No breakdown detection in current implementation
- Basic preconditioners only (Jacobi)
- No adaptive restart strategies
- Single precision arithmetic limitations

## Future Enhancements

Possible improvements include:
- Flexible GMRES variants
- Advanced preconditioners (ILU, multigrid)
- Deflation techniques
- GPU acceleration support
- Sparse matrix optimizations

## References

1. Saad, Y., & Schultz, M. H. (1986). GMRES: A generalized minimal residual algorithm for solving nonsymmetric linear systems. SIAM Journal on scientific and statistical computing, 7(3), 856-869.

2. Barrett, R., et al. (1994). Templates for the solution of linear systems: building blocks for iterative methods. SIAM.

3. Trefethen, L. N., & Bau III, D. (1997). Numerical linear algebra. SIAM.

## License

This implementation is provided for educational and research purposes.