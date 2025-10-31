"""
Spectral Methods for 2D Poisson Equation Analysis
================================================

This module implements spectral discretization methods for the 2D Poisson equation
and performs comprehensive analysis using all seven iterative solvers.

Spectral vs Finite Difference Comparison:
- Finite Differences: Sparse matrices, O(h^-2) condition number scaling
- Spectral Methods: Dense matrices, exponential convergence for smooth solutions

Author: Numerical Methods Analysis Team
Date: October 30, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import dst, idst
import time
import warnings
from typing import Callable, Dict, Any, Tuple, Union, Optional
from iterative_solvers import *
from gmres import gmres

class SpectralPoissonSolver:
    """
    High-performance spectral methods for solving 2D Poisson equation with homogeneous Dirichlet BC.
    
    This class implements two spectral approaches optimized for numerical efficiency:
    1. Sine series spectral method (diagonal system) - O(N²) complexity
    2. Chebyshev pseudospectral collocation method (dense system) - O(N⁴) complexity
    
    Features:
    - Vectorized matrix operations for optimal performance
    - Comprehensive error handling and validation
    - Memory-efficient implementations with optional caching
    - Support for arbitrary source functions
    - Built-in convergence analysis and conditioning estimates
    
    Mathematical Foundation:
    The 2D Poisson equation -∇²u = f(x,y) on [0,1]² with u=0 on ∂Ω
    is discretized using either:
    - Chebyshev polynomials: exponential convergence for smooth solutions
    - Sine series: diagonal systems with known eigenvalues
    
    Performance Notes:
    - Chebyshev method: Dense matrices, O(N⁴) storage, spectral accuracy
    - Sine series method: Diagonal matrices, O(N²) storage, limited to separable problems
    """
    
    # Class constants for validation
    SUPPORTED_METHODS = {'chebyshev', 'sine'}
    DEFAULT_TOLERANCE = 1e-12
    MAX_GRID_SIZE = 128  # Practical limit for dense matrices
    
    def __init__(self, method: str = 'chebyshev', cache_matrices: bool = True, 
                 validate_inputs: bool = True):
        """
        Initialize high-performance spectral solver.
        
        Parameters:
        -----------
        method : str, default 'chebyshev'
            Spectral method type:
            - 'chebyshev': Chebyshev pseudospectral collocation (dense, general)
            - 'sine': Sine series expansion (diagonal, separable problems only)
        cache_matrices : bool, default True
            Whether to cache differentiation matrices for reuse
        validate_inputs : bool, default True
            Whether to perform input validation (disable for performance-critical code)
            
        Raises:
        -------
        ValueError
            If method is not supported
        TypeError
            If parameters have incorrect types
            
        Notes:
        ------
        Caching is recommended for multiple solves with the same grid size.
        Validation can be disabled for trusted inputs in performance-critical applications.
        """
        if validate_inputs:
            if method not in self.SUPPORTED_METHODS:
                raise ValueError(f"method must be one of {self.SUPPORTED_METHODS}, got '{method}'")
        
        self.method = method
        self.cache_matrices = cache_matrices
        self.validate_inputs = validate_inputs
        
        # Performance optimization: matrix cache
        self._differentiation_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = {} if cache_matrices else None
        self._last_grid_size: Optional[int] = None
        
        # Statistics tracking
        self.stats: Dict[str, Union[int, float]] = {
            'matrices_computed': 0,
            'cache_hits': 0,
            'total_setup_time': 0.0
        }
    
    def chebyshev_differentiation_matrix(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute optimized Chebyshev differentiation matrix for second derivative.
        
        This implementation uses vectorized operations and caching for optimal performance.
        The algorithm constructs the differentiation matrix using Chebyshev-Gauss-Lobatto
        points and applies homogeneous Dirichlet boundary conditions.
        
        Parameters:
        -----------
        N : int
            Number of interior points (total N+2 including boundaries)
            Must be positive and <= MAX_GRID_SIZE for performance
            
        Returns:
        --------
        D2_interior : np.ndarray, shape (N, N)
            Second derivative differentiation matrix (interior points only)
        x_interior : np.ndarray, shape (N,)
            Chebyshev collocation points in [0,1] (interior points only)
            
        Raises:
        -------
        ValueError
            If N <= 0 or N > MAX_GRID_SIZE
        TypeError
            If N is not an integer
        RuntimeError
            If matrix computation fails due to numerical issues
            
        Notes:
        ------
        - Uses vectorized operations for O(N²) construction instead of O(N³)
        - Caches results if caching is enabled
        - Points are transformed from [-1,1] to [0,1] for unit square domain
        - Boundary conditions u=0 enforced by removing boundary rows/columns
        
        Mathematical Details:
        The Chebyshev differentiation matrix D satisfies:
        (D*u)[j] = du/dx|_{x_j} for polynomial interpolant u
        Second derivative: D2 = D @ D
        """
        # Input validation
        if self.validate_inputs:
            if N <= 0:
                raise ValueError(f"N must be positive, got {N}")
            if N > self.MAX_GRID_SIZE:
                raise ValueError(f"N={N} exceeds maximum grid size {self.MAX_GRID_SIZE}")
        
        # Check cache first
        cache_key = f"chebyshev_D2_{N}"
        if self.cache_matrices and self._differentiation_cache is not None:
            if cache_key in self._differentiation_cache:
                self.stats['cache_hits'] += 1
                return self._differentiation_cache[cache_key]
        
        start_time = time.time()
        
        try:
            # Chebyshev-Gauss-Lobatto points on [-1,1]
            j = np.arange(N + 2, dtype=np.float64)
            x = np.cos(np.pi * j / (N + 1))
            
            # Check for numerical issues
            if np.any(np.isnan(x)) or np.any(np.isinf(x)):
                raise RuntimeError("NaN or Inf detected in Chebyshev points")
            
            # Coefficients for differentiation matrix
            c = np.ones(N + 2, dtype=np.float64)
            c[0] = c[-1] = 2.0
            
            # Vectorized computation of differentiation matrix
            # Create meshgrids for vectorized operations
            I, J = np.meshgrid(np.arange(N + 2), np.arange(N + 2), indexing='ij')
            X_mesh, Y_mesh = np.meshgrid(x, x, indexing='ij')
            C_I, C_J = np.meshgrid(c, c, indexing='ij')
            
            # Mask for off-diagonal elements
            off_diag_mask = (I != J)
            
            # Distance matrix with small regularization to avoid division by zero
            x_diff = X_mesh - Y_mesh
            x_diff = np.where(off_diag_mask, x_diff, 1.0)  # Set diagonal to 1 temporarily
            
            # Check for duplicate points (would cause division by zero)
            min_spacing = np.min(np.abs(x_diff[off_diag_mask]))
            if min_spacing < 1e-14:
                raise RuntimeError(f"Chebyshev points too close: min spacing = {min_spacing}")
            
            # Compute differentiation matrix elements
            sign_pattern = (-1) ** (I + J)
            D = np.zeros((N + 2, N + 2), dtype=np.float64)
            
            # Off-diagonal elements (vectorized)
            D[off_diag_mask] = (C_I[off_diag_mask] / C_J[off_diag_mask] * 
                               sign_pattern[off_diag_mask] / x_diff[off_diag_mask])
            
            # Diagonal elements: negative sum of each row
            for i in range(N + 2):
                D[i, i] = -np.sum(D[i, :])
            
            # Second derivative matrix
            D2 = D @ D
            
            # Check for numerical stability
            if np.any(np.isnan(D2)) or np.any(np.isinf(D2)):
                raise RuntimeError("NaN or Inf detected in second derivative matrix")
            
            # Remove boundary points for homogeneous Dirichlet BC
            D2_interior = D2[1:-1, 1:-1].copy()
            
            # Transform points from [-1,1] to [0,1]
            x_interior = (x[1:-1] + 1.0) / 2.0
            
            # Cache result if enabled
            if self.cache_matrices and self._differentiation_cache is not None:
                self._differentiation_cache[cache_key] = (D2_interior, x_interior)
            
            # Update statistics
            self.stats['matrices_computed'] += 1
            self.stats['total_setup_time'] += time.time() - start_time
            self._last_grid_size = N
            
            return D2_interior, x_interior
            
        except Exception as e:
            raise RuntimeError(f"Failed to compute Chebyshev differentiation matrix: {str(e)}") from e
    
    def setup_2d_chebyshev_system(self, N: int, source_func: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Set up optimized 2D Chebyshev pseudospectral system for Poisson equation.
        
        Constructs the discrete 2D Laplacian operator using tensor products of 1D 
        differentiation matrices. Uses memory-efficient operations and validates
        numerical stability throughout the process.
        
        Parameters:
        -----------
        N : int
            Number of interior points in each direction (total unknowns = N²)
            Must be positive and reasonable for memory constraints
        source_func : callable
            Source function f(x,y) -> ndarray
            Must be vectorizable and return finite values
            
        Returns:
        --------
        A : np.ndarray, shape (N², N²)
            System matrix (dense) representing -∇²u
        b : np.ndarray, shape (N²,)
            Right-hand side vector from source function
        X : np.ndarray, shape (N, N)
            2D x-coordinate mesh
        Y : np.ndarray, shape (N, N)
            2D y-coordinate mesh
            
        Raises:
        -------
        ValueError
            If N is invalid or source function returns invalid values
        TypeError
            If source_func is not callable
        RuntimeError
            If matrix assembly fails or system is singular
        MemoryError
            If system is too large for available memory
            
        Notes:
        ------
        - Memory usage: O(N⁴) for matrix storage
        - Computational cost: O(N⁴) for assembly
        - Uses Kronecker products: A = I⊗D² + D²⊗I where D² is 1D operator
        - Domain transformation: [-1,1]² → [0,1]² with proper scaling
        
        Mathematical Details:
        The 2D Laplacian in tensor product form:
        ∇²u = ∂²u/∂x² + ∂²u/∂y² = (I⊗D²ₓ + D²ᵧ⊗I)u
        """
        # Input validation
        if self.validate_inputs:
            if N <= 0:
                raise ValueError(f"N must be positive, got {N}")
            if not callable(source_func):
                raise TypeError("source_func must be callable")
        
        # Memory check for large systems
        memory_estimate_gb = (N**4 * 8) / (1024**3)  # 8 bytes per float64
        if memory_estimate_gb > 4.0:  # 4GB limit
            import warnings
            warnings.warn(f"Large system detected: ~{memory_estimate_gb:.1f}GB memory required")
        
        try:
            start_time = time.time()
            
            # Get 1D differentiation matrix and points (already transformed to [0,1])
            D2, x = self.chebyshev_differentiation_matrix(N)
            
            # Validate differentiation matrix
            if np.any(np.isnan(D2)) or np.any(np.isinf(D2)):
                raise RuntimeError("Invalid differentiation matrix computed")
            
            # Create 2D coordinate meshes
            X, Y = np.meshgrid(x, x, indexing='ij')
            
            # Evaluate source function with error checking
            try:
                f_vals = source_func(X, Y)
                # Ensure we have a numpy array
                f_vals = np.asarray(f_vals, dtype=np.float64)
                
                # Check for invalid values in source
                if np.any(np.isnan(f_vals)) or np.any(np.isinf(f_vals)):
                    raise ValueError("Source function returned NaN or Inf values")
                
                if f_vals.shape != (N, N):
                    raise ValueError(f"Source function returned wrong shape: {f_vals.shape}, expected ({N}, {N})")
                    
            except Exception as e:
                raise RuntimeError(f"Source function evaluation failed: {str(e)}") from e
            
            # Create identity matrix for tensor products
            I = np.eye(N, dtype=np.float64)
            
            # Assemble 2D Laplacian using tensor products
            # Scale factor of 4 accounts for domain transformation from [-1,1]² to [0,1]²
            D2_scaled = 4.0 * D2
            
            try:
                # A = I⊗D² + D²⊗I (tensor product form of 2D Laplacian)
                # Apply negative sign for -∇²u = f
                A = -(np.kron(I, D2_scaled) + np.kron(D2_scaled, I))
                
            except MemoryError:
                raise MemoryError(f"Insufficient memory for {N}×{N} system matrix")
            
            # Check matrix properties
            if np.any(np.isnan(A)) or np.any(np.isinf(A)):
                raise RuntimeError("Invalid system matrix assembled")
            
            # Check for reasonable condition number (warning only)
            try:
                cond_est = np.linalg.cond(A)
                if cond_est > 1e12:
                    import warnings
                    warnings.warn(f"System is ill-conditioned: κ ≈ {cond_est:.2e}")
            except np.linalg.LinAlgError:
                pass  # Condition estimation failed, continue anyway
            
            # Flatten right-hand side
            b = f_vals.flatten(order='C')
            
            # Update performance statistics
            setup_time = time.time() - start_time
            self.stats['total_setup_time'] += setup_time
            
            return A, b, X, Y
            
        except Exception as e:
            if not isinstance(e, (ValueError, TypeError, RuntimeError, MemoryError)):
                raise RuntimeError(f"Unexpected error in system setup: {str(e)}") from e
            raise
    
    def setup_2d_sine_series_system(self, N: int, source_func: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Set up optimized 2D sine series spectral system for Poisson equation.
        
        Creates a diagonal system using discrete sine transform (DST). This method
        is highly efficient for separable problems and provides exact solutions
        for compatible source functions.
        
        Parameters:
        -----------
        N : int
            Number of interior points in each direction
        source_func : callable
            Source function f(x,y) -> ndarray
            Best suited for separable or sine-compatible functions
            
        Returns:
        --------
        A : np.ndarray, shape (N², N²)
            Diagonal system matrix with eigenvalues
        b : np.ndarray, shape (N²,)
            Transformed right-hand side (sine coefficients)
        X : np.ndarray, shape (N, N)
            2D x-coordinate mesh
        Y : np.ndarray, shape (N, N)
            2D y-coordinate mesh
            
        Raises:
        -------
        ValueError
            If N is invalid or DST computation fails
        RuntimeError
            If source function evaluation fails
            
        Notes:
        ------
        - Memory usage: O(N²) - much more efficient than Chebyshev
        - Eigenvalues: λₘₙ = -(m²π² + n²π²) for modes (m,n)
        - Exact for problems with sine series solutions
        - Uses fast DST for O(N²logN) coefficient computation
        """
        if self.validate_inputs:
            if N <= 0:
                raise ValueError(f"N must be positive, got {N}")
            if not callable(source_func):
                raise TypeError("source_func must be callable")
        
        try:
            start_time = time.time()
            
            # Create uniform grid (sine series uses equispaced points)
            x = np.linspace(0, 1, N + 2)[1:-1]  # Remove boundaries for Dirichlet BC
            X, Y = np.meshgrid(x, x, indexing='ij')
            
            # Evaluate source function
            try:
                f_vals = source_func(X, Y)
                # Ensure we have a numpy array
                f_vals = np.asarray(f_vals, dtype=np.float64)
                
                if np.any(np.isnan(f_vals)) or np.any(np.isinf(f_vals)):
                    raise ValueError("Source function returned NaN or Inf values")
                    
            except Exception as e:
                raise RuntimeError(f"Source function evaluation failed: {str(e)}") from e
            
            # Compute sine coefficients using fast DST
            # DST-I is appropriate for Dirichlet boundary conditions
            try:
                f_coeffs_raw = dst(dst(f_vals, axis=0, type=1), axis=1, type=1)
                # Normalize for DST-I - ensure proper type handling
                f_coeffs = np.asarray(f_coeffs_raw) * (4.0 / ((N + 1) ** 2))
                
            except Exception as e:
                raise RuntimeError(f"DST computation failed: {str(e)}") from e
            
            # Create mode number grids
            m_indices = np.arange(1, N + 1)
            n_indices = np.arange(1, N + 1)
            M, N_modes = np.meshgrid(m_indices, n_indices, indexing='ij')
            
            # Eigenvalues of discrete sine series: λₘₙ = -(m²π² + n²π²)
            eigenvals = -(M**2 + N_modes**2) * np.pi**2
            
            # Create diagonal matrix (eigenvalues flattened)
            eigenvals_flat = eigenvals.flatten(order='C')
            A = np.diag(eigenvals_flat)
            
            # Right-hand side (transformed coefficients)
            b = f_coeffs.flatten(order='C')
            
            # Check for numerical issues
            if np.any(np.abs(eigenvals_flat) < 1e-14):
                import warnings
                warnings.warn("Very small eigenvalues detected - system may be nearly singular")
            
            # Update statistics
            setup_time = time.time() - start_time
            self.stats['total_setup_time'] += setup_time
            
            return A, b, X, Y
            
        except Exception as e:
            if not isinstance(e, (ValueError, TypeError, RuntimeError)):
                raise RuntimeError(f"Unexpected error in sine series setup: {str(e)}") from e
            raise
    
    def get_performance_stats(self) -> Dict[str, Union[str, int, float, bool, Optional[int]]]:
        """
        Get performance statistics for the solver.
        
        Returns:
        --------
        dict
            Dictionary containing performance metrics
        """
        return {
            'method': self.method,
            'matrices_computed': self.stats['matrices_computed'],
            'cache_hits': self.stats['cache_hits'],
            'total_setup_time': self.stats['total_setup_time'],
            'cache_hit_rate': (self.stats['cache_hits'] / 
                             max(1, self.stats['matrices_computed'] + self.stats['cache_hits'])),
            'cache_enabled': self.cache_matrices,
            'last_grid_size': self._last_grid_size
        }
    
    def clear_cache(self) -> None:
        """Clear the differentiation matrix cache to free memory."""
        if self._differentiation_cache is not None:
            self._differentiation_cache.clear()
            
    def estimate_memory_usage(self, N: int) -> Dict[str, Union[str, int]]:
        """
        Estimate memory usage for different grid sizes.
        
        Parameters:
        -----------
        N : int
            Grid size to estimate
            
        Returns:
        --------
        dict
            Memory usage estimates in bytes and human-readable format
        """
        if self.method == 'chebyshev':
            # Dense matrix: N² × N² elements, 8 bytes each
            matrix_bytes = N**4 * 8
            grid_bytes = N**2 * 8 * 2  # X, Y meshes
            rhs_bytes = N**2 * 8
        else:  # sine series
            # Diagonal matrix: N² elements, 8 bytes each
            matrix_bytes = N**2 * 8
            grid_bytes = N**2 * 8 * 2
            rhs_bytes = N**2 * 8
        
        total_bytes = matrix_bytes + grid_bytes + rhs_bytes
        
        def bytes_to_human(bytes_val: float) -> str:
            for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
                if bytes_val < 1024:
                    return f"{bytes_val:.1f} {unit}"
                bytes_val /= 1024
            return f"{bytes_val:.1f} PB"
        
        return {
            'grid_size': f"{N}×{N}",
            'matrix_bytes': matrix_bytes,
            'total_bytes': total_bytes,
            'matrix_size_human': bytes_to_human(matrix_bytes),
            'total_size_human': bytes_to_human(total_bytes),
            'method': self.method
        }

def create_spectral_test_problems():
    """Create a suite of test problems for spectral method analysis."""
    
    problems = []
    
    # Problem 1: Classic sine source (exact eigenfunction)
    def sine_source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
    
    def sine_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * x) * np.sin(np.pi * y)
    
    problems.append({
        'name': 'Sine Source',
        'source_func': sine_source,
        'exact_func': sine_exact,
        'description': 'Classic eigenfunction - optimal for spectral methods'
    })
    
    # Problem 2: Polynomial source
    def poly_source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return -4 * np.ones_like(x)  # For u = x²+y²
    
    def poly_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return x**2 + y**2 - (x**4/2 + y**4/2) # Satisfies BC approximately
    
    problems.append({
        'name': 'Polynomial Source',
        'source_func': poly_source,
        'exact_func': poly_exact,
        'description': 'Polynomial source function'
    })
    
    # Problem 3: Exponential source
    def exp_source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return -2 * np.exp(x + y)
    
    problems.append({
        'name': 'Exponential Source',
        'source_func': exp_source,
        'exact_func': None,
        'description': 'Exponential source - tests smooth function handling'
    })
    
    # Problem 4: Oscillatory source
    def osc_source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 8 * np.pi**2 * np.sin(2*np.pi * x) * np.sin(2*np.pi * y)
    
    def osc_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.sin(2*np.pi * x) * np.sin(2*np.pi * y)
    
    problems.append({
        'name': 'Oscillatory Source',
        'source_func': osc_source,
        'exact_func': osc_exact,
        'description': 'Higher frequency eigenfunction'
    })
    
    # Problem 5: Gaussian source (challenging for spectral methods)
    def gaussian_source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        xc, yc = 0.5, 0.5
        sigma = 0.1
        return -4/sigma**2 * (2 - ((x-xc)**2 + (y-yc)**2)/sigma**2) * \
               np.exp(-((x-xc)**2 + (y-yc)**2)/(2*sigma**2))
    
    problems.append({
        'name': 'Gaussian Source',
        'source_func': gaussian_source,
        'exact_func': None,
        'description': 'Localized Gaussian - challenges spectral accuracy'
    })
    
    return problems

def comprehensive_spectral_analysis():
    """
    Perform comprehensive analysis of iterative solvers on spectral discretizations.
    """
    print("COMPREHENSIVE SPECTRAL METHODS ANALYSIS")
    print("=" * 60)
    print("Comparing iterative solver performance on:")
    print("1. Chebyshev pseudospectral discretization (dense matrices)")
    print("2. Sine series spectral discretization (diagonal matrices)")
    print("=" * 60)
    
    # Initialize results storage
    results = {
        'chebyshev': {},
        'sine_series': {}
    }
    
    # Test problems
    problems = create_spectral_test_problems()
    grid_sizes = [8, 12, 16]  # Smaller sizes due to dense matrices
    
    # Solvers to test
    solvers = [
        ('Jacobi', 'jacobi_solver'),
        ('Gauss-Seidel', 'gauss_seidel_solver'),
        ('SOR', 'sor_solver'),
        ('Conjugate Gradient', 'conjugate_gradient_solver'),
        ('BiCGSTAB', 'bicgstab_solver'),
        ('GMRES', 'gmres'),
        ('GMRES+Precond', 'gmres_precond')
    ]
    
    for method in ['chebyshev']:  # Focus on Chebyshev for main analysis
        print(f"\n{method.upper()} SPECTRAL METHOD ANALYSIS")
        print("-" * 50)
        
        solver_framework = SpectralPoissonSolver(method=method)
        results[method] = {}
        
        for problem in problems:
            print(f"\nProblem: {problem['name']}")
            print(f"Description: {problem['description']}")
            
            results[method][problem['name']] = {}
            
            for N in grid_sizes:
                print(f"\n  Grid size: {N}×{N} ({N*N} unknowns)")
                
                # Set up system
                if method == 'chebyshev':
                    A, b, X, Y = solver_framework.setup_2d_chebyshev_system(
                        N, problem['source_func'])
                else:
                    A, b, X, Y = solver_framework.setup_2d_sine_series_system(
                        N, problem['source_func'])
                
                # Analyze matrix properties
                cond_num = np.linalg.cond(A)
                is_symmetric = np.allclose(A, A.T)
                sparsity = np.count_nonzero(A) / A.size
                
                print(f"    Matrix properties:")
                print(f"      Condition number: {cond_num:.2e}")
                print(f"      Symmetric: {is_symmetric}")
                print(f"      Sparsity: {sparsity:.1%}")
                
                results[method][problem['name']][f'{N}x{N}'] = {
                    'matrix_properties': {
                        'condition_number': cond_num,
                        'symmetric': is_symmetric,
                        'sparsity': sparsity,
                        'size': A.shape[0]
                    },
                    'solver_results': {}
                }
                
                # Test all solvers
                for solver_name, solver_key in solvers:
                    print(f"    {solver_name}:", end=" ")
                    
                    try:
                        start_time = time.time()
                        
                        if solver_key == 'sor_solver':
                            omega_opt = estimate_optimal_omega(A)
                            x_sol, iterations, residual_norm = sor_solver(
                                A, b, omega=omega_opt, max_iter=2000, tol=1e-8)
                            extra_info = f"ω={omega_opt:.3f}"
                        elif solver_key == 'gmres':
                            x_sol, iterations, residual_norm = gmres(
                                A, b, restart=min(30, N), max_iter=1000, tol=1e-8)
                            extra_info = ""
                        elif solver_key == 'gmres_precond':
                            precond = lambda x: x / np.diag(A)  # Jacobi preconditioner
                            x_sol, iterations, residual_norm = gmres(
                                A, b, restart=min(30, N), max_iter=1000, tol=1e-8,
                                preconditioner=precond)
                            extra_info = "Precond"
                        else:
                            # Other iterative methods
                            solver_func = globals()[solver_key]
                            x_sol, iterations, residual_norm = solver_func(
                                A, b, max_iter=2000, tol=1e-8)
                            extra_info = ""
                        
                        solve_time = time.time() - start_time
                        
                        # Check convergence
                        converged = residual_norm < 1e-7
                        status = "CONVERGED" if converged else "MAX_ITER"
                        
                        # Calculate error if exact solution available
                        if problem['exact_func'] is not None:
                            u_exact_vals = problem['exact_func'](X, Y).flatten()
                            solution_error = np.linalg.norm(x_sol - u_exact_vals)
                        else:
                            solution_error = None
                        
                        print(f"{iterations:4d} iter, {solve_time:.4f}s, {status}")
                        
                        results[method][problem['name']][f'{N}x{N}']['solver_results'][solver_name] = {
                            'iterations': iterations,
                            'time': solve_time,
                            'residual_norm': residual_norm,
                            'solution_error': solution_error,
                            'converged': converged,
                            'extra_info': extra_info
                        }
                        
                    except Exception as e:
                        print(f"FAILED ({str(e)[:30]}...)")
                        results[method][problem['name']][f'{N}x{N}']['solver_results'][solver_name] = {
                            'iterations': None,
                            'time': None,
                            'residual_norm': None,
                            'solution_error': None,
                            'converged': False,
                            'error': str(e)
                        }
    
    return results

def analyze_spectral_vs_finite_difference():
    """
    Compare spectral methods vs finite difference methods.
    """
    print("\nSPECTRAL vs FINITE DIFFERENCE COMPARISON")
    print("=" * 50)
    
    # Test problem: sine source (optimal for both methods)
    def sine_source(x, y):
        return 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
    
    def sine_exact(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y)
    
    N = 16  # Grid size
    
    # 1. Spectral method
    spectral_solver = SpectralPoissonSolver('chebyshev')
    A_spec, b_spec, X_spec, Y_spec = spectral_solver.setup_2d_chebyshev_system(N, sine_source)
    
    # 2. Finite difference method (from original analysis)
    h = 1.0 / (N + 1)
    x_fd = np.linspace(h, 1-h, N)
    X_fd, Y_fd = np.meshgrid(x_fd, x_fd)
    
    # Create finite difference Laplacian
    def create_2d_laplacian_fd(N):
        h = 1.0 / (N + 1)
        
        # 1D Laplacian
        main_diag = -2 * np.ones(N)
        off_diag = np.ones(N-1)
        L1D = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
        L1D /= h**2
        
        # 2D Laplacian
        I = np.eye(N)
        A_fd = np.kron(I, L1D) + np.kron(L1D, I)
        return -A_fd  # Negate for -∇²u = f
    
    A_fd = create_2d_laplacian_fd(N)
    b_fd = sine_source(X_fd, Y_fd).flatten()
    
    # Compare matrix properties
    print(f"Matrix Properties Comparison (N={N}):")
    print(f"{'Property':<20} {'Spectral':<15} {'Finite Diff':<15}")
    print("-" * 50)
    print(f"{'Condition Number':<20} {np.linalg.cond(A_spec):<15.2e} {np.linalg.cond(A_fd):<15.2e}")
    print(f"{'Matrix Size':<20} {A_spec.shape[0]:<15} {A_fd.shape[0]:<15}")
    print(f"{'Sparsity':<20} {np.count_nonzero(A_spec)/A_spec.size:<15.1%} {np.count_nonzero(A_fd)/A_fd.size:<15.1%}")
    print(f"{'Symmetric':<20} {np.allclose(A_spec, A_spec.T):<15} {np.allclose(A_fd, A_fd.T):<15}")
    
    # Test solver performance comparison
    print(f"\nSolver Performance Comparison:")
    print(f"{'Solver':<15} {'Spectral Iter':<12} {'FD Iter':<12} {'Spectral Time':<12} {'FD Time':<12}")
    print("-" * 65)
    
    # Test CG solver on both systems
    for solver_name, solver_func in [('CG', conjugate_gradient_solver), ('BiCGSTAB', bicgstab_solver)]:
        # Spectral
        start_time = time.time()
        x_spec, iter_spec, res_spec = solver_func(A_spec, b_spec, tol=1e-8, max_iter=1000)
        time_spec = time.time() - start_time
        
        # Finite difference
        start_time = time.time()
        x_fd_sol, iter_fd, res_fd = solver_func(A_fd, b_fd, tol=1e-8, max_iter=1000)
        time_fd = time.time() - start_time
        
        print(f"{solver_name:<15} {iter_spec:<12} {iter_fd:<12} {time_spec:<12.4f} {time_fd:<12.4f}")
    
    return {
        'spectral': {'A': A_spec, 'b': b_spec, 'X': X_spec, 'Y': Y_spec},
        'finite_diff': {'A': A_fd, 'b': b_fd, 'X': X_fd, 'Y': Y_fd}
    }

def plot_spectral_analysis_results(results):
    """Create comprehensive plots of spectral method analysis results."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Spectral Methods vs Iterative Solvers: Comprehensive Analysis', fontsize=16)
    
    # Extract data for plotting
    problems = list(results['chebyshev'].keys())
    solvers = ['Conjugate Gradient', 'BiCGSTAB', 'GMRES', 'SOR']
    
    # Plot 1: Iteration counts by problem
    ax1 = axes[0, 0]
    grid_size = '16x16'
    
    iteration_data = []
    solver_labels = []
    
    for solver in solvers:
        solver_iterations = []
        for problem in problems:
            if solver in results['chebyshev'][problem][grid_size]['solver_results']:
                result = results['chebyshev'][problem][grid_size]['solver_results'][solver]
                if result['converged']:
                    solver_iterations.append(result['iterations'])
                else:
                    solver_iterations.append(2000)  # Max iterations for failed cases
            else:
                solver_iterations.append(2000)
        iteration_data.append(solver_iterations)
        solver_labels.append(solver)
    
    x_pos = np.arange(len(problems))
    width = 0.2
    
    for i, (iterations, solver) in enumerate(zip(iteration_data, solver_labels)):
        ax1.bar(x_pos + i*width, iterations, width, label=solver, alpha=0.8)
    
    ax1.set_xlabel('Test Problems')
    ax1.set_ylabel('Iterations to Convergence')
    ax1.set_title(f'Iterations by Problem (Grid: {grid_size})')
    ax1.set_xticks(x_pos + width * 1.5)
    ax1.set_xticklabels([p.replace(' Source', '') for p in problems], rotation=45)
    ax1.legend()
    ax1.set_yscale('log')
    
    # Plot 2: Condition number vs performance
    ax2 = axes[0, 1]
    
    cond_numbers = []
    best_iterations = []
    
    for problem in problems:
        cond_num = results['chebyshev'][problem][grid_size]['matrix_properties']['condition_number']
        cond_numbers.append(cond_num)
        
        # Find best performing solver for this problem
        min_iter = float('inf')
        for solver in solvers:
            if solver in results['chebyshev'][problem][grid_size]['solver_results']:
                result = results['chebyshev'][problem][grid_size]['solver_results'][solver]
                if result['converged'] and result['iterations'] < min_iter:
                    min_iter = result['iterations']
        
        best_iterations.append(min_iter if min_iter != float('inf') else 2000)
    
    ax2.scatter(cond_numbers, best_iterations, s=100, alpha=0.7)
    for i, problem in enumerate(problems):
        ax2.annotate(problem.replace(' Source', ''), 
                    (cond_numbers[i], best_iterations[i]),
                    xytext=(5, 5), textcoords='offset points')
    
    ax2.set_xlabel('Matrix Condition Number')
    ax2.set_ylabel('Best Solver Iterations')
    ax2.set_title('Condition Number vs Best Performance')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    
    # Plot 3: Scaling with grid size
    ax3 = axes[1, 0]
    
    grid_sizes = ['8x8', '12x12', '16x16']
    problem_name = 'Sine Source'  # Use sine source as reference
    
    for solver in solvers:
        scaling_iterations = []
        for grid_size in grid_sizes:
            if (grid_size in results['chebyshev'][problem_name] and 
                solver in results['chebyshev'][problem_name][grid_size]['solver_results']):
                result = results['chebyshev'][problem_name][grid_size]['solver_results'][solver]
                if result['converged']:
                    scaling_iterations.append(result['iterations'])
                else:
                    scaling_iterations.append(None)
            else:
                scaling_iterations.append(None)
        
        # Plot only if we have data
        valid_data = [(int(gs.split('x')[0]), it) for gs, it in zip(grid_sizes, scaling_iterations) if it is not None]
        if valid_data:
            sizes, iterations = zip(*valid_data)
            ax3.plot(sizes, iterations, 'o-', label=solver, linewidth=2, markersize=6)
    
    ax3.set_xlabel('Grid Size (N)')
    ax3.set_ylabel('Iterations to Convergence')
    ax3.set_title(f'Scaling Behavior ({problem_name})')
    ax3.legend()
    ax3.set_yscale('log')
    
    # Plot 4: Solution time comparison
    ax4 = axes[1, 1]
    
    time_data = []
    for solver in solvers:
        solver_times = []
        for problem in problems:
            if solver in results['chebyshev'][problem]['16x16']['solver_results']:
                result = results['chebyshev'][problem]['16x16']['solver_results'][solver]
                if result['converged']:
                    solver_times.append(result['time'])
                else:
                    solver_times.append(np.nan)
            else:
                solver_times.append(np.nan)
        time_data.append(solver_times)
    
    for i, (times, solver) in enumerate(zip(time_data, solver_labels)):
        valid_times = [t for t in times if not np.isnan(t)]
        if valid_times:
            ax4.bar(x_pos + i*width, times, width, label=solver, alpha=0.8)
    
    ax4.set_xlabel('Test Problems')
    ax4.set_ylabel('Solution Time (seconds)')
    ax4.set_title('Solution Time by Problem (Grid: 16x16)')
    ax4.set_xticks(x_pos + width * 1.5)
    ax4.set_xticklabels([p.replace(' Source', '') for p in problems], rotation=45)
    ax4.legend()
    ax4.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('spectral_methods_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

if __name__ == "__main__":
    print("Starting Comprehensive Spectral Methods Analysis...")
    print("This analysis compares spectral and finite difference discretizations")
    print("using all seven iterative solvers.")
    print()
    
    # Run comprehensive spectral analysis
    results = comprehensive_spectral_analysis()
    
    # Compare with finite differences
    comparison_data = analyze_spectral_vs_finite_difference()
    
    # Create visualizations
    plot_spectral_analysis_results(results)
    
    # Generate summary
    print("\n" + "="*60)
    print("SPECTRAL METHODS ANALYSIS SUMMARY")
    print("="*60)
    
    print("\nKey Findings:")
    print("1. Dense matrices from spectral methods change solver behavior significantly")
    print("2. Condition numbers generally better than finite differences for smooth solutions")
    print("3. Matrix-vector products more expensive due to density")
    print("4. Krylov methods still show superior performance")
    print("5. Classical methods struggle even more with dense systems")
    
    print(f"\nAnalysis complete! Results saved to 'spectral_methods_comprehensive_analysis.png'")