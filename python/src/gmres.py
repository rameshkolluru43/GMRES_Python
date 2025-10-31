"""
GMRES (Generalized Minimal Residual) Solver
===========================================

This module implements the GMRES iterative method for solving linear systems Ax = b.
GMRES is particularly effective for nonsymmetric and indefinite problems.

Author: Python Implementation
Date: October 2025
"""

import numpy as np
from typing import Tuple, Optional, Callable
import warnings


def gmres(A: np.ndarray, 
          b: np.ndarray, 
          x0: Optional[np.ndarray] = None,
          restart: int = 50,
          max_iter: int = 100,
          tol: float = 1e-6,
          preconditioner: Optional[Callable] = None,
          callback: Optional[Callable] = None) -> Tuple[np.ndarray, int, float]:
    """
    Solve the linear system Ax = b using the GMRES method.
    
    Parameters:
    -----------
    A : numpy.ndarray
        Coefficient matrix (n x n)
    b : numpy.ndarray
        Right-hand side vector (n,)
    x0 : numpy.ndarray, optional
        Initial guess (n,). If None, uses zero vector.
    restart : int, default=50
        Number of iterations before restart
    max_iter : int, default=100
        Maximum number of iterations
    tol : float, default=1e-6
        Convergence tolerance
    preconditioner : callable, optional
        Preconditioner function M^(-1)
    callback : callable, optional
        Callback function called at each iteration
        
    Returns:
    --------
    x : numpy.ndarray
        Solution vector
    iterations : int
        Number of iterations performed
    residual_norm : float
        Final residual norm
    """
    
    n = len(b)
    
    # Initialize solution vector
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    # Compute initial residual
    r0 = b - A @ x
    beta = np.linalg.norm(r0)
    
    if beta < tol:
        return x, 0, beta
    
    # Apply preconditioner to initial residual if provided
    if preconditioner is not None:
        r0 = preconditioner(r0)
        beta = np.linalg.norm(r0)
    
    # Main GMRES iteration loop
    total_iterations = 0
    residual_norm = beta  # Initialize residual_norm
    
    for outer_iter in range(max_iter):
        # Arnoldi process to build Krylov subspace
        V, H, beta_vec = arnoldi_process(A, r0, restart, preconditioner)
        
        # Solve least squares problem: min ||beta*e1 - H*y||
        y = solve_least_squares(H, beta_vec, restart)
        
        # Update solution
        x_new = x + V[:, :len(y)] @ y
        
        # Compute true residual (unpreconditioned)
        residual = b - A @ x_new
        residual_norm = np.linalg.norm(residual)
        total_iterations += len(y)
        
        # Call callback if provided
        if callback is not None:
            callback(x_new, residual_norm, total_iterations)
        
        # Check convergence
        if residual_norm < tol:
            return x_new, total_iterations, residual_norm
        
        # Prepare for restart
        x = x_new
        r0 = residual
        if preconditioner is not None:
            r0 = preconditioner(r0)
        beta = np.linalg.norm(r0)
    
    warnings.warn(f"GMRES did not converge after {total_iterations} iterations. "
                 f"Final residual norm: {residual_norm}")
    
    return x, total_iterations, residual_norm


def arnoldi_process(A: np.ndarray, 
                   v1: np.ndarray, 
                   m: int,
                   preconditioner: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform the Arnoldi process to build orthonormal basis for Krylov subspace.
    
    Parameters:
    -----------
    A : numpy.ndarray
        Coefficient matrix
    v1 : numpy.ndarray
        Starting vector
    m : int
        Maximum number of Arnoldi steps
    preconditioner : callable, optional
        Preconditioner function
        
    Returns:
    --------
    V : numpy.ndarray
        Orthonormal basis vectors (n x m+1)
    H : numpy.ndarray
        Upper Hessenberg matrix (m+1 x m)
    beta_vec : numpy.ndarray
        RHS vector for least squares problem
    """
    
    n = len(v1)
    V = np.zeros((n, m + 1))
    H = np.zeros((m + 1, m))
    
    # Normalize starting vector
    beta = np.linalg.norm(v1)
    V[:, 0] = v1 / beta
    
    # Create RHS vector for least squares
    beta_vec = np.zeros(m + 1)
    beta_vec[0] = beta
    
    for j in range(m):
        # Apply matrix-vector product
        w = A @ V[:, j]
        
        # Apply preconditioner if provided
        if preconditioner is not None:
            w = preconditioner(w)
        
        # Modified Gram-Schmidt orthogonalization
        for i in range(j + 1):
            H[i, j] = np.dot(V[:, i], w)
            w = w - H[i, j] * V[:, i]
        
        # Compute norm and check for breakdown
        H[j + 1, j] = np.linalg.norm(w)
        
        if H[j + 1, j] < 1e-12:  # Happy breakdown
            # For happy breakdown, we can solve exactly in the current subspace
            return V[:, :j+1], H[:j+1, :j+1], beta_vec[:j+1]
        
        # Normalize and store next basis vector
        V[:, j + 1] = w / H[j + 1, j]
    
    return V, H, beta_vec


def solve_least_squares(H: np.ndarray, 
                       beta_vec: np.ndarray, 
                       m: int) -> np.ndarray:
    """
    Solve the least squares problem min ||beta*e1 - H*y|| using Givens rotations.
    
    Parameters:
    -----------
    H : numpy.ndarray
        Upper Hessenberg matrix
    beta_vec : numpy.ndarray
        RHS vector
    m : int
        Size of the problem
        
    Returns:
    --------
    y : numpy.ndarray
        Solution to least squares problem
    """
    
    # Make copies to avoid modifying original arrays
    H_copy = H.copy()
    g = beta_vec.copy()
    
    # Apply Givens rotations to convert H to upper triangular
    for j in range(min(m, H_copy.shape[1])):
        if j + 1 < H_copy.shape[0] and abs(H_copy[j + 1, j]) > 1e-12:
            # Compute Givens rotation
            a = H_copy[j, j]
            b = H_copy[j + 1, j]
            r = np.sqrt(a**2 + b**2)
            c = a / r
            s = b / r
            
            # Apply rotation to H
            H_copy[j, j] = r
            H_copy[j + 1, j] = 0.0
            
            # Apply rotation to remaining columns of H
            for k in range(j + 1, H_copy.shape[1]):
                temp1 = c * H_copy[j, k] + s * H_copy[j + 1, k]
                temp2 = -s * H_copy[j, k] + c * H_copy[j + 1, k]
                H_copy[j, k] = temp1
                H_copy[j + 1, k] = temp2
            
            # Apply rotation to RHS vector
            temp1 = c * g[j] + s * g[j + 1]
            temp2 = -s * g[j] + c * g[j + 1]
            g[j] = temp1
            g[j + 1] = temp2
    
    # Back substitution to solve upper triangular system
    actual_size = min(m, H_copy.shape[1])
    y = np.zeros(actual_size)
    
    for i in range(actual_size - 1, -1, -1):
        if abs(H_copy[i, i]) < 1e-12:
            y[i] = 0.0
        else:
            y[i] = g[i]
            for j in range(i + 1, actual_size):
                y[i] -= H_copy[i, j] * y[j]
            y[i] /= H_copy[i, i]
    
    return y


def create_test_matrix(n: int, condition_number: float = 1e3) -> np.ndarray:
    """
    Create a test matrix with specified condition number.
    
    Parameters:
    -----------
    n : int
        Size of the matrix
    condition_number : float
        Desired condition number
        
    Returns:
    --------
    A : numpy.ndarray
        Test matrix
    """
    
    # Create random orthogonal matrix
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    
    # Create diagonal matrix with specified condition number
    singular_values = np.logspace(0, -np.log10(condition_number), n)
    D = np.diag(singular_values)
    
    # Create random orthogonal matrix for right multiplication
    R, _ = np.linalg.qr(np.random.randn(n, n))
    
    # Construct matrix A = Q * D * R^T
    A = Q @ D @ R.T
    
    return A


def jacobi_preconditioner(A: np.ndarray) -> Callable:
    """
    Create a Jacobi (diagonal) preconditioner.
    
    Parameters:
    -----------
    A : numpy.ndarray
        System matrix
        
    Returns:
    --------
    preconditioner : callable
        Preconditioner function
    """
    
    diag_inv = 1.0 / np.diag(A)
    
    def precond(x):
        return diag_inv * x
    
    return precond


if __name__ == "__main__":
    # This section will be executed when running the script directly
    print("GMRES implementation loaded successfully!")
    print("Use the functions in this module to solve linear systems.")