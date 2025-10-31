"""
Iterative Solvers Comparison Module
===================================

This module implements various iterative solvers to compare with GMRES:
- Jacobi iteration
- Gauss-Seidel iteration  
- SOR (Successive Over-Relaxation) with optimal omega
- Conjugate Gradient (CG)
- BiCGSTAB (Biconjugate Gradient Stabilized)

All solvers are designed for comparison on the same Poisson boundary value problems.
"""

import numpy as np
import time
import warnings
from typing import Tuple, Optional, Callable

def jacobi_solver(A: np.ndarray, b: np.ndarray, x0: Optional[np.ndarray] = None, 
                 max_iter: int = 1000, tol: float = 1e-8, 
                 callback: Optional[Callable] = None) -> Tuple[np.ndarray, int, float]:
    """
    Solve Ax = b using Jacobi iteration.
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    x0 : ndarray, optional
        Initial guess (default: zero vector)
    max_iter : int
        Maximum number of iterations
    tol : float
        Convergence tolerance
    callback : callable, optional
        Callback function called each iteration
    
    Returns:
    --------
    x : ndarray
        Solution vector
    iterations : int
        Number of iterations
    residual_norm : float
        Final residual norm
    """
    n = len(b)
    if x0 is None:
        x0 = np.zeros(n)
    
    x = x0.copy()
    x_new = np.zeros(n)
    
    # Extract diagonal and off-diagonal parts
    D = np.diag(A)
    R = A - np.diag(D)
    
    for iteration in range(max_iter):
        # Jacobi update: x_new = D^(-1) * (b - R * x)
        x_new = (b - R @ x) / D
        
        # Check convergence
        residual = b - A @ x_new
        residual_norm = np.linalg.norm(residual)
        
        if callback:
            callback(x_new, residual_norm, iteration)
        
        if residual_norm < tol:
            return x_new, iteration + 1, residual_norm
        
        x = x_new.copy()
    
    # Final residual
    residual_norm = np.linalg.norm(b - A @ x)
    return x, max_iter, residual_norm

def gauss_seidel_solver(A: np.ndarray, b: np.ndarray, x0: Optional[np.ndarray] = None,
                       max_iter: int = 1000, tol: float = 1e-8,
                       callback: Optional[Callable] = None) -> Tuple[np.ndarray, int, float]:
    """
    Solve Ax = b using Gauss-Seidel iteration.
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    x0 : ndarray, optional
        Initial guess (default: zero vector)
    max_iter : int
        Maximum number of iterations
    tol : float
        Convergence tolerance
    callback : callable, optional
        Callback function called each iteration
    
    Returns:
    --------
    x : ndarray
        Solution vector
    iterations : int
        Number of iterations
    residual_norm : float
        Final residual norm
    """
    n = len(b)
    if x0 is None:
        x0 = np.zeros(n)
    
    x = x0.copy()
    
    for iteration in range(max_iter):
        x_old = x.copy()
        
        # Gauss-Seidel update using most recent values
        for i in range(n):
            sum_ax = 0.0
            for j in range(n):
                if i != j:
                    sum_ax += A[i, j] * x[j]
            x[i] = (b[i] - sum_ax) / A[i, i]
        
        # Check convergence
        residual = b - A @ x
        residual_norm = np.linalg.norm(residual)
        
        if callback:
            callback(x, residual_norm, iteration)
        
        if residual_norm < tol:
            return x, iteration + 1, residual_norm
    
    # Final residual
    residual_norm = np.linalg.norm(b - A @ x)
    return x, max_iter, residual_norm

def estimate_optimal_omega(A: np.ndarray, method: str = "spectral") -> float:
    """
    Estimate optimal relaxation parameter omega for SOR.
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    method : str
        Method for estimation ("spectral" or "young")
    
    Returns:
    --------
    omega : float
        Optimal relaxation parameter
    """
    n = A.shape[0]
    
    if method == "spectral":
        # For 2D Poisson with Dirichlet BC: omega = 2/(1 + sin(π/n))
        # Approximate based on matrix size
        h = 1.0 / np.sqrt(n)  # Approximate grid spacing
        omega_opt = 2.0 / (1.0 + np.sin(np.pi * h))
        return min(omega_opt, 1.95)  # Cap at 1.95 for stability
    
    elif method == "young":
        # Young's formula for optimal omega
        # Extract Jacobi iteration matrix
        D = np.diag(np.diag(A))
        L = np.tril(A, -1)
        U = np.triu(A, 1)
        
        try:
            # Jacobi iteration matrix: B = -D^(-1)(L + U)
            D_inv = np.diag(1.0 / np.diag(A))
            B_jacobi = -D_inv @ (L + U)
            
            # Spectral radius of Jacobi matrix
            eigenvals = np.linalg.eigvals(B_jacobi)
            rho_jacobi = np.max(np.abs(eigenvals))
            
            # Optimal omega
            if rho_jacobi < 1.0:
                omega_opt = 2.0 / (1.0 + np.sqrt(1.0 - rho_jacobi**2))
                return min(omega_opt, 1.95)
        except:
            pass
    
    # Fallback: use empirical estimate
    return 1.5

def sor_solver(A: np.ndarray, b: np.ndarray, omega: Optional[float] = None,
               x0: Optional[np.ndarray] = None, max_iter: int = 1000, tol: float = 1e-8,
               callback: Optional[Callable] = None) -> Tuple[np.ndarray, int, float]:
    """
    Solve Ax = b using SOR (Successive Over-Relaxation).
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    omega : float, optional
        Relaxation parameter (default: estimate optimal)
    x0 : ndarray, optional
        Initial guess (default: zero vector)
    max_iter : int
        Maximum number of iterations
    tol : float
        Convergence tolerance
    callback : callable, optional
        Callback function called each iteration
    
    Returns:
    --------
    x : ndarray
        Solution vector
    iterations : int
        Number of iterations
    residual_norm : float
        Final residual norm
    """
    n = len(b)
    if x0 is None:
        x0 = np.zeros(n)
    
    if omega is None:
        omega = estimate_optimal_omega(A)
    
    x = x0.copy()
    
    for iteration in range(max_iter):
        x_old = x.copy()
        
        # SOR update
        for i in range(n):
            sum_ax = 0.0
            for j in range(n):
                if i != j:
                    sum_ax += A[i, j] * x[j]
            
            # SOR formula: x_new[i] = (1-ω)*x_old[i] + ω*(b[i] - sum_ax)/A[i,i]
            x_gs = (b[i] - sum_ax) / A[i, i]  # Gauss-Seidel update
            x[i] = (1.0 - omega) * x_old[i] + omega * x_gs
        
        # Check convergence
        residual = b - A @ x
        residual_norm = np.linalg.norm(residual)
        
        if callback:
            callback(x, residual_norm, iteration)
        
        if residual_norm < tol:
            return x, iteration + 1, residual_norm
    
    # Final residual
    residual_norm = np.linalg.norm(b - A @ x)
    return x, max_iter, residual_norm

def conjugate_gradient_solver(A: np.ndarray, b: np.ndarray, x0: Optional[np.ndarray] = None,
                             max_iter: int = 1000, tol: float = 1e-8,
                             callback: Optional[Callable] = None) -> Tuple[np.ndarray, int, float]:
    """
    Solve Ax = b using Conjugate Gradient method (for symmetric positive definite A).
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix (must be symmetric positive definite)
    b : ndarray
        Right-hand side vector
    x0 : ndarray, optional
        Initial guess (default: zero vector)
    max_iter : int
        Maximum number of iterations
    tol : float
        Convergence tolerance
    callback : callable, optional
        Callback function called each iteration
    
    Returns:
    --------
    x : ndarray
        Solution vector
    iterations : int
        Number of iterations
    residual_norm : float
        Final residual norm
    """
    n = len(b)
    if x0 is None:
        x0 = np.zeros(n)
    
    x = x0.copy()
    r = b - A @ x  # Initial residual
    p = r.copy()   # Initial search direction
    
    for iteration in range(max_iter):
        # Check convergence
        residual_norm = np.linalg.norm(r)
        
        if callback:
            callback(x, residual_norm, iteration)
        
        if residual_norm < tol:
            return x, iteration, residual_norm
        
        # CG algorithm
        Ap = A @ p
        alpha = (r @ r) / (p @ Ap)
        
        x = x + alpha * p
        r_new = r - alpha * Ap
        
        beta = (r_new @ r_new) / (r @ r)
        p = r_new + beta * p
        
        r = r_new
    
    # Final residual
    residual_norm = np.linalg.norm(b - A @ x)
    return x, max_iter, residual_norm

def bicgstab_solver(A: np.ndarray, b: np.ndarray, x0: Optional[np.ndarray] = None,
                   max_iter: int = 1000, tol: float = 1e-8,
                   callback: Optional[Callable] = None) -> Tuple[np.ndarray, int, float]:
    """
    Solve Ax = b using BiCGSTAB (Biconjugate Gradient Stabilized) method.
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    x0 : ndarray, optional
        Initial guess (default: zero vector)
    max_iter : int
        Maximum number of iterations
    tol : float
        Convergence tolerance
    callback : callable, optional
        Callback function called each iteration
    
    Returns:
    --------
    x : ndarray
        Solution vector
    iterations : int
        Number of iterations
    residual_norm : float
        Final residual norm
    """
    n = len(b)
    if x0 is None:
        x0 = np.zeros(n)
    
    x = x0.copy()
    r = b - A @ x
    r_hat = r.copy()  # Arbitrary choice
    
    rho_old = 1.0
    alpha = 1.0
    omega = 1.0
    
    v = np.zeros(n)
    p = np.zeros(n)
    
    for iteration in range(max_iter):
        # Check convergence
        residual_norm = np.linalg.norm(r)
        
        if callback:
            callback(x, residual_norm, iteration)
        
        if residual_norm < tol:
            return x, iteration, residual_norm
        
        # BiCGSTAB algorithm
        rho = r_hat @ r
        
        if abs(rho) < 1e-14:
            break  # Algorithm breakdown
        
        if iteration == 0:
            p = r.copy()
        else:
            beta = (rho / rho_old) * (alpha / omega)
            p = r + beta * (p - omega * v)
        
        v = A @ p
        alpha = rho / (r_hat @ v)
        
        s = r - alpha * v
        
        # Check if we can terminate early
        if np.linalg.norm(s) < tol:
            x = x + alpha * p
            return x, iteration + 1, np.linalg.norm(s)
        
        t = A @ s
        omega = (t @ s) / (t @ t)
        
        x = x + alpha * p + omega * s
        r = s - omega * t
        
        if abs(omega) < 1e-14:
            break  # Algorithm breakdown
        
        rho_old = rho
    
    # Final residual
    residual_norm = np.linalg.norm(b - A @ x)
    return x, max_iter, residual_norm

# Dictionary of all available solvers
SOLVERS = {
    'Jacobi': jacobi_solver,
    'Gauss-Seidel': gauss_seidel_solver,
    'SOR': sor_solver,
    'Conjugate Gradient': conjugate_gradient_solver,
    'BiCGSTAB': bicgstab_solver
}

def compare_iterative_solvers(A: np.ndarray, b: np.ndarray, u_exact: np.ndarray,
                             solvers_to_test: Optional[list] = None,
                             initial_conditions: Optional[dict] = None,
                             max_iter: int = 2000, tol: float = 1e-8) -> dict:
    """
    Compare multiple iterative solvers on the same problem.
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    u_exact : ndarray
        Exact solution for error computation
    solvers_to_test : list, optional
        List of solver names to test (default: all)
    initial_conditions : dict, optional
        Dictionary of initial conditions to test
    max_iter : int
        Maximum iterations for each solver
    tol : float
        Convergence tolerance
    
    Returns:
    --------
    results : dict
        Dictionary containing results for each solver and initial condition
    """
    if solvers_to_test is None:
        solvers_to_test = list(SOLVERS.keys())
    
    if initial_conditions is None:
        initial_conditions = {
            'Zero': np.zeros(len(b)),
            'Random': 0.1 * np.random.randn(len(b))
        }
    
    results = {}
    
    print("ITERATIVE SOLVERS COMPARISON")
    print("=" * 60)
    print(f"Matrix size: {A.shape[0]}×{A.shape[1]}")
    print(f"Condition number: {np.linalg.cond(A):.2e}")
    print(f"Tolerance: {tol:.1e}")
    print()
    
    print(f"{'Solver':<15} {'Initial Guess':<15} {'Iterations':<12} {'Time(s)':<10} {'Final Error':<12} {'Converged':<10}")
    print("-" * 85)
    
    for solver_name in solvers_to_test:
        if solver_name not in SOLVERS:
            print(f"Unknown solver: {solver_name}")
            continue
        
        solver_func = SOLVERS[solver_name]
        results[solver_name] = {}
        
        for ic_name, x0 in initial_conditions.items():
            start_time = time.time()
            
            try:
                if solver_name == 'SOR':
                    # SOR needs omega parameter
                    omega_opt = estimate_optimal_omega(A)
                    x_sol, iterations, residual_norm = solver_func(
                        A, b, omega=omega_opt, x0=x0, max_iter=max_iter, tol=tol
                    )
                    extra_info = f"ω={omega_opt:.3f}"
                else:
                    x_sol, iterations, residual_norm = solver_func(
                        A, b, x0=x0, max_iter=max_iter, tol=tol
                    )
                    extra_info = ""
                
                solve_time = time.time() - start_time
                final_error = np.linalg.norm(x_sol - u_exact)
                converged = residual_norm < tol
                
                results[solver_name][ic_name] = {
                    'iterations': iterations,
                    'solve_time': solve_time,
                    'final_error': final_error,
                    'residual_norm': residual_norm,
                    'converged': converged,
                    'solution': x_sol,
                    'extra_info': extra_info
                }
                
                status = "Yes" if converged else "No"
                display_name = f"{solver_name} {extra_info}".strip()
                print(f"{display_name:<15} {ic_name:<15} {iterations:<12} {solve_time:<10.4f} {final_error:<12.2e} {status:<10}")
                
            except Exception as e:
                results[solver_name][ic_name] = {
                    'error': str(e),
                    'converged': False
                }
                print(f"{solver_name:<15} {ic_name:<15} {'FAILED':<12} - {str(e)[:30]}")
    
    return results

if __name__ == "__main__":
    # Quick test of all solvers
    print("Testing iterative solvers on a small problem...")
    
    # Create a simple 2D Poisson problem
    from boundary_problem_analysis import create_2d_poisson_with_boundaries
    
    N = 8
    A, b, u_exact, boundary_vals, h = create_2d_poisson_with_boundaries(N)
    
    # Test all solvers
    results = compare_iterative_solvers(A, b, u_exact, max_iter=500, tol=1e-8)
    
    print("\nTest completed successfully!")