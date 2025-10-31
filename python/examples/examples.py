"""
GMRES Examples and Test Cases
============================

This script demonstrates how to use the GMRES implementation with various
test cases and examples.
"""

import numpy as np
import matplotlib.pyplot as plt
from gmres import gmres, create_test_matrix, jacobi_preconditioner
import time


def example_1_basic_usage():
    """
    Example 1: Basic GMRES usage with a simple linear system.
    """
    print("="*60)
    print("Example 1: Basic GMRES Usage")
    print("="*60)
    
    # Create a simple test problem
    n = 100
    np.random.seed(42)  # For reproducible results
    
    # Create a well-conditioned matrix
    A = create_test_matrix(n, condition_number=100)
    
    # Create exact solution and RHS
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    # Solve using GMRES
    print(f"Solving {n}x{n} linear system...")
    start_time = time.time()
    
    x_gmres, iterations, residual_norm = gmres(
        A, b, 
        restart=30, 
        max_iter=50, 
        tol=1e-10
    )
    
    solve_time = time.time() - start_time
    
    # Compute error
    error = np.linalg.norm(x_gmres - x_exact)
    
    print(f"Iterations: {iterations}")
    print(f"Final residual norm: {residual_norm:.2e}")
    print(f"Solution error: {error:.2e}")
    print(f"Solve time: {solve_time:.4f} seconds")
    print()


def example_2_with_preconditioner():
    """
    Example 2: GMRES with Jacobi preconditioner.
    """
    print("="*60)
    print("Example 2: GMRES with Jacobi Preconditioner")
    print("="*60)
    
    n = 200
    np.random.seed(42)
    
    # Create a more challenging problem
    A = create_test_matrix(n, condition_number=1e4)
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    # Create Jacobi preconditioner
    precond = jacobi_preconditioner(A)
    
    print(f"Solving {n}x{n} linear system with condition number ~1e4...")
    
    # Solve without preconditioner
    print("\nWithout preconditioner:")
    start_time = time.time()
    x1, iter1, res1 = gmres(A, b, restart=50, max_iter=100, tol=1e-10)
    time1 = time.time() - start_time
    error1 = np.linalg.norm(x1 - x_exact)
    
    print(f"  Iterations: {iter1}")
    print(f"  Residual norm: {res1:.2e}")
    print(f"  Error: {error1:.2e}")
    print(f"  Time: {time1:.4f} seconds")
    
    # Solve with preconditioner
    print("\nWith Jacobi preconditioner:")
    start_time = time.time()
    x2, iter2, res2 = gmres(A, b, restart=50, max_iter=100, tol=1e-10, 
                           preconditioner=precond)
    time2 = time.time() - start_time
    error2 = np.linalg.norm(x2 - x_exact)
    
    print(f"  Iterations: {iter2}")
    print(f"  Residual norm: {res2:.2e}")
    print(f"  Error: {error2:.2e}")
    print(f"  Time: {time2:.4f} seconds")
    
    print(f"\nSpeedup: {iter1/iter2:.2f}x reduction in iterations")
    print()


def example_3_convergence_monitoring():
    """
    Example 3: Monitor convergence history with callback function.
    """
    print("="*60)
    print("Example 3: Convergence Monitoring")
    print("="*60)
    
    n = 150
    np.random.seed(42)
    
    # Create test problem
    A = create_test_matrix(n, condition_number=500)
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    # Lists to store convergence history
    residual_history = []
    error_history = []
    
    def convergence_callback(x, residual_norm, iteration):
        """Callback function to monitor convergence."""
        error = np.linalg.norm(x - x_exact)
        residual_history.append(residual_norm)
        error_history.append(error)
        
        if iteration % 10 == 0:
            print(f"  Iteration {iteration}: residual = {residual_norm:.2e}, "
                  f"error = {error:.2e}")
    
    print(f"Solving {n}x{n} system with convergence monitoring...")
    
    x_gmres, iterations, final_residual = gmres(
        A, b, 
        restart=30, 
        max_iter=100, 
        tol=1e-12,
        callback=convergence_callback
    )
    
    print(f"\nFinal results:")
    print(f"  Total iterations: {iterations}")
    print(f"  Final residual: {final_residual:.2e}")
    print(f"  Final error: {error_history[-1]:.2e}")
    
    # Plot convergence history
    try:
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.semilogy(range(1, len(residual_history) + 1), residual_history, 'b-o')
        plt.xlabel('Iteration')
        plt.ylabel('Residual Norm')
        plt.title('Residual Convergence')
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.semilogy(range(1, len(error_history) + 1), error_history, 'r-s')
        plt.xlabel('Iteration')
        plt.ylabel('Error Norm')
        plt.title('Error Convergence')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('/Users/rameshkolluru/BQPDrive/GMRES_Python/convergence_plot.png', 
                   dpi=150, bbox_inches='tight')
        plt.show()
        print("\nConvergence plot saved as 'convergence_plot.png'")
        
    except ImportError:
        print("\nMatplotlib not available - skipping convergence plot")
    
    print()


def example_4_restart_comparison():
    """
    Example 4: Compare different restart values.
    """
    print("="*60)
    print("Example 4: Restart Parameter Comparison")
    print("="*60)
    
    n = 100
    np.random.seed(42)
    
    # Create test problem
    A = create_test_matrix(n, condition_number=1000)
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    restart_values = [10, 20, 30, 50]
    
    print(f"Comparing restart values for {n}x{n} system:")
    print(f"{'Restart':<10} {'Iterations':<12} {'Time (s)':<10} {'Error':<12}")
    print("-" * 50)
    
    for restart in restart_values:
        start_time = time.time()
        x_sol, iterations, residual = gmres(
            A, b, 
            restart=restart, 
            max_iter=200, 
            tol=1e-10
        )
        solve_time = time.time() - start_time
        error = np.linalg.norm(x_sol - x_exact)
        
        print(f"{restart:<10} {iterations:<12} {solve_time:<10.4f} {error:<12.2e}")
    
    print()


def example_5_sparse_like_problem():
    """
    Example 5: Simulate a sparse-like problem (e.g., from finite differences).
    """
    print("="*60)
    print("Example 5: Sparse-like Problem (Finite Difference)")
    print("="*60)
    
    def create_finite_difference_matrix(n):
        """Create a finite difference matrix for -d²u/dx² = f"""
        h = 1.0 / (n + 1)
        A = np.zeros((n, n))
        
        # Fill the tridiagonal matrix
        for i in range(n):
            A[i, i] = 2.0 / h**2
            if i > 0:
                A[i, i-1] = -1.0 / h**2
            if i < n-1:
                A[i, i+1] = -1.0 / h**2
        
        return A
    
    n = 200
    
    # Create finite difference matrix
    A = create_finite_difference_matrix(n)
    
    # Create RHS for a known solution (e.g., sin(πx))
    x_grid = np.linspace(0, 1, n+2)[1:-1]  # Interior points
    x_exact = np.sin(np.pi * x_grid)
    b = A @ x_exact
    
    print(f"Solving finite difference problem ({n} unknowns)...")
    
    # Solve with GMRES
    start_time = time.time()
    x_gmres, iterations, residual_norm = gmres(
        A, b, 
        restart=50, 
        max_iter=100, 
        tol=1e-12
    )
    solve_time = time.time() - start_time
    
    # Compute error
    error = np.linalg.norm(x_gmres - x_exact)
    
    print(f"Iterations: {iterations}")
    print(f"Residual norm: {residual_norm:.2e}")
    print(f"Solution error: {error:.2e}")
    print(f"Solve time: {solve_time:.4f} seconds")
    
    # Compare with direct solver
    start_time = time.time()
    x_direct = np.linalg.solve(A, b)
    direct_time = time.time() - start_time
    direct_error = np.linalg.norm(x_direct - x_exact)
    
    print(f"\nDirect solver comparison:")
    print(f"Direct solve time: {direct_time:.4f} seconds")
    print(f"Direct solve error: {direct_error:.2e}")
    print(f"Time ratio (GMRES/Direct): {solve_time/direct_time:.2f}")
    print()


def run_all_examples():
    """Run all examples."""
    print("GMRES Implementation Examples")
    print("============================\n")
    
    # Run all examples
    example_1_basic_usage()
    example_2_with_preconditioner()
    example_3_convergence_monitoring()
    example_4_restart_comparison()
    example_5_sparse_like_problem()
    
    print("="*60)
    print("All examples completed successfully!")
    print("="*60)


if __name__ == "__main__":
    run_all_examples()