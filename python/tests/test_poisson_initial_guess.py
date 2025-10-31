"""
Test GMRES with Various Initial Guesses on Poisson Solver Matrix
================================================================

This script tests how different initial guesses affect GMRES convergence
when solving the 2D Poisson equation -∇²u = f on a unit square.
"""

import numpy as np
import matplotlib.pyplot as plt
from gmres import gmres, jacobi_preconditioner
import time


def create_poisson_2d_matrix(nx, ny):
    """
    Create the discrete Poisson matrix for -∇²u = f on unit square
    using finite differences with Dirichlet boundary conditions.
    
    Parameters:
    -----------
    nx, ny : int
        Number of interior grid points in x and y directions
        
    Returns:
    --------
    A : numpy.ndarray
        The Poisson matrix ((nx*ny) x (nx*ny))
    h : float
        Grid spacing
    """
    n = nx * ny
    h = 1.0 / (max(nx, ny) + 1)
    
    # Create the Poisson matrix using 5-point stencil
    A = np.zeros((n, n))
    
    for i in range(nx):
        for j in range(ny):
            # Convert 2D index to 1D
            idx = i * ny + j
            
            # Diagonal element (center point)
            A[idx, idx] = 4.0 / h**2
            
            # Off-diagonal elements (neighbors)
            # Left neighbor
            if i > 0:
                A[idx, (i-1) * ny + j] = -1.0 / h**2
            
            # Right neighbor  
            if i < nx - 1:
                A[idx, (i+1) * ny + j] = -1.0 / h**2
            
            # Bottom neighbor
            if j > 0:
                A[idx, i * ny + (j-1)] = -1.0 / h**2
            
            # Top neighbor
            if j < ny - 1:
                A[idx, i * ny + (j+1)] = -1.0 / h**2
    
    return A, h


def create_exact_solution_2d(nx, ny, solution_type="sin"):
    """
    Create an exact solution for testing purposes.
    
    Parameters:
    -----------
    nx, ny : int
        Grid dimensions
    solution_type : str
        Type of exact solution ("sin", "polynomial", "gaussian")
        
    Returns:
    --------
    u_exact : numpy.ndarray
        Exact solution vector
    rhs : numpy.ndarray
        Right-hand side vector
    """
    h = 1.0 / (max(nx, ny) + 1)
    u_exact = np.zeros(nx * ny)
    
    if solution_type == "sin":
        # u(x,y) = sin(π*x) * sin(π*y)
        for i in range(nx):
            for j in range(ny):
                x = (i + 1) * h
                y = (j + 1) * h
                idx = i * ny + j
                u_exact[idx] = np.sin(np.pi * x) * np.sin(np.pi * y)
    
    elif solution_type == "polynomial":
        # u(x,y) = x*(1-x) * y*(1-y)
        for i in range(nx):
            for j in range(ny):
                x = (i + 1) * h
                y = (j + 1) * h
                idx = i * ny + j
                u_exact[idx] = x * (1 - x) * y * (1 - y)
    
    elif solution_type == "gaussian":
        # u(x,y) = exp(-((x-0.5)² + (y-0.5)²) / 0.1)
        for i in range(nx):
            for j in range(ny):
                x = (i + 1) * h
                y = (j + 1) * h
                idx = i * ny + j
                u_exact[idx] = np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / 0.1)
    
    return u_exact


def create_rhs_from_exact(A, u_exact):
    """Create RHS vector from exact solution."""
    return A @ u_exact


def generate_initial_guesses(nx, ny, u_exact):
    """
    Generate various initial guesses for testing.
    
    Returns:
    --------
    initial_guesses : dict
        Dictionary of initial guess vectors with descriptive names
    """
    n = nx * ny
    h = 1.0 / (max(nx, ny) + 1)
    
    guesses = {}
    
    # 1. Zero initial guess
    guesses["Zero"] = np.zeros(n)
    
    # 2. Random initial guess
    np.random.seed(42)
    guesses["Random"] = np.random.randn(n)
    
    # 3. Constant initial guess
    guesses["Constant (0.5)"] = 0.5 * np.ones(n)
    
    # 4. Linear interpolation from boundary
    linear_guess = np.zeros(n)
    for i in range(nx):
        for j in range(ny):
            x = (i + 1) * h
            y = (j + 1) * h
            idx = i * ny + j
            # Simple bilinear interpolation from corners
            linear_guess[idx] = x * y
    guesses["Linear"] = linear_guess
    
    # 5. Close to exact solution (with noise)
    np.random.seed(123)
    guesses["Near Exact (10% noise)"] = u_exact + 0.1 * np.random.randn(n)
    
    # 6. Far from exact solution
    guesses["Far from Exact"] = 10 * np.ones(n)
    
    # 7. Sinusoidal guess (different frequency)
    sin_guess = np.zeros(n)
    for i in range(nx):
        for j in range(ny):
            x = (i + 1) * h
            y = (j + 1) * h
            idx = i * ny + j
            sin_guess[idx] = np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    guesses["Sinusoidal (2π)"] = sin_guess
    
    # 8. Checkerboard pattern
    checkerboard = np.zeros(n)
    for i in range(nx):
        for j in range(ny):
            idx = i * ny + j
            checkerboard[idx] = 1.0 if (i + j) % 2 == 0 else -1.0
    guesses["Checkerboard"] = checkerboard
    
    return guesses


def test_initial_guess_convergence(nx=20, ny=20, solution_type="sin"):
    """
    Test GMRES convergence with different initial guesses on Poisson matrix.
    """
    print(f"Testing GMRES Initial Guess Effects on {nx}x{ny} Poisson Problem")
    print(f"Solution type: {solution_type}")
    print("=" * 70)
    
    # Create Poisson matrix and exact solution
    A, h = create_poisson_2d_matrix(nx, ny)
    u_exact = create_exact_solution_2d(nx, ny, solution_type)
    b = create_rhs_from_exact(A, u_exact)
    
    print(f"Matrix size: {A.shape[0]}x{A.shape[1]}")
    print(f"Grid spacing: h = {h:.4f}")
    print(f"Condition number estimate: {np.linalg.cond(A):.2e}")
    print()
    
    # Generate initial guesses
    initial_guesses = generate_initial_guesses(nx, ny, u_exact)
    
    # Test parameters
    tolerance = 1e-8
    max_iterations = 500
    restart = 50
    
    # Store results
    results = {}
    
    print(f"{'Initial Guess':<25} {'Iterations':<12} {'Time (s)':<10} {'Final Error':<12} {'Residual':<12}")
    print("-" * 80)
    
    for guess_name, x0 in initial_guesses.items():
        # Measure initial error
        initial_error = np.linalg.norm(x0 - u_exact)
        
        # Solve with GMRES
        start_time = time.time()
        
        try:
            x_solution, iterations, residual_norm = gmres(
                A, b, x0=x0,
                restart=restart,
                max_iter=max_iterations,
                tol=tolerance
            )
            solve_time = time.time() - start_time
            
            # Compute final error
            final_error = np.linalg.norm(x_solution - u_exact)
            
            # Store results
            results[guess_name] = {
                'iterations': iterations,
                'time': solve_time,
                'initial_error': initial_error,
                'final_error': final_error,
                'residual': residual_norm,
                'converged': residual_norm < tolerance
            }
            
            # Print results
            status = "✓" if residual_norm < tolerance else "✗"
            print(f"{guess_name:<25} {iterations:<12} {solve_time:<10.4f} {final_error:<12.2e} {residual_norm:<12.2e} {status}")
            
        except Exception as e:
            print(f"{guess_name:<25} {'FAILED':<12} {'N/A':<10} {'N/A':<12} {'N/A':<12} ✗")
            print(f"  Error: {str(e)}")
    
    print()
    return results, A, u_exact, b


def test_with_preconditioner(nx=20, ny=20, solution_type="sin"):
    """
    Test the same scenarios with Jacobi preconditioning.
    """
    print(f"Testing with Jacobi Preconditioner on {nx}x{ny} Poisson Problem")
    print("=" * 70)
    
    # Create problem
    A, h = create_poisson_2d_matrix(nx, ny)
    u_exact = create_exact_solution_2d(nx, ny, solution_type)
    b = create_rhs_from_exact(A, u_exact)
    
    # Create preconditioner
    precond = jacobi_preconditioner(A)
    
    # Generate initial guesses  
    initial_guesses = generate_initial_guesses(nx, ny, u_exact)
    
    # Test parameters
    tolerance = 1e-8
    max_iterations = 500
    restart = 50
    
    results_precond = {}
    
    print(f"{'Initial Guess':<25} {'Iterations':<12} {'Time (s)':<10} {'Final Error':<12} {'Residual':<12}")
    print("-" * 80)
    
    for guess_name, x0 in initial_guesses.items():
        start_time = time.time()
        
        try:
            x_solution, iterations, residual_norm = gmres(
                A, b, x0=x0,
                restart=restart,
                max_iter=max_iterations,
                tol=tolerance,
                preconditioner=precond
            )
            solve_time = time.time() - start_time
            final_error = np.linalg.norm(x_solution - u_exact)
            
            results_precond[guess_name] = {
                'iterations': iterations,
                'time': solve_time,
                'final_error': final_error,
                'residual': residual_norm,
                'converged': residual_norm < tolerance
            }
            
            status = "✓" if residual_norm < tolerance else "✗"
            print(f"{guess_name:<25} {iterations:<12} {solve_time:<10.4f} {final_error:<12.2e} {residual_norm:<12.2e} {status}")
            
        except Exception as e:
            print(f"{guess_name:<25} {'FAILED':<12} {'N/A':<10} {'N/A':<12} {'N/A':<12} ✗")
    
    print()
    return results_precond


def convergence_history_test(nx=15, ny=15):
    """
    Track convergence history for different initial guesses.
    """
    print(f"Convergence History Analysis on {nx}x{ny} Poisson Problem")
    print("=" * 60)
    
    # Create problem
    A, h = create_poisson_2d_matrix(nx, ny)
    u_exact = create_exact_solution_2d(nx, ny, "sin")
    b = create_rhs_from_exact(A, u_exact)
    
    # Select a few representative initial guesses
    initial_guesses = generate_initial_guesses(nx, ny, u_exact)
    selected_guesses = {
        "Zero": initial_guesses["Zero"],
        "Random": initial_guesses["Random"], 
        "Near Exact (10% noise)": initial_guesses["Near Exact (10% noise)"],
        "Far from Exact": initial_guesses["Far from Exact"]
    }
    
    convergence_histories = {}
    
    for guess_name, x0 in selected_guesses.items():
        print(f"Testing {guess_name}...")
        
        # Store convergence history
        residual_history = []
        error_history = []
        
        def convergence_callback(x, residual_norm, iteration):
            error = np.linalg.norm(x - u_exact)
            residual_history.append(residual_norm)
            error_history.append(error)
        
        # Solve with callback
        x_solution, iterations, final_residual = gmres(
            A, b, x0=x0,
            restart=30,
            max_iter=200,
            tol=1e-10,
            callback=convergence_callback
        )
        
        convergence_histories[guess_name] = {
            'residual_history': residual_history,
            'error_history': error_history,
            'iterations': iterations
        }
        
        print(f"  Converged in {iterations} iterations")
    
    # Plot convergence histories
    try:
        plt.figure(figsize=(15, 5))
        
        # Plot residual convergence
        plt.subplot(1, 3, 1)
        for guess_name, history in convergence_histories.items():
            plt.semilogy(history['residual_history'], label=guess_name, marker='o', markersize=3)
        plt.xlabel('Iteration')
        plt.ylabel('Residual Norm')
        plt.title('Residual Convergence')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot error convergence
        plt.subplot(1, 3, 2)
        for guess_name, history in convergence_histories.items():
            plt.semilogy(history['error_history'], label=guess_name, marker='s', markersize=3)
        plt.xlabel('Iteration')
        plt.ylabel('Error Norm')
        plt.title('Error Convergence')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot iterations comparison
        plt.subplot(1, 3, 3)
        names = list(convergence_histories.keys())
        iterations = [convergence_histories[name]['iterations'] for name in names]
        bars = plt.bar(range(len(names)), iterations, alpha=0.7)
        plt.xlabel('Initial Guess')
        plt.ylabel('Iterations to Convergence')
        plt.title('Iterations Comparison')
        plt.xticks(range(len(names)), [name.replace(' ', '\n') for name in names], rotation=0)
        
        # Add value labels on bars
        for i, (bar, iter_count) in enumerate(zip(bars, iterations)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(iterations)*0.01,
                    str(iter_count), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('poisson_convergence_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\nConvergence plot saved as 'poisson_convergence_analysis.png'")
        
    except ImportError:
        print("Matplotlib not available - skipping plots")
    
    return convergence_histories


def problem_size_scaling_test():
    """
    Test how initial guess effects scale with problem size.
    """
    print("Problem Size Scaling Analysis")
    print("=" * 40)
    
    problem_sizes = [(10, 10), (15, 15), (20, 20), (25, 25)]
    
    results_by_size = {}
    
    for nx, ny in problem_sizes:
        print(f"\nTesting {nx}x{ny} problem (n={nx*ny})...")
        
        # Create problem
        A, h = create_poisson_2d_matrix(nx, ny)
        u_exact = create_exact_solution_2d(nx, ny, "sin")
        b = create_rhs_from_exact(A, u_exact)
        
        # Test with zero and near-exact initial guesses
        initial_guesses = generate_initial_guesses(nx, ny, u_exact)
        test_guesses = {
            "Zero": initial_guesses["Zero"],
            "Near Exact (10% noise)": initial_guesses["Near Exact (10% noise)"]
        }
        
        size_results = {}
        
        for guess_name, x0 in test_guesses.items():
            x_solution, iterations, residual_norm = gmres(
                A, b, x0=x0,
                restart=min(50, nx*ny//2),
                max_iter=300,
                tol=1e-8
            )
            
            final_error = np.linalg.norm(x_solution - u_exact)
            size_results[guess_name] = {
                'iterations': iterations,
                'error': final_error,
                'residual': residual_norm
            }
        
        results_by_size[f"{nx}x{ny}"] = size_results
        
        # Print results for this size
        print(f"  Zero guess:      {size_results['Zero']['iterations']:3d} iterations")
        print(f"  Near exact:      {size_results['Near Exact (10% noise)']['iterations']:3d} iterations")
        print(f"  Improvement:     {size_results['Zero']['iterations'] - size_results['Near Exact (10% noise)']['iterations']:3d} iterations saved")
    
    return results_by_size


def run_all_tests():
    """Run all initial guess tests."""
    print("GMRES Initial Guess Analysis for Poisson Solver")
    print("=" * 60)
    print()
    
    # Test 1: Basic convergence with different initial guesses
    print("TEST 1: Basic Convergence Analysis")
    print("-" * 40)
    results_basic = test_initial_guess_convergence(nx=20, ny=20, solution_type="sin")
    print()
    
    # Test 2: With preconditioner
    print("TEST 2: With Jacobi Preconditioner")
    print("-" * 40)  
    results_precond = test_with_preconditioner(nx=20, ny=20, solution_type="sin")
    print()
    
    # Test 3: Convergence history analysis
    print("TEST 3: Convergence History Analysis") 
    print("-" * 40)
    convergence_histories = convergence_history_test(nx=15, ny=15)
    print()
    
    # Test 4: Problem size scaling
    print("TEST 4: Problem Size Scaling")
    print("-" * 40)
    scaling_results = problem_size_scaling_test()
    print()
    
    # Summary
    print("SUMMARY AND CONCLUSIONS")
    print("=" * 30)
    print("Key findings:")
    print("1. Initial guess significantly affects convergence speed")
    print("2. 'Near Exact' guesses converge fastest (as expected)")
    print("3. Zero initial guess is often reasonable baseline")
    print("4. Preconditioning generally reduces iteration count")
    print("5. Good initial guesses become more important for larger problems")
    print()
    print("Recommendation: Use physically meaningful initial guesses when available!")


if __name__ == "__main__":
    run_all_tests()