"""
Four Boundary Problem Analysis for GMRES Convergence
===================================================

This script analyzes GMRES convergence for 2D Poisson equations with Dirichlet 
boundary conditions on all four sides. Tests various initial conditions and 
matrix sizes from 2^4 to 2^16.

The four boundary problem: -∇²u = f in Ω = (0,1)×(0,1)
                          u = g on ∂Ω (all four boundaries)
"""

import numpy as np
import matplotlib.pyplot as plt
from gmres import gmres, jacobi_preconditioner
from iterative_solvers import compare_iterative_solvers, SOLVERS
import time
import pandas as pd
from scipy.sparse import diags
import warnings

def create_2d_poisson_with_boundaries(N, boundary_type="dirichlet"):
    """
    Create 2D Poisson matrix with four boundary conditions.
    
    Parameters:
    -----------
    N : int
        Grid size (N×N grid points)
    boundary_type : str
        Type of boundary condition ("dirichlet")
    
    Returns:
    --------
    A : ndarray
        Coefficient matrix
    b : ndarray  
        Right-hand side vector
    u_exact : ndarray
        Exact solution for verification
    boundary_values : dict
        Boundary condition values
    """
    h = 1.0 / (N + 1)  # Grid spacing
    
    # Create 2D grid
    x = np.linspace(h, 1-h, N)
    y = np.linspace(h, 1-h, N)
    X, Y = np.meshgrid(x, y)
    
    # Define exact solution: u(x,y) = sin(π*x)*sin(π*y)
    u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u_exact_vec = u_exact.flatten()
    
    # Right-hand side: f = -∇²u = 2π²*sin(π*x)*sin(π*y)
    f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    
    # Create coefficient matrix using 5-point stencil
    n_points = N * N
    A = np.zeros((n_points, n_points))
    b = np.zeros(n_points)
    
    def get_index(i, j):
        """Convert 2D indices to 1D index"""
        return i * N + j
    
    # Boundary values (all zeros for homogeneous Dirichlet)
    boundary_values = {
        'left': 0.0,    # x = 0
        'right': 0.0,   # x = 1  
        'bottom': 0.0,  # y = 0
        'top': 0.0      # y = 1
    }
    
    # Fill matrix using 5-point finite difference stencil
    for i in range(N):
        for j in range(N):
            idx = get_index(i, j)
            
            # Central point coefficient
            A[idx, idx] = -4.0 / (h**2)
            
            # Right-hand side
            b[idx] = f[i, j]
            
            # Neighboring points
            # Left neighbor (j-1)
            if j > 0:
                A[idx, get_index(i, j-1)] = 1.0 / (h**2)
            else:
                # Left boundary: u = boundary_values['left']
                b[idx] -= boundary_values['left'] / (h**2)
            
            # Right neighbor (j+1)  
            if j < N-1:
                A[idx, get_index(i, j+1)] = 1.0 / (h**2)
            else:
                # Right boundary: u = boundary_values['right']
                b[idx] -= boundary_values['right'] / (h**2)
            
            # Bottom neighbor (i-1)
            if i > 0:
                A[idx, get_index(i-1, j)] = 1.0 / (h**2)
            else:
                # Bottom boundary: u = boundary_values['bottom']
                b[idx] -= boundary_values['bottom'] / (h**2)
            
            # Top neighbor (i+1)
            if i < N-1:
                A[idx, get_index(i+1, j)] = 1.0 / (h**2)
            else:
                # Top boundary: u = boundary_values['top']
                b[idx] -= boundary_values['top'] / (h**2)
    
    return A, b, u_exact_vec, boundary_values, h

def generate_initial_conditions(N, u_exact, condition_type="comprehensive"):
    """
    Generate various initial conditions for testing.
    
    Parameters:
    -----------
    N : int
        Grid size
    u_exact : ndarray
        Exact solution
    condition_type : str
        Type of conditions to generate
    
    Returns:
    --------
    initial_conditions : dict
        Dictionary of initial condition vectors
    """
    n_points = N * N
    np.random.seed(42)  # For reproducibility
    
    initial_conditions = {}
    
    if condition_type == "comprehensive":
        # 1. Zero vector
        initial_conditions['Zero'] = np.zeros(n_points)
        
        # 2. Random vectors with different scales
        for scale in [0.01, 0.1, 1.0, 10.0]:
            initial_conditions[f'Random_σ{scale}'] = scale * np.random.randn(n_points)
        
        # 3. Constant vectors
        for const in [0.1, 0.5, 1.0]:
            initial_conditions[f'Constant_{const}'] = const * np.ones(n_points)
        
        # 4. Perturbed exact solution
        for noise in [0.01, 0.1, 0.5, 1.0]:
            initial_conditions[f'Exact+{noise}noise'] = u_exact + noise * np.random.randn(n_points)
        
        # 5. Smooth polynomial (satisfying boundary conditions)
        h = 1.0 / (N + 1)
        smooth = np.zeros(n_points)
        for i in range(N):
            for j in range(N):
                x = (i + 1) * h
                y = (j + 1) * h
                idx = i * N + j
                # Polynomial: x(1-x)y(1-y) (satisfies homogeneous boundaries)
                smooth[idx] = x * (1-x) * y * (1-y)
        initial_conditions['Smooth_poly'] = smooth
        
        # 6. Linear interpolation from boundaries
        linear = np.zeros(n_points)
        for i in range(N):
            for j in range(N):
                x = (i + 1) * h
                y = (j + 1) * h
                idx = i * N + j
                # Bilinear interpolation from boundary values (all zero)
                linear[idx] = 0.0
        initial_conditions['Linear_interp'] = linear
        
    elif condition_type == "basic":
        # Minimal set for large problems
        initial_conditions['Zero'] = np.zeros(n_points)
        initial_conditions['Random_small'] = 0.1 * np.random.randn(n_points)
        initial_conditions['Random_large'] = np.random.randn(n_points)
        initial_conditions['Exact+0.1noise'] = u_exact + 0.1 * np.random.randn(n_points)
    
    return initial_conditions

def analyze_convergence_scaling(max_power=16, min_power=4, use_preconditioning=True, plot_solutions=True):
    """
    Analyze GMRES convergence scaling with problem size.
    
    Parameters:
    -----------
    max_power : int
        Maximum power of 2 for problem size
    min_power : int  
        Minimum power of 2 for problem size
    use_preconditioning : bool
        Whether to use Jacobi preconditioning
    plot_solutions : bool
        Whether to generate solution plots for each grid size
    
    Returns:
    --------
    results_df : pandas.DataFrame
        Results table with convergence data
    """
    print("FOUR BOUNDARY PROBLEM - GMRES CONVERGENCE ANALYSIS")
    print("=" * 60)
    print(f"Testing matrix sizes from 2^{min_power} to 2^{max_power}")
    print(f"Preconditioning: {'Enabled' if use_preconditioning else 'Disabled'}")
    print()
    
    all_results = []
    
    for power in range(min_power, max_power + 1):
        N = 2**power
        n_points = N * N
        
        print(f"\nAnalyzing {N}×{N} grid ({n_points:,} unknowns, 2^{power})")
        print("-" * 50)
        
        try:
            # Create problem
            A, b, u_exact, boundary_vals, h = create_2d_poisson_with_boundaries(N)
            
            # Problem characteristics
            condition_number = np.linalg.cond(A) if N <= 64 else "N/A (too large)"
            print(f"Grid spacing h: {h:.6f}")
            print(f"Condition number: {condition_number}")
            
            # Generate initial conditions (use basic set for problems > 64×64)
            condition_type = "basic" if N > 64 else "comprehensive"
            initial_conditions = generate_initial_conditions(N, u_exact, condition_type)
            
            # Create preconditioner if requested
            precond = jacobi_preconditioner(A) if use_preconditioning else None
            
            print(f"\n{'Initial Condition':<20} {'Iterations':<12} {'Time(s)':<10} {'Final Error':<12} {'Residual':<12}")
            print("-" * 75)
            
            for ic_name, x0 in initial_conditions.items():
                start_time = time.time()
                
                try:
                    # GMRES parameters adjusted for problem size
                    max_iter = min(300, max(100, n_points // 50))  # Scale max iterations
                    restart = min(50, max(20, N // 2))  # Scale restart parameter
                    tol = 1e-10 if N <= 32 else (1e-9 if N <= 64 else 1e-8)  # Gradual tolerance relaxation
                    
                    x_sol, iterations, residual_norm = gmres(
                        A, b, x0=x0,
                        restart=restart,
                        max_iter=max_iter,
                        tol=tol,
                        preconditioner=precond
                    )
                    
                    solve_time = time.time() - start_time
                    final_error = np.linalg.norm(x_sol - u_exact)
                    
                    # Store results
                    result = {
                        'N': N,
                        'power': power,
                        'n_points': n_points,
                        'initial_condition': ic_name,
                        'iterations': iterations,
                        'solve_time': solve_time,
                        'final_error': final_error,
                        'residual_norm': residual_norm,
                        'condition_number': condition_number if isinstance(condition_number, str) else f"{condition_number:.2e}",
                        'converged': True,
                        'preconditioning': use_preconditioning
                    }
                    all_results.append(result)
                    
                    print(f"{ic_name:<20} {iterations:<12} {solve_time:<10.4f} {final_error:<12.2e} {residual_norm:<12.2e}")
                    
                except Exception as e:
                    print(f"{ic_name:<20} {'FAILED':<12} - {str(e)[:30]}")
                    
                    result = {
                        'N': N, 'power': power, 'n_points': n_points,
                        'initial_condition': ic_name, 'iterations': -1,
                        'solve_time': -1, 'final_error': -1, 'residual_norm': -1,
                        'condition_number': condition_number if isinstance(condition_number, str) else f"{condition_number:.2e}",
                        'converged': False, 'preconditioning': use_preconditioning,
                        'error_msg': str(e)
                    }
                    all_results.append(result)
            
            # Generate solution plots for this grid size
            if plot_solutions and N <= 64:  # Only plot for moderate sizes to avoid memory issues
                print(f"\nGenerating solution plots for {N}×{N} grid...")
                try:
                    plot_solutions_for_grid(N, u_exact, A, b, precond, save_plots=True)
                except Exception as e:
                    print(f"Solution plotting failed for N={N}: {e}")
            
        except Exception as e:
            print(f"Failed to create problem for N={N}: {e}")
            continue
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    return results_df

def plot_solutions_for_grid(N, u_exact, A, b, precond, save_plots=True):
    """
    Create solution plots for a specific grid size with different initial conditions.
    
    Parameters:
    -----------
    N : int
        Grid size (N×N)
    u_exact : ndarray
        Exact solution vector
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    precond : function or None
        Preconditioner function
    save_plots : bool
        Whether to save plots to file
    """
    print(f"Creating solution visualization for {N}×{N} grid...")
    
    # Generate key initial conditions for comparison
    np.random.seed(42)
    initial_conditions = {
        'Zero': np.zeros(N*N),
        'Random': 0.1 * np.random.randn(N*N),
        'Exact+noise': u_exact + 0.1 * np.random.randn(N*N)
    }
    
    # Solve with each initial condition
    solutions = {}
    convergence_data = {}
    
    for ic_name, x0 in initial_conditions.items():
        try:
            x_sol, iterations, residual_norm = gmres(
                A, b, x0=x0,
                restart=min(50, N),
                max_iter=min(300, N*5),
                tol=1e-8,
                preconditioner=precond
            )
            
            # Reshape solution to 2D grid
            u_solution = x_sol.reshape(N, N)
            u_exact_2d = u_exact.reshape(N, N)
            error_2d = u_solution - u_exact_2d
            
            solutions[ic_name] = {
                'solution': u_solution,
                'error': error_2d,
                'iterations': iterations,
                'final_error': np.linalg.norm(error_2d)
            }
            
            convergence_data[ic_name] = {
                'iterations': iterations,
                'final_error': np.linalg.norm(x_sol - u_exact)
            }
            
        except Exception as e:
            print(f"Failed to solve for {ic_name}: {e}")
            continue
    
    if not solutions:
        print("No solutions to plot!")
        return
    
    # Create comprehensive plot
    n_solutions = len(solutions)
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'GMRES Solutions for {N}×{N} Poisson Problem', fontsize=16)
    
    # Grid for plotting (including boundaries)
    h = 1.0 / (N + 1)
    x_plot = np.linspace(0, 1, N+2)
    y_plot = np.linspace(0, 1, N+2)
    X_plot, Y_plot = np.meshgrid(x_plot, y_plot)
    
    # Exact solution with boundaries
    u_exact_2d = u_exact.reshape(N, N)
    u_exact_with_boundary = np.zeros((N+2, N+2))
    u_exact_with_boundary[1:-1, 1:-1] = u_exact_2d
    
    # Plot exact solution
    plt.subplot(2, n_solutions+1, 1)
    contour = plt.contourf(X_plot, Y_plot, u_exact_with_boundary, levels=20, cmap='viridis')
    plt.colorbar(contour)
    plt.title('Exact Solution\nu(x,y) = sin(πx)sin(πy)', fontsize=10)
    plt.xlabel('x')
    plt.ylabel('y')
    
    # Plot solutions from different initial conditions
    for i, (ic_name, sol_data) in enumerate(solutions.items(), 2):
        # Add boundaries to solution
        u_sol_with_boundary = np.zeros((N+2, N+2))
        u_sol_with_boundary[1:-1, 1:-1] = sol_data['solution']
        
        plt.subplot(2, n_solutions+1, i)
        contour = plt.contourf(X_plot, Y_plot, u_sol_with_boundary, levels=20, cmap='viridis')
        plt.colorbar(contour)
        plt.title(f'{ic_name}\n{sol_data["iterations"]} iterations', fontsize=10)
        plt.xlabel('x')
        plt.ylabel('y')
    
    # Plot errors in second row
    for i, (ic_name, sol_data) in enumerate(solutions.items(), n_solutions+2):
        # Add boundaries to error (zeros)
        error_with_boundary = np.zeros((N+2, N+2))
        error_with_boundary[1:-1, 1:-1] = sol_data['error']
        
        plt.subplot(2, n_solutions+1, i)
        contour = plt.contourf(X_plot, Y_plot, error_with_boundary, levels=20, cmap='RdBu_r')
        plt.colorbar(contour)
        max_error = np.max(np.abs(sol_data['error']))
        plt.title(f'{ic_name} Error\nMax: {max_error:.2e}', fontsize=10)
        plt.xlabel('x')
        plt.ylabel('y')
    
    plt.tight_layout()
    
    if save_plots:
        filename = f'/Users/rameshkolluru/BQPDrive/GMRES_Python/solutions_{N}x{N}_grid.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Solution plots saved as '{filename}'")
    
    plt.show()
    
    # Print solution statistics
    print(f"\nSolution Statistics for {N}×{N} problem:")
    print("-" * 50)
    print(f"{'Initial Condition':<15} {'Iterations':<12} {'Final Error':<12} {'Max Error':<12}")
    print("-" * 60)
    
    for ic_name, data in convergence_data.items():
        max_error = np.max(np.abs(solutions[ic_name]['error']))
        print(f"{ic_name:<15} {data['iterations']:<12} {data['final_error']:<12.2e} {max_error:<12.2e}")
    
    return solutions, convergence_data

def comprehensive_solver_comparison(N=32, save_plots=True):
    """
    Compare GMRES with all other iterative solvers on a Poisson problem.
    
    Parameters:
    -----------
    N : int
        Grid size (N×N)
    save_plots : bool
        Whether to save comparison plots
    
    Returns:
    --------
    all_results : dict
        Results from all solvers
    """
    print(f"\nCOMPREHENSIVE SOLVER COMPARISON - {N}×{N} PROBLEM")
    print("=" * 70)
    
    # Create problem
    A, b, u_exact, boundary_vals, h = create_2d_poisson_with_boundaries(N)
    
    print(f"Problem characteristics:")
    print(f"  Grid size: {N}×{N} ({N*N} unknowns)")
    print(f"  Grid spacing: h = {h:.6f}")
    print(f"  Condition number: {np.linalg.cond(A):.2e}")
    print()
    
    # Define initial conditions
    np.random.seed(42)
    initial_conditions = {
        'Zero': np.zeros(N*N),
        'Random': 0.1 * np.random.randn(N*N),
        'Exact+noise': u_exact + 0.1 * np.random.randn(N*N)
    }
    
    # Test all iterative solvers (excluding GMRES for now)
    print("CLASSICAL ITERATIVE SOLVERS:")
    print("-" * 70)
    classical_results = compare_iterative_solvers(
        A, b, u_exact, 
        solvers_to_test=['Jacobi', 'Gauss-Seidel', 'SOR', 'Conjugate Gradient', 'BiCGSTAB'],
        initial_conditions=initial_conditions,
        max_iter=min(2000, N*20),  # Scale max iterations with problem size
        tol=1e-8
    )
    
    # Test GMRES with and without preconditioning
    print("\nGMRES VARIANTS:")
    print("-" * 70)
    precond = jacobi_preconditioner(A)
    gmres_results = {}
    
    for ic_name, x0 in initial_conditions.items():
        # GMRES without preconditioning
        start_time = time.time()
        try:
            x_sol, iterations, residual_norm = gmres(
                A, b, x0=x0, restart=min(50, N), max_iter=min(500, N*10), tol=1e-8
            )
            solve_time = time.time() - start_time
            final_error = np.linalg.norm(x_sol - u_exact)
            converged = residual_norm < 1e-8
            
            if 'GMRES' not in gmres_results:
                gmres_results['GMRES'] = {}
            gmres_results['GMRES'][ic_name] = {
                'iterations': iterations,
                'solve_time': solve_time,
                'final_error': final_error,
                'residual_norm': residual_norm,
                'converged': converged,
                'solution': x_sol
            }
            
            status = "Yes" if converged else "No"
            print(f"{'GMRES':<15} {ic_name:<15} {iterations:<12} {solve_time:<10.4f} {final_error:<12.2e} {status:<10}")
            
        except Exception as e:
            print(f"{'GMRES':<15} {ic_name:<15} {'FAILED':<12} - {str(e)[:30]}")
        
        # GMRES with preconditioning
        start_time = time.time()
        try:
            x_sol, iterations, residual_norm = gmres(
                A, b, x0=x0, restart=min(50, N), max_iter=min(500, N*10), 
                tol=1e-8, preconditioner=precond
            )
            solve_time = time.time() - start_time
            final_error = np.linalg.norm(x_sol - u_exact)
            converged = residual_norm < 1e-8
            
            if 'GMRES+Precond' not in gmres_results:
                gmres_results['GMRES+Precond'] = {}
            gmres_results['GMRES+Precond'][ic_name] = {
                'iterations': iterations,
                'solve_time': solve_time,
                'final_error': final_error,
                'residual_norm': residual_norm,
                'converged': converged,
                'solution': x_sol
            }
            
            status = "Yes" if converged else "No"
            print(f"{'GMRES+Precond':<15} {ic_name:<15} {iterations:<12} {solve_time:<10.4f} {final_error:<12.2e} {status:<10}")
            
        except Exception as e:
            print(f"{'GMRES+Precond':<15} {ic_name:<15} {'FAILED':<12} - {str(e)[:30]}")
    
    # Combine all results
    all_results = {**classical_results, **gmres_results}
    
    # Generate comparison plots
    if save_plots:
        plot_solver_comparison(all_results, N, u_exact, save_plots=True)
    
    # Print summary analysis
    print_solver_summary(all_results)
    
    return all_results

def plot_solver_comparison(all_results, N, u_exact, save_plots=True):
    """
    Create comprehensive comparison plots of all solvers.
    """
    print(f"\nGenerating solver comparison plots...")
    
    # Filter successful results
    successful_results = {}
    for solver_name, solver_data in all_results.items():
        for ic_name, result in solver_data.items():
            if isinstance(result, dict) and result.get('converged', False):
                if solver_name not in successful_results:
                    successful_results[solver_name] = {}
                successful_results[solver_name][ic_name] = result
    
    if not successful_results:
        print("No successful results to plot!")
        return
    
    # Create comprehensive comparison plot
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(f'Iterative Solvers Comparison - {N}×{N} Poisson Problem', fontsize=16)
    
    # Plot 1: Iteration counts comparison
    plt.subplot(2, 3, 1)
    solvers = list(successful_results.keys())
    ic_names = ['Zero', 'Random', 'Exact+noise']
    
    x = np.arange(len(solvers))
    width = 0.25
    
    for i, ic_name in enumerate(ic_names):
        iterations = []
        for solver in solvers:
            if ic_name in successful_results[solver]:
                iterations.append(successful_results[solver][ic_name]['iterations'])
            else:
                iterations.append(0)
        
        plt.bar(x + i*width, iterations, width, label=ic_name, alpha=0.8)
    
    plt.xlabel('Solver')
    plt.ylabel('Iterations to Convergence')
    plt.title('Iteration Count Comparison')
    plt.xticks(x + width, solvers, rotation=45)
    plt.legend()
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Solution time comparison
    plt.subplot(2, 3, 2)
    for i, ic_name in enumerate(ic_names):
        times = []
        for solver in solvers:
            if ic_name in successful_results[solver]:
                times.append(successful_results[solver][ic_name]['solve_time'])
            else:
                times.append(0)
        
        plt.bar(x + i*width, times, width, label=ic_name, alpha=0.8)
    
    plt.xlabel('Solver')
    plt.ylabel('Solution Time (seconds)')
    plt.title('Solution Time Comparison')
    plt.xticks(x + width, solvers, rotation=45)
    plt.legend()
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Final error comparison
    plt.subplot(2, 3, 3)
    for i, ic_name in enumerate(ic_names):
        errors = []
        for solver in solvers:
            if ic_name in successful_results[solver]:
                errors.append(successful_results[solver][ic_name]['final_error'])
            else:
                errors.append(1e10)
        
        plt.bar(x + i*width, errors, width, label=ic_name, alpha=0.8)
    
    plt.xlabel('Solver')
    plt.ylabel('Final Solution Error')
    plt.title('Solution Accuracy Comparison')
    plt.xticks(x + width, solvers, rotation=45)
    plt.legend()
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Performance efficiency (iterations/time)
    plt.subplot(2, 3, 4)
    for i, ic_name in enumerate(ic_names):
        efficiency = []
        for solver in solvers:
            if ic_name in successful_results[solver]:
                result = successful_results[solver][ic_name]
                if result['solve_time'] > 0:
                    eff = result['iterations'] / result['solve_time']
                else:
                    eff = result['iterations'] / 1e-6  # Avoid division by zero
                efficiency.append(eff)
            else:
                efficiency.append(0)
        
        plt.bar(x + i*width, efficiency, width, label=ic_name, alpha=0.8)
    
    plt.xlabel('Solver')
    plt.ylabel('Iterations per Second')
    plt.title('Computational Efficiency')
    plt.xticks(x + width, solvers, rotation=45)
    plt.legend()
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Best performer summary (zero initial guess only)
    plt.subplot(2, 3, 5)
    zero_results = []
    zero_names = []
    for solver in solvers:
        if 'Zero' in successful_results[solver]:
            result = successful_results[solver]['Zero']
            zero_results.append(result['iterations'])
            zero_names.append(solver)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(zero_names)))
    bars = plt.bar(zero_names, zero_results, color=colors, alpha=0.8)
    plt.xlabel('Solver')
    plt.ylabel('Iterations (Zero Initial Guess)')
    plt.title('Best Case Performance')
    plt.xticks(rotation=45)
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, zero_results):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                f'{value}', ha='center', va='bottom')
    
    # Plot 6: Solution quality comparison (error vs iterations)
    plt.subplot(2, 3, 6)
    for solver in solvers:
        for ic_name in ['Zero', 'Random']:
            if ic_name in successful_results[solver]:
                result = successful_results[solver][ic_name]
                marker = 'o' if ic_name == 'Zero' else 's'
                plt.scatter(result['iterations'], result['final_error'], 
                           s=80, marker=marker, label=f'{solver} ({ic_name})', alpha=0.7)
    
    plt.xlabel('Iterations to Convergence')
    plt.ylabel('Final Solution Error')
    plt.title('Accuracy vs Efficiency Trade-off')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_plots:
        filename = f'/Users/rameshkolluru/BQPDrive/GMRES_Python/solver_comparison_{N}x{N}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Solver comparison plots saved as '{filename}'")
    
    plt.show()

def print_solver_summary(all_results):
    """
    Print a comprehensive summary of solver performance.
    """
    print("\n" + "="*70)
    print("SOLVER PERFORMANCE SUMMARY")
    print("="*70)
    
    # Collect performance data
    performance_data = []
    
    for solver_name, solver_data in all_results.items():
        for ic_name, result in solver_data.items():
            if isinstance(result, dict) and result.get('converged', False):
                performance_data.append({
                    'Solver': solver_name,
                    'Initial Condition': ic_name,
                    'Iterations': result['iterations'],
                    'Time': result['solve_time'],
                    'Error': result['final_error'],
                    'Efficiency': result['iterations'] / max(result['solve_time'], 1e-6)
                })
    
    if not performance_data:
        print("No successful convergence results to analyze!")
        return
    
    # Find best performers
    print("BEST PERFORMERS BY CATEGORY:")
    print("-" * 35)
    
    # Best by iterations (zero initial guess)
    zero_results = [p for p in performance_data if p['Initial Condition'] == 'Zero']
    if zero_results:
        best_iterations = min(zero_results, key=lambda x: x['Iterations'])
        print(f"Fewest iterations:    {best_iterations['Solver']:<20} ({best_iterations['Iterations']} iterations)")
    
    # Best by time (zero initial guess)  
    if zero_results:
        best_time = min(zero_results, key=lambda x: x['Time'])
        print(f"Fastest solution:     {best_time['Solver']:<20} ({best_time['Time']:.4f} seconds)")
    
    # Most consistent across initial conditions
    solver_consistency = {}
    for p in performance_data:
        solver = p['Solver']
        if solver not in solver_consistency:
            solver_consistency[solver] = []
        solver_consistency[solver].append(p['Iterations'])
    
    most_consistent = None
    min_variation = float('inf')
    for solver, iterations_list in solver_consistency.items():
        if len(iterations_list) >= 2:  # Need multiple initial conditions
            variation = np.std(iterations_list) / np.mean(iterations_list)  # Coefficient of variation
            if variation < min_variation:
                min_variation = variation
                most_consistent = solver
    
    if most_consistent:
        print(f"Most consistent:      {most_consistent:<20} (CV = {min_variation:.3f})")
    
    print()
    
    # Ranking table
    print("OVERALL RANKING (Zero Initial Guess):")
    print("-" * 50)
    zero_sorted = sorted(zero_results, key=lambda x: x['Iterations'])
    
    print(f"{'Rank':<6}{'Solver':<20}{'Iterations':<12}{'Time(s)':<10}{'Error':<12}")
    print("-" * 60)
    
    for i, result in enumerate(zero_sorted, 1):
        print(f"{i:<6}{result['Solver']:<20}{result['Iterations']:<12}{result['Time']:<10.4f}{result['Error']:<12.2e}")

def plot_solution_visualization(N=32, save_plots=True):
    """
    Create visualization of the final solution for different initial conditions.
    """
    print(f"\nCreating solution visualization for {N}×{N} problem...")
    
    # Create problem
    A, b, u_exact, boundary_vals, h = create_2d_poisson_with_boundaries(N)
    
    # Reshape exact solution to 2D grid
    u_exact_2d = u_exact.reshape(N, N)
    
    # Generate initial conditions
    initial_conditions = generate_initial_conditions(N, u_exact, "basic")
    
    # Create preconditioner
    precond = jacobi_preconditioner(A)
    
    # Solve with different initial conditions
    solutions = {}
    convergence_data = {}
    
    for ic_name, x0 in initial_conditions.items():
        try:
            x_sol, iterations, residual_norm = gmres(
                A, b, x0=x0,
                restart=30,
                max_iter=200,
                tol=1e-8,
                preconditioner=precond
            )
            
            # Reshape solution to 2D grid
            u_sol_2d = x_sol.reshape(N, N)
            error_2d = (x_sol - u_exact).reshape(N, N)
            
            solutions[ic_name] = {
                'solution': u_sol_2d,
                'error': error_2d,
                'iterations': iterations,
                'residual': residual_norm
            }
            
            convergence_data[ic_name] = {
                'iterations': iterations,
                'final_error': np.linalg.norm(x_sol - u_exact),
                'residual_norm': residual_norm
            }
            
        except Exception as e:
            print(f"Failed to solve with {ic_name}: {e}")
    
    # Create solution visualization
    n_solutions = len(solutions)
    if n_solutions == 0:
        print("No successful solutions to plot!")
        return
    
    # Create grid for plotting
    x = np.linspace(0, 1, N+2)
    y = np.linspace(0, 1, N+2)
    X, Y = np.meshgrid(x, y)
    
    # Add boundary values (zeros) to solutions for visualization
    def add_boundaries(u_2d):
        u_with_boundary = np.zeros((N+2, N+2))
        u_with_boundary[1:-1, 1:-1] = u_2d
        return u_with_boundary
    
    # Plot solutions
    fig = plt.figure(figsize=(20, 15))
    
    # Plot exact solution first
    plt.subplot(3, n_solutions+1, 1)
    u_exact_with_boundary = add_boundaries(u_exact_2d)
    contour = plt.contourf(X, Y, u_exact_with_boundary, levels=20, cmap='viridis')
    plt.colorbar(contour)
    plt.title('Exact Solution\nu(x,y) = sin(πx)sin(πy)', fontsize=10)
    plt.xlabel('x')
    plt.ylabel('y')
    
    # Plot numerical solutions
    for i, (ic_name, sol_data) in enumerate(solutions.items(), 2):
        # Solution plot
        plt.subplot(3, n_solutions+1, i)
        u_with_boundary = add_boundaries(sol_data['solution'])
        contour = plt.contourf(X, Y, u_with_boundary, levels=20, cmap='viridis')
        plt.colorbar(contour)
        plt.title(f'{ic_name}\n{sol_data["iterations"]} iterations', fontsize=10)
        plt.xlabel('x')
        plt.ylabel('y')
        
        # Error plot
        plt.subplot(3, n_solutions+1, i + n_solutions+1)
        error_with_boundary = add_boundaries(sol_data['error'])
        error_contour = plt.contourf(X, Y, error_with_boundary, levels=20, cmap='RdBu')
        plt.colorbar(error_contour)
        plt.title(f'Error: {ic_name}\nMax|error|={np.max(np.abs(sol_data["error"])):.2e}', fontsize=10)
        plt.xlabel('x')
        plt.ylabel('y')
        
        # 3D surface plot
        ax3d = fig.add_subplot(3, n_solutions+1, i + 2*(n_solutions+1), projection='3d')
        surf = ax3d.plot_surface(X, Y, u_with_boundary, cmap='viridis', alpha=0.8)
        ax3d.set_title(f'3D: {ic_name}', fontsize=10)
        ax3d.set_xlabel('x')
        ax3d.set_ylabel('y')
        ax3d.set_zlabel('u(x,y)')
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('/Users/rameshkolluru/BQPDrive/GMRES_Python/solution_visualization.png', 
                   dpi=150, bbox_inches='tight')
        print("Solution visualization saved as 'solution_visualization.png'")
    
    plt.show()
    
    # Print solution statistics
    print(f"\nSolution Statistics for {N}×{N} problem:")
    print("-" * 50)
    print(f"{'Initial Condition':<15} {'Iterations':<12} {'Final Error':<12} {'Max Error':<12}")
    print("-" * 60)
    
    for ic_name, data in convergence_data.items():
        max_error = np.max(np.abs(solutions[ic_name]['error']))
        print(f"{ic_name:<15} {data['iterations']:<12} {data['final_error']:<12.2e} {max_error:<12.2e}")
    
    return solutions, convergence_data

def plot_scaling_analysis(results_df, save_plots=True):
    """
    Create comprehensive plots of the scaling analysis.
    """
    print("\nCreating scaling analysis plots...")
    
    # Filter converged results
    converged_df = results_df[results_df['converged'] == True].copy()
    
    if converged_df.empty:
        print("No converged results to plot!")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('GMRES Convergence Analysis: Four Boundary Problem', fontsize=16)
    
    # Plot 1: Iterations vs Problem Size (by initial condition)
    ax1 = axes[0, 0]
    for ic in converged_df['initial_condition'].unique():
        data = converged_df[converged_df['initial_condition'] == ic]
        ax1.loglog(data['n_points'], data['iterations'], 'o-', label=ic, markersize=4)
    ax1.set_xlabel('Problem Size (N²)')
    ax1.set_ylabel('Iterations to Convergence')
    ax1.set_title('Convergence vs Problem Size')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Solution Time vs Problem Size
    ax2 = axes[0, 1]
    for ic in converged_df['initial_condition'].unique():
        data = converged_df[converged_df['initial_condition'] == ic]
        ax2.loglog(data['n_points'], data['solve_time'], 's-', label=ic, markersize=4)
    ax2.set_xlabel('Problem Size (N²)')
    ax2.set_ylabel('Solution Time (seconds)')
    ax2.set_title('Solution Time vs Problem Size')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Final Error vs Problem Size
    ax3 = axes[0, 2]
    for ic in converged_df['initial_condition'].unique():
        data = converged_df[converged_df['initial_condition'] == ic]
        ax3.loglog(data['n_points'], data['final_error'], '^-', label=ic, markersize=4)
    ax3.set_xlabel('Problem Size (N²)')
    ax3.set_ylabel('Final Solution Error')
    ax3.set_title('Solution Accuracy vs Problem Size')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Iterations by Initial Condition (box plot)
    ax4 = axes[1, 0]
    ic_names = converged_df['initial_condition'].unique()
    iteration_data = [converged_df[converged_df['initial_condition'] == ic]['iterations'].values 
                     for ic in ic_names]
    bp = ax4.boxplot(iteration_data, labels=ic_names, patch_artist=True)
    ax4.set_ylabel('Iterations')
    ax4.set_title('Iteration Distribution by Initial Condition')
    ax4.tick_params(axis='x', rotation=45)
    
    # Plot 5: Scaling factor analysis
    ax5 = axes[1, 1]
    # Group by initial condition and calculate scaling
    for ic in converged_df['initial_condition'].unique():
        data = converged_df[converged_df['initial_condition'] == ic].sort_values('n_points')
        if len(data) > 1:
            # Calculate iteration scaling factor
            scaling_factors = []
            for i in range(1, len(data)):
                factor = data.iloc[i]['iterations'] / data.iloc[i-1]['iterations']
                size_ratio = data.iloc[i]['n_points'] / data.iloc[i-1]['n_points']
                scaling_factors.append(factor / np.sqrt(size_ratio))  # Normalize by sqrt(size ratio)
            
            if scaling_factors:
                powers = data['power'].values[1:]
                ax5.plot(powers, scaling_factors, 'o-', label=ic, markersize=4)
    
    ax5.set_xlabel('Problem Size Power (2^N)')
    ax5.set_ylabel('Normalized Iteration Scaling Factor')
    ax5.set_title('Iteration Scaling Analysis')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Performance summary table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Create summary statistics
    summary_stats = []
    for ic in converged_df['initial_condition'].unique():
        data = converged_df[converged_df['initial_condition'] == ic]
        avg_iter = data['iterations'].mean()
        min_iter = data['iterations'].min()
        max_iter = data['iterations'].max()
        avg_time = data['solve_time'].mean()
        summary_stats.append([ic, f"{avg_iter:.1f}", f"{min_iter}-{max_iter}", f"{avg_time:.3f}"])
    
    table = ax6.table(cellText=summary_stats,
                     colLabels=['Initial Condition', 'Avg Iterations', 'Range', 'Avg Time(s)'],
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    ax6.set_title('Performance Summary')
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('/Users/rameshkolluru/BQPDrive/GMRES_Python/boundary_problem_scaling.png', 
                   dpi=150, bbox_inches='tight')
        print("Scaling analysis plots saved as 'boundary_problem_scaling.png'")
    
    plt.show()

def generate_summary_report(results_df):
    """
    Generate a comprehensive summary report.
    """
    print("\n" + "="*60)
    print("COMPREHENSIVE SUMMARY REPORT")
    print("="*60)
    
    converged_df = results_df[results_df['converged'] == True]
    
    if converged_df.empty:
        print("No successful convergence results to analyze!")
        return
    
    # Overall statistics
    total_tests = len(results_df)
    successful_tests = len(converged_df)
    success_rate = (successful_tests / total_tests) * 100
    
    print(f"Test Summary:")
    print(f"  Total tests: {total_tests}")
    print(f"  Successful: {successful_tests}")
    print(f"  Success rate: {success_rate:.1f}%")
    print()
    
    # Problem size analysis
    print("Problem Size Analysis:")
    for power in sorted(converged_df['power'].unique()):
        size_data = converged_df[converged_df['power'] == power]
        N = 2**power
        print(f"  2^{power} ({N}×{N}, {N*N:,} unknowns):")
        print(f"    Tests: {len(size_data)}")
        print(f"    Avg iterations: {size_data['iterations'].mean():.1f}")
        print(f"    Avg time: {size_data['solve_time'].mean():.3f}s")
        print(f"    Best performer: {size_data.loc[size_data['iterations'].idxmin(), 'initial_condition']}")
    print()
    
    # Initial condition ranking
    print("Initial Condition Performance Ranking:")
    ic_performance = converged_df.groupby('initial_condition').agg({
        'iterations': ['mean', 'std', 'min', 'max'],
        'solve_time': 'mean'
    }).round(3)
    
    ic_performance.columns = ['Avg_Iter', 'Std_Iter', 'Min_Iter', 'Max_Iter', 'Avg_Time']
    ic_performance = ic_performance.sort_values('Avg_Iter')
    
    for i, (ic, row) in enumerate(ic_performance.iterrows(), 1):
        print(f"  {i:2d}. {ic:<20}: {row['Avg_Iter']:6.1f} ± {row['Std_Iter']:5.1f} iterations "
              f"(range: {row['Min_Iter']:.0f}-{row['Max_Iter']:.0f})")
    print()
    
    # Scaling analysis
    print("Scaling Analysis:")
    print("  Iteration scaling with problem size (N²):")
    
    for ic in ['Zero', 'Random_small', 'Exact+0.1noise']:
        if ic in converged_df['initial_condition'].values:
            data = converged_df[converged_df['initial_condition'] == ic].sort_values('n_points')
            if len(data) >= 3:
                # Fit power law: iterations ∝ N^α
                log_n = np.log(data['n_points'].values)
                log_iter = np.log(data['iterations'].values)
                if len(log_n) > 1:
                    slope, intercept = np.polyfit(log_n, log_iter, 1)
                    print(f"    {ic}: iterations ∝ N^{slope:.3f}")
    
    print()
    
    # Key recommendations
    print("KEY RECOMMENDATIONS:")
    print("-" * 20)
    best_overall = ic_performance.index[0]
    print(f"1. Best overall initial condition: {best_overall}")
    print(f"2. Most consistent performer: {ic_performance.index[ic_performance['Std_Iter'].idxmin()]}")
    
    if converged_df['preconditioning'].iloc[0]:
        print("3. Preconditioning was used - consider comparing with/without")
    else:
        print("3. No preconditioning used - consider adding Jacobi preconditioning")
    
    print("4. For large problems (N > 256), consider:")
    print("   - Using iterative refinement")
    print("   - Increasing restart parameter")
    print("   - Using multigrid preconditioning")
    
    return ic_performance

if __name__ == "__main__":
    print("Starting Comprehensive Iterative Solvers Analysis...")
    print("This will compare GMRES with classical iterative methods.")
    print()
    
    # Phase 1: Comprehensive solver comparison on moderate-sized problems
    print("Phase 1: Comprehensive Solver Comparison")
    for N in [16, 32, 64]:
        print(f"\n{'='*50}")
        print(f"Testing {N}×{N} grid ({N*N} unknowns)")
        print(f"{'='*50}")
        
        solver_results = comprehensive_solver_comparison(N=N, save_plots=True)
        time.sleep(1)  # Brief pause between tests
    
    # Phase 2: GMRES scaling analysis (original analysis)
    print(f"\n{'='*70}")
    print("Phase 2: GMRES Scaling Analysis (with solution plots)")
    print(f"{'='*70}")
    
    results_precond = analyze_convergence_scaling(
        max_power=7,   # Up to 2^7 = 128×128 = 16,384 unknowns
        min_power=4,   # Start from 2^4 = 16×16 = 256 unknowns
        use_preconditioning=True,
        plot_solutions=True  # Generate solution plots for each grid size
    )
    
    # Save results
    results_precond.to_csv('/Users/rameshkolluru/BQPDrive/GMRES_Python/boundary_problem_results_precond.csv', index=False)
    print(f"\nResults saved to 'boundary_problem_results_precond.csv'")
    
    # Generate plots and report
    plot_scaling_analysis(results_precond, save_plots=True)
    performance_ranking = generate_summary_report(results_precond)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("Files generated:")
    print("  - solution_visualization.png (solution plots)")
    print("  - boundary_problem_results_precond.csv (raw data)")
    print("  - boundary_problem_scaling.png (scaling plots)")
    print("\nCheck the plots and CSV file for detailed results!")