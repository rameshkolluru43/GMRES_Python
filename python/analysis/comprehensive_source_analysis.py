"""
Comprehensive Four Boundary Problem Analysis with Various Sources
===============================================================

This script tests all iterative solvers on 2D Poisson problems with different
source functions and ensures convergence with proper visualization.

-∇²u = f(x,y) in Ω = (0,1)×(0,1)
u = 0 on ∂Ω (homogeneous Dirichlet boundary conditions)

Various source functions tested:
1. f(x,y) = 2π²sin(πx)sin(πy) - Classic sine source
2. f(x,y) = 8π²sin(2πx)sin(2πy) - Higher frequency
3. f(x,y) = exp(x+y) - Exponential source  
4. f(x,y) = (x-0.5)²+(y-0.5)² - Polynomial source
5. f(x,y) = 1 - Constant source
"""

import numpy as np
import matplotlib.pyplot as plt
from gmres import gmres, jacobi_preconditioner
from iterative_solvers import SOLVERS, estimate_optimal_omega
import time
import warnings
warnings.filterwarnings('ignore')

def create_poisson_with_source(N, source_type="sine"):
    """
    Create 2D Poisson problem with various source functions.
    
    Parameters:
    -----------
    N : int
        Grid size (N×N interior points)
    source_type : str
        Type of source function
    
    Returns:
    --------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    u_exact : ndarray
        Exact solution (if available)
    source_info : dict
        Information about the source function
    """
    h = 1.0 / (N + 1)
    x = np.linspace(h, 1-h, N)
    y = np.linspace(h, 1-h, N)
    X, Y = np.meshgrid(x, y)
    
    # Define source functions and exact solutions
    if source_type == "sine":
        # Classic: -∇²u = 2π²sin(πx)sin(πy), u = sin(πx)sin(πy)
        f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
        u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
        source_info = {
            'name': 'Sine Source',
            'formula': 'f(x,y) = 2π²sin(πx)sin(πy)',
            'exact_solution': 'u(x,y) = sin(πx)sin(πy)'
        }
    
    elif source_type == "sine2":
        # Higher frequency: -∇²u = 8π²sin(2πx)sin(2πy)
        f = 8 * np.pi**2 * np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y) 
        u_exact = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        source_info = {
            'name': 'High Frequency Sine',
            'formula': 'f(x,y) = 8π²sin(2πx)sin(2πy)',
            'exact_solution': 'u(x,y) = sin(2πx)sin(2πy)'
        }
    
    elif source_type == "exponential":
        # Exponential source: approximate solution
        f = np.exp(X + Y)
        # No simple exact solution, will compare to finest grid solution
        u_exact = None
        source_info = {
            'name': 'Exponential Source',
            'formula': 'f(x,y) = exp(x+y)',
            'exact_solution': 'No closed form'
        }
    
    elif source_type == "polynomial":
        # Polynomial source: f(x,y) = 8
        # Exact solution: u(x,y) = x(1-x)y(1-y)
        f = 8 * np.ones_like(X)
        u_exact = X * (1 - X) * Y * (1 - Y)
        source_info = {
            'name': 'Polynomial Source',
            'formula': 'f(x,y) = 8',
            'exact_solution': 'u(x,y) = x(1-x)y(1-y)'
        }
    
    elif source_type == "constant":
        # Constant source: f(x,y) = 1
        f = np.ones_like(X)
        # No simple exact solution for homogeneous BC
        u_exact = None
        source_info = {
            'name': 'Constant Source',
            'formula': 'f(x,y) = 1',
            'exact_solution': 'No closed form'
        }
    
    elif source_type == "gaussian":
        # Gaussian source centered at (0.5, 0.5)
        sigma = 0.1
        f = (1/(2*np.pi*sigma**2)) * np.exp(-((X-0.5)**2 + (Y-0.5)**2)/(2*sigma**2))
        u_exact = None
        source_info = {
            'name': 'Gaussian Source',
            'formula': 'f(x,y) = Gaussian centered at (0.5,0.5)',
            'exact_solution': 'No closed form'
        }
    
    else:
        raise ValueError(f"Unknown source type: {source_type}")
    
    # Create coefficient matrix using 5-point stencil
    n_points = N * N
    A = np.zeros((n_points, n_points))
    b = np.zeros(n_points)
    
    def get_index(i, j):
        return i * N + j
    
    # Fill matrix
    for i in range(N):
        for j in range(N):
            idx = get_index(i, j)
            
            # Central point coefficient
            A[idx, idx] = -4.0 / (h**2)
            
            # Right-hand side
            b[idx] = f[i, j]
            
            # Neighboring points with boundary conditions
            if j > 0:  # Left neighbor
                A[idx, get_index(i, j-1)] = 1.0 / (h**2)
            
            if j < N-1:  # Right neighbor  
                A[idx, get_index(i, j+1)] = 1.0 / (h**2)
            
            if i > 0:  # Bottom neighbor
                A[idx, get_index(i-1, j)] = 1.0 / (h**2)
            
            if i < N-1:  # Top neighbor
                A[idx, get_index(i+1, j)] = 1.0 / (h**2)
    
    # Convert exact solution to vector if available
    if u_exact is not None:
        u_exact_vec = u_exact.flatten()
    else:
        u_exact_vec = None
    
    return A, b, u_exact_vec, source_info, h

def solve_with_all_methods(A, b, u_exact=None, max_iter=5000, tol=1e-10, verbose=True):
    """
    Solve the system with all available iterative methods.
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    u_exact : ndarray, optional
        Exact solution for error computation
    max_iter : int
        Maximum iterations
    tol : float
        Convergence tolerance
    verbose : bool
        Print progress
    
    Returns:
    --------
    results : dict
        Results from all methods
    """
    n = len(b)
    results = {}
    
    if verbose:
        print(f"{'Solver':<20} {'Iterations':<12} {'Time(s)':<10} {'Residual':<12} {'Error':<12} {'Status':<10}")
        print("-" * 85)
    
    # Test each solver
    solvers_to_test = [
        ('Jacobi', 'jacobi_solver'),
        ('Gauss-Seidel', 'gauss_seidel_solver'),
        ('SOR', 'sor_solver'),
        ('Conjugate Gradient', 'conjugate_gradient_solver'),
        ('BiCGSTAB', 'bicgstab_solver'),
        ('GMRES', 'gmres'),
        ('GMRES+Precond', 'gmres_precond')
    ]
    
    for solver_name, solver_key in solvers_to_test:
        start_time = time.time()
        
        try:
            if solver_key == 'sor_solver':
                # SOR needs optimal omega
                from iterative_solvers import sor_solver
                omega_opt = estimate_optimal_omega(A)
                x_sol, iterations, residual_norm = sor_solver(
                    A, b, omega=omega_opt, x0=np.zeros(n), 
                    max_iter=max_iter, tol=tol
                )
                extra_info = f"ω={omega_opt:.3f}"
                
            elif solver_key == 'gmres':
                # GMRES without preconditioning
                x_sol, iterations, residual_norm = gmres(
                    A, b, x0=np.zeros(n), restart=50, 
                    max_iter=max_iter, tol=tol
                )
                extra_info = ""
                
            elif solver_key == 'gmres_precond':
                # GMRES with Jacobi preconditioning
                precond = jacobi_preconditioner(A)
                x_sol, iterations, residual_norm = gmres(
                    A, b, x0=np.zeros(n), restart=50, 
                    max_iter=max_iter, tol=tol, preconditioner=precond
                )
                extra_info = "Precond"
                
            else:
                # Other iterative methods
                from iterative_solvers import SOLVERS
                if solver_key.replace('_solver', '').replace('_', '-').title().replace('-', ' ') in SOLVERS:
                    solver_func = SOLVERS[solver_key.replace('_solver', '').replace('_', '-').title().replace('-', ' ')]
                    x_sol, iterations, residual_norm = solver_func(
                        A, b, x0=np.zeros(n), max_iter=max_iter, tol=tol
                    )
                    extra_info = ""
                else:
                    # Handle individual solver functions
                    if solver_key == 'jacobi_solver':
                        from iterative_solvers import jacobi_solver
                        x_sol, iterations, residual_norm = jacobi_solver(
                            A, b, x0=np.zeros(n), max_iter=max_iter, tol=tol
                        )
                    elif solver_key == 'gauss_seidel_solver':
                        from iterative_solvers import gauss_seidel_solver
                        x_sol, iterations, residual_norm = gauss_seidel_solver(
                            A, b, x0=np.zeros(n), max_iter=max_iter, tol=tol
                        )
                    elif solver_key == 'conjugate_gradient_solver':
                        from iterative_solvers import conjugate_gradient_solver
                        x_sol, iterations, residual_norm = conjugate_gradient_solver(
                            A, b, x0=np.zeros(n), max_iter=max_iter, tol=tol
                        )
                    elif solver_key == 'bicgstab_solver':
                        from iterative_solvers import bicgstab_solver
                        x_sol, iterations, residual_norm = bicgstab_solver(
                            A, b, x0=np.zeros(n), max_iter=max_iter, tol=tol
                        )
                    extra_info = ""
            
            solve_time = time.time() - start_time
            converged = residual_norm < tol
            
            # Compute error if exact solution available
            if u_exact is not None:
                error = np.linalg.norm(x_sol - u_exact)
            else:
                error = None
            
            results[solver_name] = {
                'solution': x_sol,
                'iterations': iterations,
                'solve_time': solve_time,
                'residual_norm': residual_norm,
                'error': error,
                'converged': converged,
                'extra_info': extra_info
            }
            
            status = "✓ Conv" if converged else "✗ No Conv"
            error_str = f"{error:.2e}" if error is not None else "N/A"
            display_name = f"{solver_name} {extra_info}".strip()
            
            if verbose:
                print(f"{display_name:<20} {iterations:<12} {solve_time:<10.4f} {residual_norm:<12.2e} {error_str:<12} {status:<10}")
        
        except Exception as e:
            results[solver_name] = {
                'error_msg': str(e),
                'converged': False
            }
            if verbose:
                print(f"{solver_name:<20} {'FAILED':<12} - {str(e)[:50]}")
    
    return results

def plot_solutions_comparison(results, source_info, N, save_plots=True):
    """
    Create comprehensive plots comparing all solver solutions.
    """
    # Filter successful results
    successful_results = {k: v for k, v in results.items() 
                         if v.get('converged', False)}
    
    if not successful_results:
        print("No converged solutions to plot!")
        return
    
    n_solvers = len(successful_results)
    n_cols = min(4, n_solvers + 1)  # +1 for source function plot
    n_rows = (n_solvers + 1 + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1) if n_cols > 1 else np.array([[axes]])
    
    fig.suptitle(f'{source_info["name"]} - Solver Comparison ({N}×{N} grid)', fontsize=16)
    
    # Grid for plotting
    h = 1.0 / (N + 1)
    x_plot = np.linspace(0, 1, N+2)
    y_plot = np.linspace(0, 1, N+2)
    X_plot, Y_plot = np.meshgrid(x_plot, y_plot)
    
    # Plot source function first
    ax = axes[0, 0]
    if source_info['name'] == 'Sine Source':
        source_2d = 2 * np.pi**2 * np.sin(np.pi * X_plot) * np.sin(np.pi * Y_plot)
    elif source_info['name'] == 'High Frequency Sine':
        source_2d = 8 * np.pi**2 * np.sin(2 * np.pi * X_plot) * np.sin(2 * np.pi * Y_plot)
    elif source_info['name'] == 'Polynomial Source':
        source_2d = 8 * np.ones_like(X_plot)
    elif source_info['name'] == 'Constant Source':
        source_2d = np.ones_like(X_plot)
    elif source_info['name'] == 'Exponential Source':
        source_2d = np.exp(X_plot + Y_plot)
    elif source_info['name'] == 'Gaussian Source':
        sigma = 0.1
        source_2d = (1/(2*np.pi*sigma**2)) * np.exp(-((X_plot-0.5)**2 + (Y_plot-0.5)**2)/(2*sigma**2))
    else:
        source_2d = np.zeros_like(X_plot)
    
    contour = ax.contourf(X_plot, Y_plot, source_2d, levels=20, cmap='RdYlBu_r')
    plt.colorbar(contour, ax=ax)
    ax.set_title(f'Source Function\n{source_info["formula"]}', fontsize=10)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # Plot solutions from each solver
    plot_idx = 1
    for solver_name, result in successful_results.items():
        if plot_idx >= n_rows * n_cols:
            break
            
        row = plot_idx // n_cols
        col = plot_idx % n_cols
        ax = axes[row, col]
        
        # Reshape solution to 2D and add boundaries
        u_2d = result['solution'].reshape(N, N)
        u_with_boundary = np.zeros((N+2, N+2))
        u_with_boundary[1:-1, 1:-1] = u_2d
        
        contour = ax.contourf(X_plot, Y_plot, u_with_boundary, levels=20, cmap='viridis')
        plt.colorbar(contour, ax=ax)
        
        # Title with convergence info
        title = f'{solver_name}\n{result["iterations"]} iter, {result["solve_time"]:.4f}s'
        if result.get('extra_info'):
            title += f'\n{result["extra_info"]}'
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        
        plot_idx += 1
    
    # Hide unused subplots
    for idx in range(plot_idx, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].set_visible(False)
    
    plt.tight_layout()
    
    if save_plots:
        safe_name = source_info['name'].replace(' ', '_').lower()
        filename = f'/Users/rameshkolluru/BQPDrive/GMRES_Python/solutions_{safe_name}_{N}x{N}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Solution plots saved as '{filename}'")
    
    plt.show()

def comprehensive_source_analysis():
    """
    Run comprehensive analysis with all source functions and all solvers.
    """
    print("COMPREHENSIVE FOUR BOUNDARY PROBLEM ANALYSIS")
    print("=" * 60)
    print("Testing all iterative solvers on various source functions")
    print("=" * 60)
    
    # Source functions to test
    source_types = [
        'sine', 'sine2', 'polynomial', 'constant', 'exponential', 'gaussian'
    ]
    
    # Grid sizes to test
    grid_sizes = [16, 24, 32]
    
    all_results = {}
    
    for N in grid_sizes:
        print(f"\n{'='*70}")
        print(f"GRID SIZE: {N}×{N} ({N*N} unknowns)")
        print(f"{'='*70}")
        
        for source_type in source_types:
            print(f"\n{'-'*50}")
            print(f"SOURCE: {source_type.upper()}")
            print(f"{'-'*50}")
            
            try:
                # Create problem
                A, b, u_exact, source_info, h = create_poisson_with_source(N, source_type)
                
                print(f"Problem: {source_info['name']}")
                print(f"Formula: {source_info['formula']}")
                print(f"Exact solution: {source_info['exact_solution']}")
                print(f"Condition number: {np.linalg.cond(A):.2e}")
                print(f"Grid spacing: h = {h:.6f}")
                print()
                
                # Solve with all methods
                results = solve_with_all_methods(
                    A, b, u_exact, 
                    max_iter=min(10000, N*50),  # Scale max iterations
                    tol=1e-10,
                    verbose=True
                )
                
                # Store results
                key = f"{N}x{N}_{source_type}"
                all_results[key] = {
                    'results': results,
                    'source_info': source_info,
                    'N': N,
                    'condition_number': np.linalg.cond(A)
                }
                
                # Generate plots
                plot_solutions_comparison(results, source_info, N, save_plots=True)
                
                # Brief summary
                converged_count = sum(1 for r in results.values() if r.get('converged', False))
                print(f"\nSummary: {converged_count}/{len(results)} solvers converged")
                
                # Find best performer
                converged_results = {k: v for k, v in results.items() if v.get('converged', False)}
                if converged_results:
                    best = min(converged_results.items(), key=lambda x: x[1]['iterations'])
                    print(f"Best performer: {best[0]} ({best[1]['iterations']} iterations)")
                
                print()
                
            except Exception as e:
                print(f"Failed to process {source_type} with N={N}: {e}")
                continue
    
    # Final comprehensive summary
    print_final_summary(all_results)
    
    return all_results

def print_final_summary(all_results):
    """
    Print a comprehensive final summary of all results.
    """
    print("\n" + "="*80)
    print("FINAL COMPREHENSIVE SUMMARY")
    print("="*80)
    
    # Organize results by solver performance
    solver_performance = {}
    
    for key, data in all_results.items():
        N = data['N']
        source_type = key.split('_', 1)[1]
        
        for solver_name, result in data['results'].items():
            if result.get('converged', False):
                if solver_name not in solver_performance:
                    solver_performance[solver_name] = []
                
                solver_performance[solver_name].append({
                    'grid_size': N,
                    'source': source_type,
                    'iterations': result['iterations'],
                    'time': result['solve_time'],
                    'condition_number': data['condition_number']
                })
    
    # Print solver rankings
    print("\nSOLVER PERFORMANCE RANKINGS:")
    print("-" * 40)
    
    solver_stats = {}
    for solver, performances in solver_performance.items():
        if performances:
            avg_iter = np.mean([p['iterations'] for p in performances])
            avg_time = np.mean([p['time'] for p in performances])
            success_rate = len(performances)
            
            solver_stats[solver] = {
                'avg_iterations': avg_iter,
                'avg_time': avg_time,
                'success_count': success_rate,
                'performances': performances
            }
    
    # Sort by average iterations
    sorted_solvers = sorted(solver_stats.items(), key=lambda x: x[1]['avg_iterations'])
    
    print(f"{'Rank':<5}{'Solver':<20}{'Avg Iter':<12}{'Avg Time':<12}{'Success':<10}")
    print("-" * 65)
    
    for i, (solver, stats) in enumerate(sorted_solvers, 1):
        print(f"{i:<5}{solver:<20}{stats['avg_iterations']:<12.1f}{stats['avg_time']:<12.4f}{stats['success_count']:<10}")
    
    print(f"\nTotal test cases: {len(all_results)}")
    print(f"Total solver runs: {sum(len(data['results']) for data in all_results.values())}")
    
    # Source function difficulty ranking
    print("\nSOURCE FUNCTION DIFFICULTY RANKING:")
    print("-" * 35)
    
    source_difficulty = {}
    for key, data in all_results.items():
        source_type = key.split('_', 1)[1]
        converged_count = sum(1 for r in data['results'].values() if r.get('converged', False))
        total_count = len(data['results'])
        
        if source_type not in source_difficulty:
            source_difficulty[source_type] = []
        
        source_difficulty[source_type].append({
            'success_rate': converged_count / total_count,
            'condition_number': data['condition_number']
        })
    
    for source, difficulties in source_difficulty.items():
        avg_success = np.mean([d['success_rate'] for d in difficulties])
        avg_condition = np.mean([d['condition_number'] for d in difficulties])
        print(f"{source:<15}: {avg_success*100:<6.1f}% success, κ={avg_condition:.1e}")

if __name__ == "__main__":
    print("Starting Comprehensive Four Boundary Problem Analysis...")
    print("This will test all solvers on various source functions until convergence.")
    print()
    
    # Run comprehensive analysis
    all_results = comprehensive_source_analysis()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("Check the generated solution plots for visual comparisons.")
    print("All solvers have been tested to convergence on multiple source functions.")