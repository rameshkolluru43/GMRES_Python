"""
Simple Analysis: Solver Performance with Good Initial Conditions
===============================================================

This script tests all iterative solvers with initial conditions that are
close to the actual solution to analyze how many iterations each method
requires to achieve convergence when starting from a good initial guess.

The analysis compares:
1. Zero initial condition (cold start)
2. Initial condition close to solution (warm start)
3. Multiple levels of "closeness" to the solution
"""

import numpy as np
import matplotlib.pyplot as plt
from gmres import gmres, jacobi_preconditioner
from iterative_solvers import SOLVERS, estimate_optimal_omega
import time
import warnings
warnings.filterwarnings('ignore')

def create_test_problem(N=20, problem_type="poisson_2d"):
    """
    Create a well-conditioned test problem with known solution.
    
    Parameters:
    -----------
    N : int
        Grid size for 2D problems or system size for 1D
    problem_type : str
        Type of test problem
    
    Returns:
    --------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector
    x_true : ndarray
        True solution
    problem_info : dict
        Information about the problem
    """
    if problem_type == "poisson_2d":
        # 2D Poisson problem with known analytical solution
        h = 1.0 / (N + 1)
        x = np.linspace(h, 1-h, N)
        y = np.linspace(h, 1-h, N)
        X, Y = np.meshgrid(x, y)
        
        # True solution: u(x,y) = sin(πx)sin(πy)
        u_true = np.sin(np.pi * X) * np.sin(np.pi * Y)
        x_true = u_true.flatten()
        
        # Source function: f(x,y) = 2π²sin(πx)sin(πy)
        f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)
        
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
                
                # Neighboring points (homogeneous boundary conditions)
                if j > 0:  # Left neighbor
                    A[idx, get_index(i, j-1)] = 1.0 / (h**2)
                
                if j < N-1:  # Right neighbor  
                    A[idx, get_index(i, j+1)] = 1.0 / (h**2)
                
                if i > 0:  # Bottom neighbor
                    A[idx, get_index(i-1, j)] = 1.0 / (h**2)
                
                if i < N-1:  # Top neighbor
                    A[idx, get_index(i+1, j)] = 1.0 / (h**2)
        
        problem_info = {
            'name': '2D Poisson Problem',
            'description': 'u(x,y) = sin(πx)sin(πy)',
            'grid_size': f'{N}×{N}',
            'condition_number': np.linalg.cond(A)
        }
    
    elif problem_type == "simple_spd":
        # Simple symmetric positive definite system
        np.random.seed(42)  # Reproducible results
        A_base = np.random.randn(N, N)
        A = A_base @ A_base.T + 0.1 * np.eye(N)  # Make SPD
        
        # Known solution
        x_true = np.random.randn(N)
        b = A @ x_true
        
        problem_info = {
            'name': 'Random SPD System',
            'description': f'Random {N}×{N} SPD matrix',
            'condition_number': np.linalg.cond(A)
        }
    
    elif problem_type == "diagonal_dominant":
        # Diagonally dominant system
        A = np.random.randn(N, N)
        A = A + (np.abs(A).sum(axis=1)[:, np.newaxis] - np.abs(np.diag(A))[:, np.newaxis] + 1) * np.eye(N)
        
        x_true = np.ones(N)  # Simple true solution
        b = A @ x_true
        
        problem_info = {
            'name': 'Diagonally Dominant System',
            'description': f'{N}×{N} diagonally dominant matrix',
            'condition_number': np.linalg.cond(A)
        }
    
    return A, b, x_true, problem_info

def generate_initial_conditions(x_true, noise_levels=[0.0, 0.01, 0.05, 0.1, 0.5, 1.0]):
    """
    Generate initial conditions at various distances from the true solution.
    
    Parameters:
    -----------
    x_true : ndarray
        True solution
    noise_levels : list
        Relative noise levels to add to true solution
    
    Returns:
    --------
    initial_conditions : dict
        Dictionary of initial conditions with descriptions
    """
    initial_conditions = {}
    
    # Zero initial condition
    initial_conditions['zero'] = {
        'x0': np.zeros_like(x_true),
        'description': 'Zero initial condition',
        'distance': np.linalg.norm(x_true)
    }
    
    # Random initial condition
    np.random.seed(123)
    x_random = np.random.randn(*x_true.shape)
    initial_conditions['random'] = {
        'x0': x_random,
        'description': 'Random initial condition',
        'distance': np.linalg.norm(x_random - x_true)
    }
    
    # Conditions close to true solution
    for noise_level in noise_levels:
        if noise_level == 0.0:
            x0 = x_true.copy()
            key = 'exact'
            desc = 'Exact solution'
        else:
            np.random.seed(42)  # Reproducible noise
            noise = np.random.randn(*x_true.shape)
            noise = noise / np.linalg.norm(noise) * np.linalg.norm(x_true) * noise_level
            x0 = x_true + noise
            key = f'noise_{noise_level:.2f}'
            desc = f'{noise_level*100:.0f}% relative noise'
        
        initial_conditions[key] = {
            'x0': x0,
            'description': desc,
            'distance': np.linalg.norm(x0 - x_true)
        }
    
    return initial_conditions

def test_all_solvers(A, b, x_true, initial_conditions, tol=1e-8, max_iter=5000):
    """
    Test all solvers with different initial conditions.
    
    Returns:
    --------
    results : dict
        Nested dictionary with results for each solver and initial condition
    """
    solvers = [
        ('Jacobi', 'jacobi'),
        ('Gauss-Seidel', 'gauss_seidel'),
        ('SOR', 'sor'),
        ('CG', 'cg'),
        ('BiCGSTAB', 'bicgstab'),
        ('GMRES', 'gmres'),
        ('GMRES+Precond', 'gmres_precond')
    ]
    
    results = {}
    
    print(f"{'Solver':<15} {'Init Condition':<15} {'Iterations':<12} {'Time(s)':<10} {'Final Error':<12} {'Status':<10}")
    print("-" * 90)
    
    for solver_name, solver_key in solvers:
        results[solver_name] = {}
        
        for init_name, init_data in initial_conditions.items():
            x0 = init_data['x0'].copy()
            start_time = time.time()
            
            try:
                if solver_key == 'jacobi':
                    from iterative_solvers import jacobi_solver
                    x_sol, iterations, residual_norm = jacobi_solver(
                        A, b, x0=x0, max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'gauss_seidel':
                    from iterative_solvers import gauss_seidel_solver
                    x_sol, iterations, residual_norm = gauss_seidel_solver(
                        A, b, x0=x0, max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'sor':
                    from iterative_solvers import sor_solver
                    omega_opt = estimate_optimal_omega(A)
                    x_sol, iterations, residual_norm = sor_solver(
                        A, b, omega=omega_opt, x0=x0, max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'cg':
                    from iterative_solvers import conjugate_gradient_solver
                    x_sol, iterations, residual_norm = conjugate_gradient_solver(
                        A, b, x0=x0, max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'bicgstab':
                    from iterative_solvers import bicgstab_solver
                    x_sol, iterations, residual_norm = bicgstab_solver(
                        A, b, x0=x0, max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'gmres':
                    x_sol, iterations, residual_norm = gmres(
                        A, b, x0=x0, restart=50, max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'gmres_precond':
                    precond = jacobi_preconditioner(A)
                    x_sol, iterations, residual_norm = gmres(
                        A, b, x0=x0, restart=50, max_iter=max_iter, tol=tol,
                        preconditioner=precond
                    )
                
                solve_time = time.time() - start_time
                final_error = np.linalg.norm(x_sol - x_true)
                converged = residual_norm < tol
                
                results[solver_name][init_name] = {
                    'iterations': iterations,
                    'solve_time': solve_time,
                    'residual_norm': residual_norm,
                    'final_error': final_error,
                    'converged': converged,
                    'initial_distance': init_data['distance']
                }
                
                status = "CONVERGED" if converged else "MAX_ITER"
                print(f"{solver_name:<15} {init_name:<15} {iterations:<12} {solve_time:<10.4f} "
                      f"{final_error:<12.2e} {status:<10}")
            
            except Exception as e:
                results[solver_name][init_name] = {
                    'error': str(e),
                    'converged': False
                }
                print(f"{solver_name:<15} {init_name:<15} {'FAILED':<12} - {str(e)[:30]}")
        
        print()  # Space between solvers
    
    return results

def analyze_results(results, initial_conditions):
    """
    Analyze and summarize the results.
    """
    print("\n" + "="*80)
    print("ANALYSIS: IMPACT OF GOOD INITIAL CONDITIONS")
    print("="*80)
    
    # Compare zero vs. best initial condition for each solver
    print("\nCOMPARISON: Zero vs. Best Initial Condition")
    print("-" * 60)
    print(f"{'Solver':<15} {'Zero Init':<12} {'Best Init':<12} {'Improvement':<15} {'Best IC':<15}")
    print("-" * 60)
    
    for solver_name, solver_results in results.items():
        if 'zero' in solver_results and solver_results['zero'].get('converged', False):
            zero_iter = solver_results['zero']['iterations']
            
            # Find best performing initial condition
            best_iter = float('inf')
            best_ic = 'none'
            
            for ic_name, ic_result in solver_results.items():
                if ic_result.get('converged', False) and ic_result['iterations'] < best_iter:
                    best_iter = ic_result['iterations']
                    best_ic = ic_name
            
            if best_iter < float('inf'):
                if best_iter == 0:
                    improvement = "Inf x" if zero_iter > 0 else "1x"
                else:
                    improvement = f"{zero_iter/best_iter:.1f}x"
                print(f"{solver_name:<15} {zero_iter:<12} {best_iter:<12} {improvement:<15} {best_ic:<15}")
    
    # Show effect of initial condition quality
    print(f"\n{'Solver':<15} {'IC Distance':<12} {'Iterations':<12} {'Trend':<10}")
    print("-" * 50)
    
    for solver_name, solver_results in results.items():
        # Sort by initial distance
        sorted_results = []
        for ic_name, ic_result in solver_results.items():
            if ic_result.get('converged', False):
                sorted_results.append((
                    ic_result['initial_distance'],
                    ic_result['iterations'],
                    ic_name
                ))
        
        sorted_results.sort()
        
        if len(sorted_results) >= 2:
            # Show trend from best to worst
            best = sorted_results[0]
            worst = sorted_results[-1]
            
            if worst[1] > best[1]:
                trend = "↗ Worse"
            elif worst[1] < best[1]:
                trend = "↘ Better"
            else:
                trend = "→ Same"
            
            print(f"{solver_name:<15} {best[0]:<12.2f} {best[1]:<12} {trend:<10}")
            print(f"{'':>15} {worst[0]:<12.2f} {worst[1]:<12}")
            print()

def plot_results(results, initial_conditions, problem_info):
    """
    Create visualization of results.
    """
    # Prepare data for plotting
    solvers = list(results.keys())
    ic_names = list(initial_conditions.keys())
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Iterations vs Initial Distance
    for solver_name in solvers[:4]:  # Show first 4 solvers to avoid clutter
        if solver_name in results:
            distances = []
            iterations = []
            
            for ic_name in ic_names:
                if ic_name in results[solver_name]:
                    result = results[solver_name][ic_name]
                    if result.get('converged', False):
                        distances.append(result['initial_distance'])
                        iterations.append(result['iterations'])
            
            if distances:
                ax1.plot(distances, iterations, 'o-', label=solver_name)
    
    ax1.set_xlabel('Initial Distance from True Solution')
    ax1.set_ylabel('Iterations to Convergence')
    ax1.set_title('Convergence vs Initial Condition Quality')
    ax1.legend()
    ax1.grid(True)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    
    # Plot 2: Bar chart of iterations for zero vs best initial condition
    solver_names = []
    zero_iters = []
    best_iters = []
    
    for solver_name in solvers:
        if solver_name in results:
            if 'zero' in results[solver_name] and results[solver_name]['zero'].get('converged', False):
                zero_iter = results[solver_name]['zero']['iterations']
                
                # Find best iteration count
                best_iter = min(
                    result['iterations'] for result in results[solver_name].values()
                    if result.get('converged', False)
                )
                
                solver_names.append(solver_name)
                zero_iters.append(zero_iter)
                best_iters.append(best_iter)
    
    x = np.arange(len(solver_names))
    width = 0.35
    
    ax2.bar(x - width/2, zero_iters, width, label='Zero Initial', alpha=0.8)
    ax2.bar(x + width/2, best_iters, width, label='Best Initial', alpha=0.8)
    
    ax2.set_xlabel('Solver')
    ax2.set_ylabel('Iterations')
    ax2.set_title('Zero vs Best Initial Condition')
    ax2.set_xticks(x)
    ax2.set_xticklabels(solver_names, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    filename = f"initial_condition_analysis_{problem_info['name'].replace(' ', '_').lower()}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved as: {filename}")
    
    plt.show()

def main():
    """
    Run the simple analysis with different test problems.
    """
    print("SIMPLE ANALYSIS: SOLVER PERFORMANCE WITH GOOD INITIAL CONDITIONS")
    print("=" * 70)
    print("Testing how solvers perform when starting close to the solution")
    print("=" * 70)
    
    # Test different problems
    test_problems = [
        ('poisson_2d', 16),
        ('simple_spd', 50),
        ('diagonal_dominant', 30)
    ]
    
    for problem_type, size in test_problems:
        print(f"\n{'='*50}")
        print(f"PROBLEM: {problem_type.upper()}, SIZE: {size}")
        print(f"{'='*50}")
        
        # Create test problem
        A, b, x_true, problem_info = create_test_problem(size, problem_type)
        
        print(f"Problem: {problem_info['name']}")
        print(f"Description: {problem_info['description']}")
        print(f"Condition number: {problem_info['condition_number']:.2e}")
        print()
        
        # Generate initial conditions
        initial_conditions = generate_initial_conditions(x_true)
        
        print("Initial conditions generated:")
        for ic_name, ic_data in initial_conditions.items():
            print(f"  {ic_name}: {ic_data['description']} (distance: {ic_data['distance']:.2e})")
        print()
        
        # Test all solvers
        results = test_all_solvers(A, b, x_true, initial_conditions, tol=1e-8)
        
        # Analyze results
        analyze_results(results, initial_conditions)
        
        # Create plots
        plot_results(results, initial_conditions, problem_info)

if __name__ == "__main__":
    main()