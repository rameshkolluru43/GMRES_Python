"""
Detailed Analysis: Maximum Iteration Count Investigation
======================================================

This script specifically analyzes which iterative method requires the most iterations
to reach absolute convergence (1e-8) under different conditions:

1. Constant boundary conditions (all four boundaries can have different values)
2. Different initial conditions 
3. Various source functions
4. Absolute convergence tolerance of 1e-8

The goal is to identify the slowest converging method under these specific conditions.
"""

import numpy as np
import matplotlib.pyplot as plt
from gmres import gmres, jacobi_preconditioner
from iterative_solvers import SOLVERS, estimate_optimal_omega
import time
import warnings
warnings.filterwarnings('ignore')

def create_poisson_with_bc_and_source(N, source_type="constant", 
                                    bc_left=1.0, bc_right=2.0, bc_bottom=0.5, bc_top=1.5):
    """
    Create 2D Poisson problem with non-homogeneous boundary conditions and various sources.
    
    -∇²u = f(x,y) in Ω = (0,1)×(0,1)
    u = bc_left on left boundary (x=0)
    u = bc_right on right boundary (x=1)  
    u = bc_bottom on bottom boundary (y=0)
    u = bc_top on top boundary (y=1)
    
    Parameters:
    -----------
    N : int
        Grid size (N×N interior points)
    source_type : str
        Type of source function
    bc_left, bc_right, bc_bottom, bc_top : float
        Boundary condition values
    
    Returns:
    --------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector including BC contributions
    boundary_info : dict
        Information about boundary conditions
    source_info : dict
        Information about source function
    """
    h = 1.0 / (N + 1)
    x = np.linspace(h, 1-h, N)
    y = np.linspace(h, 1-h, N)
    X, Y = np.meshgrid(x, y)
    
    # Define various source functions
    if source_type == "constant":
        f = np.ones_like(X)
        source_info = {'name': 'Constant Source', 'formula': 'f(x,y) = 1'}
    elif source_type == "variable_constant":
        f = 5.0 * np.ones_like(X)
        source_info = {'name': 'Variable Constant', 'formula': 'f(x,y) = 5'}
    elif source_type == "linear":
        f = X + Y
        source_info = {'name': 'Linear Source', 'formula': 'f(x,y) = x + y'}
    elif source_type == "quadratic":
        f = X**2 + Y**2
        source_info = {'name': 'Quadratic Source', 'formula': 'f(x,y) = x² + y²'}
    elif source_type == "sine":
        f = np.sin(np.pi * X) * np.sin(np.pi * Y)
        source_info = {'name': 'Sine Source', 'formula': 'f(x,y) = sin(πx)sin(πy)'}
    elif source_type == "exponential":
        f = np.exp(X * Y)
        source_info = {'name': 'Exponential Source', 'formula': 'f(x,y) = exp(xy)'}
    elif source_type == "gaussian":
        sigma = 0.2
        f = np.exp(-((X-0.5)**2 + (Y-0.5)**2)/(2*sigma**2))
        source_info = {'name': 'Gaussian Source', 'formula': 'f(x,y) = exp(-[(x-0.5)²+(y-0.5)²]/(2σ²))'}
    else:
        f = np.zeros_like(X)
        source_info = {'name': 'Zero Source', 'formula': 'f(x,y) = 0'}
    
    # Create coefficient matrix and RHS vector
    n_points = N * N
    A = np.zeros((n_points, n_points))
    b = np.zeros(n_points)
    
    def get_index(i, j):
        return i * N + j
    
    # Fill matrix with 5-point stencil and boundary conditions
    for i in range(N):
        for j in range(N):
            idx = get_index(i, j)
            
            # Central point coefficient
            A[idx, idx] = -4.0 / (h**2)
            
            # Right-hand side from source function
            b[idx] = f[i, j]
            
            # Handle boundary conditions and neighbors
            # Left neighbor or left boundary
            if j > 0:
                A[idx, get_index(i, j-1)] = 1.0 / (h**2)
            else:  # j == 0, left boundary
                b[idx] -= bc_left / (h**2)
            
            # Right neighbor or right boundary  
            if j < N-1:
                A[idx, get_index(i, j+1)] = 1.0 / (h**2)
            else:  # j == N-1, right boundary
                b[idx] -= bc_right / (h**2)
            
            # Bottom neighbor or bottom boundary
            if i > 0:
                A[idx, get_index(i-1, j)] = 1.0 / (h**2)
            else:  # i == 0, bottom boundary  
                b[idx] -= bc_bottom / (h**2)
            
            # Top neighbor or top boundary
            if i < N-1:
                A[idx, get_index(i+1, j)] = 1.0 / (h**2)
            else:  # i == N-1, top boundary
                b[idx] -= bc_top / (h**2)
    
    boundary_info = {
        'left': bc_left,
        'right': bc_right, 
        'bottom': bc_bottom,
        'top': bc_top,
        'description': f'BC: left={bc_left}, right={bc_right}, bottom={bc_bottom}, top={bc_top}'
    }
    
    return A, b, boundary_info, source_info, h

def solve_with_different_initial_conditions(A, b, max_iter=20000, tol=1e-8):
    """
    Solve the system with all methods using different initial conditions.
    Focus on finding which method takes the MOST iterations.
    
    Parameters:
    -----------
    A : ndarray
        Coefficient matrix
    b : ndarray
        Right-hand side vector  
    max_iter : int
        Maximum iterations allowed
    tol : float
        Absolute convergence tolerance (1e-8)
    
    Returns:
    --------
    results : dict
        Detailed results including iteration counts for each initial condition
    """
    n = len(b)
    
    # Different initial conditions to test
    initial_conditions = {
        'zero': np.zeros(n),
        'ones': np.ones(n),
        'random_small': np.random.rand(n) * 0.1,
        'random_large': np.random.rand(n) * 10,
        'alternating': np.array([(-1)**i for i in range(n)]),
        'linear_ramp': np.linspace(0, 1, n),
        'center_spike': np.zeros(n)
    }
    
    # Add a spike in the center for center_spike initial condition
    center_idx = n // 2
    initial_conditions['center_spike'][center_idx] = 10.0
    
    # Solvers to test
    solvers_to_test = [
        ('Jacobi', 'jacobi'),
        ('Gauss-Seidel', 'gauss_seidel'),
        ('SOR', 'sor'),
        ('Conjugate Gradient', 'cg'),
        ('BiCGSTAB', 'bicgstab'),
        ('GMRES', 'gmres'),
        ('GMRES+Precond', 'gmres_precond')
    ]
    
    all_results = {}
    
    print(f"{'Solver':<20} {'Init Condition':<15} {'Iterations':<12} {'Time(s)':<10} {'Final Residual':<15} {'Status':<12}")
    print("-" * 100)
    
    for solver_name, solver_key in solvers_to_test:
        solver_results = {}
        
        for init_name, x0 in initial_conditions.items():
            start_time = time.time()
            
            try:
                if solver_key == 'jacobi':
                    from iterative_solvers import jacobi_solver
                    x_sol, iterations, residual_norm = jacobi_solver(
                        A, b, x0=x0.copy(), max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'gauss_seidel':
                    from iterative_solvers import gauss_seidel_solver
                    x_sol, iterations, residual_norm = gauss_seidel_solver(
                        A, b, x0=x0.copy(), max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'sor':
                    from iterative_solvers import sor_solver
                    omega_opt = estimate_optimal_omega(A)
                    x_sol, iterations, residual_norm = sor_solver(
                        A, b, omega=omega_opt, x0=x0.copy(), max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'cg':
                    from iterative_solvers import conjugate_gradient_solver
                    x_sol, iterations, residual_norm = conjugate_gradient_solver(
                        A, b, x0=x0.copy(), max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'bicgstab':
                    from iterative_solvers import bicgstab_solver
                    x_sol, iterations, residual_norm = bicgstab_solver(
                        A, b, x0=x0.copy(), max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'gmres':
                    x_sol, iterations, residual_norm = gmres(
                        A, b, x0=x0.copy(), restart=50, max_iter=max_iter, tol=tol
                    )
                
                elif solver_key == 'gmres_precond':
                    precond = jacobi_preconditioner(A)
                    x_sol, iterations, residual_norm = gmres(
                        A, b, x0=x0.copy(), restart=50, max_iter=max_iter, tol=tol, 
                        preconditioner=precond
                    )
                
                elif solver_key == 'cgs':
                    # Skip CGS for now as it's not implemented
                    continue
                        
                solve_time = time.time() - start_time
                converged = residual_norm < tol
                status = "CONVERGED" if converged else "MAX_ITER_REACHED"
                
                solver_results[init_name] = {
                    'iterations': iterations,
                    'solve_time': solve_time,
                    'residual_norm': residual_norm,
                    'converged': converged,
                    'solution': x_sol
                }
                
                print(f"{solver_name:<20} {init_name:<15} {iterations:<12} {solve_time:<10.4f} {residual_norm:<15.2e} {status:<12}")
                
            except Exception as e:
                solver_results[init_name] = {
                    'error': str(e),
                    'converged': False
                }
                print(f"{solver_name:<20} {init_name:<15} {'FAILED':<12} - {str(e)[:30]}")
        
        all_results[solver_name] = solver_results
        print()  # Add space between solvers
    
    return all_results

def analyze_maximum_iterations(all_results):
    """
    Analyze which method consistently takes the most iterations.
    """
    print("\n" + "="*80)
    print("MAXIMUM ITERATION ANALYSIS")
    print("="*80)
    
    # Find maximum iterations for each solver across all initial conditions
    solver_max_iterations = {}
    solver_avg_iterations = {}
    
    for solver_name, solver_results in all_results.items():
        iterations_list = []
        max_iter = 0
        max_init_condition = ""
        
        for init_name, result in solver_results.items():
            if 'iterations' in result and result.get('converged', False):
                iterations = result['iterations']
                iterations_list.append(iterations)
                
                if iterations > max_iter:
                    max_iter = iterations
                    max_init_condition = init_name
        
        if iterations_list:
            solver_max_iterations[solver_name] = {
                'max_iterations': max_iter,
                'worst_initial_condition': max_init_condition,
                'avg_iterations': np.mean(iterations_list),
                'std_iterations': np.std(iterations_list),
                'successful_runs': len(iterations_list)
            }
    
    # Sort by maximum iterations (descending)
    sorted_by_max = sorted(solver_max_iterations.items(), 
                          key=lambda x: x[1]['max_iterations'], reverse=True)
    
    print("RANKING BY MAXIMUM ITERATIONS (Highest to Lowest):")
    print("-" * 75)
    print(f"{'Rank':<5}{'Solver':<20}{'Max Iter':<12}{'Worst Init':<15}{'Avg Iter':<12}{'Std Dev':<10}")
    print("-" * 75)
    
    for i, (solver, stats) in enumerate(sorted_by_max, 1):
        print(f"{i:<5}{solver:<20}{stats['max_iterations']:<12}{stats['worst_initial_condition']:<15}"
              f"{stats['avg_iterations']:<12.1f}{stats['std_iterations']:<10.1f}")
    
    # Sort by average iterations (descending) 
    sorted_by_avg = sorted(solver_max_iterations.items(),
                          key=lambda x: x[1]['avg_iterations'], reverse=True)
    
    print(f"\nRANKING BY AVERAGE ITERATIONS (Highest to Lowest):")
    print("-" * 75)
    print(f"{'Rank':<5}{'Solver':<20}{'Avg Iter':<12}{'Max Iter':<12}{'Success Rate':<12}")
    print("-" * 75)
    
    for i, (solver, stats) in enumerate(sorted_by_avg, 1):
        success_rate = stats['successful_runs'] / 7 * 100  # 7 initial conditions tested
        print(f"{i:<5}{solver:<20}{stats['avg_iterations']:<12.1f}{stats['max_iterations']:<12}"
              f"{success_rate:<12.1f}%")
    
    # Identify the absolute worst performer
    if sorted_by_max:
        worst_solver = sorted_by_max[0]
        print(f"\n🔍 SLOWEST CONVERGING METHOD:")
        print(f"   Solver: {worst_solver[0]}")
        print(f"   Maximum iterations: {worst_solver[1]['max_iterations']}")
        print(f"   Worst initial condition: {worst_solver[1]['worst_initial_condition']}")
        print(f"   Average iterations: {worst_solver[1]['avg_iterations']:.1f}")
    
    return solver_max_iterations

def comprehensive_boundary_analysis():
    """
    Run comprehensive analysis with different boundary conditions, sources, and initial conditions.
    """
    print("COMPREHENSIVE BOUNDARY CONDITION AND ITERATION ANALYSIS")
    print("=" * 70)
    print("Objective: Find which method takes MOST iterations to converge to 1e-8")
    print("=" * 70)
    
    # Test configurations
    test_configs = [
        # Configuration 1: Different BC values, constant source
        {
            'name': 'Different BC - Constant Source',
            'N': 20,
            'source_type': 'constant', 
            'bc_left': 1.0, 'bc_right': 2.0, 'bc_bottom': 0.5, 'bc_top': 1.5
        },
        # Configuration 2: Same BC values, variable source
        {
            'name': 'Same BC - Variable Source', 
            'N': 20,
            'source_type': 'variable_constant',
            'bc_left': 1.0, 'bc_right': 1.0, 'bc_bottom': 1.0, 'bc_top': 1.0
        },
        # Configuration 3: Large BC differences, quadratic source
        {
            'name': 'Large BC Diff - Quadratic Source',
            'N': 20, 
            'source_type': 'quadratic',
            'bc_left': 0.0, 'bc_right': 10.0, 'bc_bottom': -2.0, 'bc_top': 8.0
        },
        # Configuration 4: Smaller grid, complex source
        {
            'name': 'Small Grid - Complex Source',
            'N': 16,
            'source_type': 'gaussian',
            'bc_left': 2.5, 'bc_right': -1.5, 'bc_bottom': 0.0, 'bc_top': 3.0
        },
        # Configuration 5: Larger grid, simple source
        {
            'name': 'Large Grid - Simple Source',
            'N': 24,
            'source_type': 'linear', 
            'bc_left': 0.1, 'bc_right': 0.9, 'bc_bottom': 0.3, 'bc_top': 0.7
        }
    ]
    
    overall_max_iterations = {}
    
    for config in test_configs:
        print(f"\n{'='*60}")
        print(f"CONFIGURATION: {config['name']}")
        print(f"Grid: {config['N']}×{config['N']}, Source: {config['source_type']}")
        print(f"BC: L={config['bc_left']}, R={config['bc_right']}, "
              f"B={config['bc_bottom']}, T={config['bc_top']}")
        print(f"{'='*60}")
        
        try:
            # Create problem
            A, b, boundary_info, source_info, h = create_poisson_with_bc_and_source(
                config['N'], config['source_type'],
                config['bc_left'], config['bc_right'], 
                config['bc_bottom'], config['bc_top']
            )
            
            print(f"Problem setup:")
            print(f"  {source_info['name']}: {source_info['formula']}")
            print(f"  {boundary_info['description']}")
            print(f"  Condition number: {np.linalg.cond(A):.2e}")
            print(f"  Grid spacing: h = {h:.6f}")
            print()
            
            # Solve with all methods and initial conditions
            results = solve_with_different_initial_conditions(A, b, max_iter=25000, tol=1e-8)
            
            # Analyze results for this configuration
            max_iter_analysis = analyze_maximum_iterations(results)
            
            # Store overall results
            for solver, stats in max_iter_analysis.items():
                if solver not in overall_max_iterations:
                    overall_max_iterations[solver] = []
                overall_max_iterations[solver].append({
                    'config': config['name'],
                    'max_iterations': stats['max_iterations'],
                    'avg_iterations': stats['avg_iterations']
                })
        
        except Exception as e:
            print(f"Failed to process configuration '{config['name']}': {e}")
            continue
    
    # Final overall analysis
    print("\n" + "="*80)
    print("OVERALL ANALYSIS ACROSS ALL CONFIGURATIONS")
    print("="*80)
    
    # Calculate overall statistics
    overall_stats = {}
    for solver, config_results in overall_max_iterations.items():
        if config_results:
            max_of_maxes = max(cr['max_iterations'] for cr in config_results)
            avg_of_maxes = np.mean([cr['max_iterations'] for cr in config_results])
            avg_of_avgs = np.mean([cr['avg_iterations'] for cr in config_results])
            
            overall_stats[solver] = {
                'absolute_max': max_of_maxes,
                'avg_max': avg_of_maxes,
                'avg_avg': avg_of_avgs,
                'configs_tested': len(config_results)
            }
    
    # Final ranking by absolute maximum iterations
    final_ranking = sorted(overall_stats.items(), 
                          key=lambda x: x[1]['absolute_max'], reverse=True)
    
    print("FINAL RANKING - METHODS REQUIRING MOST ITERATIONS:")
    print("-" * 65)
    print(f"{'Rank':<5}{'Solver':<20}{'Absolute Max':<15}{'Avg of Max':<15}{'Avg Overall':<15}")
    print("-" * 65)
    
    for i, (solver, stats) in enumerate(final_ranking, 1):
        print(f"{i:<5}{solver:<20}{stats['absolute_max']:<15}"
              f"{stats['avg_max']:<15.1f}{stats['avg_avg']:<15.1f}")
    
    if final_ranking:
        slowest = final_ranking[0]
        print(f"\n🏆 DEFINITIVE ANSWER:")
        print(f"   The method requiring the MOST iterations is: {slowest[0]}")
        print(f"   Maximum iterations observed: {slowest[1]['absolute_max']}")
        print(f"   This occurred across {slowest[1]['configs_tested']} different configurations")
        
        # Find which configuration caused the worst performance
        worst_config = ""
        worst_max = 0
        for solver, config_results in overall_max_iterations.items():
            if solver == slowest[0]:
                for cr in config_results:
                    if cr['max_iterations'] > worst_max:
                        worst_max = cr['max_iterations']
                        worst_config = cr['config']
        
        print(f"   Worst performance occurred in: {worst_config}")
    
    return overall_max_iterations

if __name__ == "__main__":
    print("Starting Maximum Iteration Analysis...")
    print("Testing all solvers with:")
    print("- Constant boundary conditions (different values on each boundary)")
    print("- Different initial conditions")
    print("- Various source functions") 
    print("- Absolute convergence tolerance: 1e-8")
    print()
    
    # Set random seed for reproducible results
    np.random.seed(42)
    
    # Run comprehensive analysis
    results = comprehensive_boundary_analysis()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("The method requiring the most iterations has been identified above.")