"""
Supplementary Analysis: Initial Guess Impact on GMRES for Poisson Equations
==========================================================================

This script provides additional detailed analysis of how initial guesses
affect GMRES convergence for Poisson solver matrices.
"""

import numpy as np
import matplotlib.pyplot as plt
from gmres import gmres, jacobi_preconditioner
import time
from test_poisson_initial_guess import create_poisson_2d_matrix, create_exact_solution_2d, create_rhs_from_exact


def detailed_initial_guess_analysis():
    """
    Perform detailed analysis with statistical insights.
    """
    print("DETAILED INITIAL GUESS ANALYSIS FOR POISSON GMRES")
    print("=" * 60)
    
    # Test different problem sizes
    problem_sizes = [100, 150]
    
    all_results = {}
    
    for n in problem_sizes:
        print(f"\nAnalyzing {n}×{n} Poisson problem ({n*n} unknowns)")
        print("-" * 50)
        
        # Create Poisson matrix
        A, h = create_poisson_2d_matrix(n, n)
        u_exact = create_exact_solution_2d(n, n, "sin")
        b = create_rhs_from_exact(A, u_exact)
        
        condition_number = np.linalg.cond(A)
        print(f"Condition number: {condition_number:.2e}")
        print(f"Matrix size: {A.shape[0]}×{A.shape[1]}")
        
        # Generate systematic initial guesses
        initial_guesses = {}
        
        # 1. Zero vector
        initial_guesses['Zero'] = np.zeros(n*n)
        
        # 2. Random vectors with different magnitudes
        np.random.seed(42)
        for scale in [0.01, 0.1, 1.0, 10.0]:
            initial_guesses[f'Random (σ={scale})'] = scale * np.random.randn(n*n)
        
        # 3. Constant vectors
        for const in [0.1, 0.5, 1.0, 2.0]:
            initial_guesses[f'Constant ({const})'] = const * np.ones(n*n)
        
        # 4. Perturbed exact solutions
        np.random.seed(123)
        for noise_level in [0.01, 0.1, 0.5, 1.0]:
            perturbed = u_exact + noise_level * np.random.randn(n*n)
            initial_guesses[f'Exact + {noise_level}×noise'] = perturbed
        
        # 5. Smooth functions that satisfy boundary conditions
        smooth_guess = np.zeros(n*n)
        for i in range(n):
            for j in range(n):
                x = (i + 1) * h
                y = (j + 1) * h
                idx = i * n + j
                # Polynomial satisfying boundary conditions
                smooth_guess[idx] = x * (1-x) * y * (1-y)
        initial_guesses['Smooth polynomial'] = smooth_guess
        
        # Test each initial guess
        results = {}
        
        print(f"\n{'Initial Guess':<20} {'Iterations':<12} {'Time':<8} {'||x₀-u*||':<12} {'Final Error':<12}")
        print("-" * 75)
        
        for guess_name, x0 in initial_guesses.items():
            # Measure distance from exact solution
            initial_distance = np.linalg.norm(x0 - u_exact)
            
            # Solve with GMRES
            start_time = time.time()
            try:
                x_sol, iterations, residual_norm = gmres(
                    A, b, x0=x0,
                    restart=50,
                    max_iter=300,
                    tol=1e-10
                )
                solve_time = time.time() - start_time
                final_error = np.linalg.norm(x_sol - u_exact)
                
                results[guess_name] = {
                    'iterations': iterations,
                    'time': solve_time,
                    'initial_distance': initial_distance,
                    'final_error': final_error,
                    'residual': residual_norm,
                    'converged': True
                }
                
                print(f"{guess_name:<20} {iterations:<12} {solve_time:<8.4f} {initial_distance:<12.2e} {final_error:<12.2e}")
                
            except Exception as e:
                results[guess_name] = {
                    'iterations': -1,
                    'converged': False,
                    'error': str(e)
                }
                print(f"{guess_name:<20} {'FAILED':<12}")
        
        all_results[n] = {
            'results': results,
            'condition_number': condition_number,
            'matrix_size': n*n
        }
    
    # Statistical analysis
    print("\n" + "="*60)
    print("STATISTICAL ANALYSIS")
    print("="*60)
    
    for n, data in all_results.items():
        print(f"\n{n}×{n} Problem Analysis:")
        results = data['results']
        converged_results = {k: v for k, v in results.items() if v.get('converged', False)}
        
        if not converged_results:
            print("  No converged solutions!")
            continue
        
        # Extract data for analysis
        iterations = [r['iterations'] for r in converged_results.values()]
        distances = [r['initial_distance'] for r in converged_results.values()]
        
        # Basic statistics
        print(f"  Iterations - Min: {min(iterations)}, Max: {max(iterations)}, Mean: {np.mean(iterations):.1f}, Std: {np.std(iterations):.1f}")
        
        # Find best/worst performers
        best = min(converged_results.items(), key=lambda x: x[1]['iterations'])
        worst = max(converged_results.items(), key=lambda x: x[1]['iterations'])
        
        print(f"  Best:  {best[0]} ({best[1]['iterations']} iterations)")
        print(f"  Worst: {worst[0]} ({worst[1]['iterations']} iterations)")
        
        # Correlation between initial distance and iterations
        if len(distances) > 2:
            correlation = np.corrcoef(distances, iterations)[0, 1]
            print(f"  Correlation (distance vs iterations): {correlation:.3f}")
    
    return all_results


def convergence_rate_analysis():
    """
    Analyze convergence rates for different initial guesses.
    """
    print("\n" + "="*60)
    print("CONVERGENCE RATE ANALYSIS")
    print("="*60)
    
    n = 15  # Moderate size for detailed analysis
    A, h = create_poisson_2d_matrix(n, n)
    u_exact = create_exact_solution_2d(n, n, "sin")
    b = create_rhs_from_exact(A, u_exact)
    
    # Select representative initial guesses
    initial_guesses = {
        'Zero': np.zeros(n*n),
        'Random small': 0.1 * np.random.randn(n*n),
        'Random large': np.random.randn(n*n),
        'Near exact': u_exact + 0.1 * np.random.randn(n*n),
        'Constant': np.ones(n*n)
    }
    
    convergence_data = {}
    
    for guess_name, x0 in initial_guesses.items():
        print(f"\nAnalyzing convergence rate for: {guess_name}")
        
        # Track convergence history
        residual_history = []
        error_history = []
        
        def callback(x, residual_norm, iteration):
            error = np.linalg.norm(x - u_exact)
            residual_history.append(residual_norm)
            error_history.append(error)
        
        # Solve with detailed monitoring
        x_sol, iterations, final_residual = gmres(
            A, b, x0=x0,
            restart=30,
            max_iter=200,
            tol=1e-12,
            callback=callback
        )
        
        convergence_data[guess_name] = {
            'residual_history': residual_history,
            'error_history': error_history,
            'iterations': iterations,
            'initial_distance': np.linalg.norm(x0 - u_exact)
        }
        
        # Estimate convergence rate (linear slope in log scale)
        if len(residual_history) > 10:
            log_residuals = np.log10(residual_history[5:])  # Skip initial iterations
            iter_range = range(5, len(residual_history))
            if len(iter_range) > 1:
                slope, _ = np.polyfit(iter_range, log_residuals, 1)
                convergence_rate = -slope  # Negative slope means decreasing residual
                print(f"  Convergence rate: {convergence_rate:.4f} orders/iteration")
                print(f"  Total iterations: {iterations}")
                convergence_data[guess_name]['convergence_rate'] = convergence_rate
    
    # Create convergence plot
    try:
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Residual convergence
        plt.subplot(2, 2, 1)
        for guess_name, data in convergence_data.items():
            plt.semilogy(data['residual_history'], label=guess_name, marker='o', markersize=2)
        plt.xlabel('Iteration')
        plt.ylabel('Residual Norm')
        plt.title('Residual Convergence Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Error convergence
        plt.subplot(2, 2, 2)
        for guess_name, data in convergence_data.items():
            plt.semilogy(data['error_history'], label=guess_name, marker='s', markersize=2)
        plt.xlabel('Iteration')
        plt.ylabel('Solution Error')
        plt.title('Error Convergence Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Iterations vs initial distance
        plt.subplot(2, 2, 3)
        names = list(convergence_data.keys())
        distances = [convergence_data[name]['initial_distance'] for name in names]
        iterations_list = [convergence_data[name]['iterations'] for name in names]
        
        plt.scatter(distances, iterations_list, s=100, alpha=0.7)
        for i, name in enumerate(names):
            plt.annotate(name, (distances[i], iterations_list[i]), 
                        xytext=(5, 5), textcoords='offset points')
        plt.xlabel('Initial Distance from Exact Solution')
        plt.ylabel('Iterations to Convergence')
        plt.title('Convergence vs Initial Guess Quality')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Convergence rates
        plt.subplot(2, 2, 4)
        rates = [convergence_data[name].get('convergence_rate', 0) for name in names]
        bars = plt.bar(range(len(names)), rates, alpha=0.7)
        plt.xlabel('Initial Guess')
        plt.ylabel('Convergence Rate (orders/iter)')
        plt.title('Convergence Rate Comparison')
        plt.xticks(range(len(names)), names, rotation=45)
        
        # Add value labels on bars
        for bar, rate in zip(bars, rates):
            if rate > 0:
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rates)*0.01,
                        f'{rate:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('/Users/rameshkolluru/BQPDrive/GMRES_Python/detailed_convergence_analysis.png', 
                   dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\nDetailed convergence plots saved as 'detailed_convergence_analysis.png'")
        
    except Exception as e:
        print(f"Plotting failed: {e}")
    
    return convergence_data


def preconditioning_impact_analysis():
    """
    Compare the effect of initial guesses with and without preconditioning.
    """
    print("\n" + "="*60)
    print("PRECONDITIONING IMPACT ANALYSIS")
    print("="*60)
    
    n = 20
    A, h = create_poisson_2d_matrix(n, n)
    u_exact = create_exact_solution_2d(n, n, "sin")
    b = create_rhs_from_exact(A, u_exact)
    
    # Create preconditioner
    precond = jacobi_preconditioner(A)
    
    # Test different initial guesses
    np.random.seed(42)
    initial_guesses = {
        'Zero': np.zeros(n*n),
        'Small random': 0.1 * np.random.randn(n*n),
        'Large random': np.random.randn(n*n),
        'Constant': np.ones(n*n),
        'Near exact': u_exact + 0.2 * np.random.randn(n*n)
    }
    
    print(f"\n{'Initial Guess':<15} {'No Precond':<12} {'With Precond':<12} {'Improvement':<12}")
    print("-" * 60)
    
    comparison_data = {}
    
    for guess_name, x0 in initial_guesses.items():
        # Without preconditioning
        x_sol1, iter1, res1 = gmres(A, b, x0=x0, restart=50, max_iter=300, tol=1e-8)
        
        # With preconditioning
        x_sol2, iter2, res2 = gmres(A, b, x0=x0, restart=50, max_iter=300, tol=1e-8, 
                                   preconditioner=precond)
        
        improvement = iter1 - iter2
        improvement_pct = (improvement / iter1) * 100 if iter1 > 0 else 0
        
        comparison_data[guess_name] = {
            'no_precond': iter1,
            'with_precond': iter2,
            'improvement': improvement,
            'improvement_pct': improvement_pct
        }
        
        print(f"{guess_name:<15} {iter1:<12} {iter2:<12} {improvement:<12} ({improvement_pct:+.1f}%)")
    
    # Summary statistics
    improvements = [data['improvement'] for data in comparison_data.values()]
    print(f"\nPreconditioning impact summary:")
    print(f"  Average improvement: {np.mean(improvements):.1f} iterations")
    print(f"  Best improvement: {max(improvements)} iterations")
    print(f"  Worst case: {min(improvements)} iterations")
    
    return comparison_data


if __name__ == "__main__":
    # Run detailed analysis
    print("Starting comprehensive initial guess analysis...")
    
    # 1. Detailed statistical analysis
    detailed_results = detailed_initial_guess_analysis()
    
    # 2. Convergence rate analysis
    convergence_results = convergence_rate_analysis()
    
    # 3. Preconditioning impact
    preconditioning_results = preconditioning_impact_analysis()
    
    print("\n" + "="*60)
    print("FINAL RECOMMENDATIONS")
    print("="*60)
    print("1. Zero initial guess is often a good default choice")
    print("2. If problem-specific information is available, use physically")
    print("   meaningful initial guesses (e.g., smooth functions)")
    print("3. Very large random initial guesses can slow convergence")
    print("4. Preconditioning generally reduces sensitivity to initial guess")
    print("5. For larger problems, good initial guesses become more important")
    print("\nAnalysis complete! Check the generated plots for visual insights.")