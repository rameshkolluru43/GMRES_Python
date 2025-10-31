"""
Quick test of the boundary problem analysis to verify implementation.
"""

import numpy as np
from boundary_problem_analysis import create_2d_poisson_with_boundaries, generate_initial_conditions
from gmres import gmres, jacobi_preconditioner

def quick_test():
    """Quick test with small problem size"""
    print("QUICK TEST - Boundary Problem Analysis")
    print("=" * 40)
    
    # Small test case
    N = 8  # 8x8 grid
    print(f"Testing {N}×{N} grid ({N*N} unknowns)")
    
    # Create problem
    A, b, u_exact, boundary_vals, h = create_2d_poisson_with_boundaries(N)
    print(f"Matrix shape: {A.shape}")
    print(f"Grid spacing: {h:.4f}")
    print(f"Boundary values: {boundary_vals}")
    
    # Test different initial conditions
    initial_conditions = generate_initial_conditions(N, u_exact, "basic")
    print(f"Initial conditions: {list(initial_conditions.keys())}")
    
    # Create preconditioner
    precond = jacobi_preconditioner(A)
    
    print(f"\n{'Initial Condition':<15} {'Iterations':<12} {'Final Error':<12}")
    print("-" * 45)
    
    for ic_name, x0 in initial_conditions.items():
        try:
            x_sol, iterations, residual_norm = gmres(
                A, b, x0=x0,
                restart=30,
                max_iter=100,
                tol=1e-8,
                preconditioner=precond
            )
            
            final_error = np.linalg.norm(x_sol - u_exact)
            print(f"{ic_name:<15} {iterations:<12} {final_error:<12.2e}")
            
        except Exception as e:
            print(f"{ic_name:<15} {'FAILED':<12} - {str(e)[:20]}")
    
    print("\nQuick test completed successfully!")

if __name__ == "__main__":
    quick_test()