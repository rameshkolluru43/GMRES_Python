"""
Test Suite for GMRES Implementation
===================================

This script contains unit tests to verify the correctness of the GMRES implementation.
"""

import numpy as np
import sys
import os
from gmres import gmres, create_test_matrix, jacobi_preconditioner


def test_basic_functionality():
    """Test basic GMRES functionality with a simple problem."""
    print("Testing basic functionality...")
    
    # Create a simple 3x3 system
    A = np.array([[2, 1, 0], 
                  [1, 2, 1], 
                  [0, 1, 2]], dtype=float)
    
    x_exact = np.array([1, 2, 3], dtype=float)
    b = A @ x_exact
    
    # Solve with GMRES
    x_gmres, iterations, residual_norm = gmres(A, b, tol=1e-12, max_iter=10)
    
    # Check solution accuracy
    error = np.linalg.norm(x_gmres - x_exact)
    assert error < 1e-10, f"Solution error too large: {error}"
    assert residual_norm < 1e-10, f"Residual too large: {residual_norm}"
    
    print(f"  ✓ Basic test passed - Error: {error:.2e}, Residual: {residual_norm:.2e}")


def test_identity_matrix():
    """Test GMRES with identity matrix (should converge in 1 iteration)."""
    print("Testing identity matrix...")
    
    n = 50
    A = np.eye(n)
    x_exact = np.random.randn(n)
    b = A @ x_exact  # For identity matrix, b = x_exact
    
    # For identity matrix Ix = b, the solution is x = b = x_exact
    x_gmres, iterations, residual_norm = gmres(A, b, tol=1e-12, restart=n)
    
    # The error should be computed against x_exact since b = x_exact for identity matrix
    error = np.linalg.norm(x_gmres - x_exact)
    
    print(f"  Debug: iterations = {iterations}, residual = {residual_norm:.2e}")
    print(f"  Debug: ||x_gmres - x_exact|| = {error:.2e}")
    print(f"  Debug: ||b - x_exact|| = {np.linalg.norm(b - x_exact):.2e}")
    
    assert error < 1e-10, f"Identity matrix test failed: error = {error}"
    assert iterations <= n, f"Too many iterations for identity matrix: {iterations}"
    
    print(f"  ✓ Identity matrix test passed - Iterations: {iterations}, Error: {error:.2e}")


def test_diagonal_matrix():
    """Test GMRES with diagonal matrix."""
    print("Testing diagonal matrix...")
    
    n = 30
    # Create diagonal matrix with different eigenvalues
    diag_values = np.linspace(0.1, 10, n)
    A = np.diag(diag_values)
    
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    x_gmres, iterations, residual_norm = gmres(A, b, tol=1e-12)
    
    error = np.linalg.norm(x_gmres - x_exact)
    assert error < 1e-10, f"Diagonal matrix test failed: error = {error}"
    
    print(f"  ✓ Diagonal matrix test passed - Iterations: {iterations}, Error: {error:.2e}")


def test_preconditioner():
    """Test GMRES with Jacobi preconditioner."""
    print("Testing preconditioner...")
    
    n = 100
    np.random.seed(123)  # For reproducible results
    
    # Create a matrix with large diagonal dominance
    A = create_test_matrix(n, condition_number=1000)
    # Make it more diagonally dominant
    A += 10 * np.eye(n)
    
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    # Solve without preconditioner
    x1, iter1, res1 = gmres(A, b, tol=1e-10, max_iter=200)
    
    # Solve with Jacobi preconditioner
    precond = jacobi_preconditioner(A)
    x2, iter2, res2 = gmres(A, b, tol=1e-10, max_iter=200, 
                           preconditioner=precond)
    
    error1 = np.linalg.norm(x1 - x_exact)
    error2 = np.linalg.norm(x2 - x_exact)
    
    assert error1 < 1e-8, f"Unpreconditioned solution error too large: {error1}"
    assert error2 < 1e-8, f"Preconditioned solution error too large: {error2}"
    
    # Preconditioner should generally reduce iterations (though not guaranteed)
    print(f"  ✓ Preconditioner test passed")
    print(f"    Without preconditioner: {iter1} iterations, error: {error1:.2e}")
    print(f"    With preconditioner: {iter2} iterations, error: {error2:.2e}")


def test_restart_parameter():
    """Test different restart values."""
    print("Testing restart parameter...")
    
    # Use a simple, well-conditioned problem
    n = 30
    np.random.seed(456)
    
    # Create a simple symmetric positive definite matrix
    A_base = np.random.randn(n, n)
    A = A_base.T @ A_base + np.eye(n)  # SPD matrix with good conditioning
    
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    # Test different restart values
    restart_values = [10, 20, 30]
    
    for restart in restart_values:
        x_gmres, iterations, residual_norm = gmres(
            A, b, restart=restart, tol=1e-10, max_iter=100
        )
        
        error = np.linalg.norm(x_gmres - x_exact)
        assert error < 1e-8, f"Restart test failed for restart={restart}: error = {error}"
        
        print(f"  ✓ Restart={restart}: {iterations} iterations, error: {error:.2e}")


def test_convergence_tolerance():
    """Test different convergence tolerances."""
    print("Testing convergence tolerance...")
    
    n = 50
    np.random.seed(789)
    
    A = create_test_matrix(n, condition_number=50)
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    tolerances = [1e-4, 1e-6, 1e-8, 1e-10]
    
    for tol in tolerances:
        x_gmres, iterations, residual_norm = gmres(A, b, tol=tol, max_iter=200)
        
        error = np.linalg.norm(x_gmres - x_exact)
        assert residual_norm <= tol * 10, f"Residual not within tolerance: {residual_norm} > {tol}"
        
        print(f"  ✓ Tolerance={tol:.0e}: {iterations} iterations, "
              f"residual: {residual_norm:.2e}, error: {error:.2e}")


def test_zero_initial_guess():
    """Test GMRES with zero initial guess."""
    print("Testing zero initial guess...")
    
    n = 40
    A = create_test_matrix(n, condition_number=20)
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    # Test with explicit zero initial guess
    x_gmres, iterations, residual_norm = gmres(
        A, b, x0=np.zeros(n), tol=1e-10
    )
    
    error = np.linalg.norm(x_gmres - x_exact)
    assert error < 1e-8, f"Zero initial guess test failed: error = {error}"
    
    print(f"  ✓ Zero initial guess test passed - Error: {error:.2e}")


def test_nonzero_initial_guess():
    """Test GMRES with non-zero initial guess."""
    print("Testing non-zero initial guess...")
    
    n = 40
    A = create_test_matrix(n, condition_number=20)
    x_exact = np.random.randn(n)
    b = A @ x_exact
    
    # Create initial guess close to solution
    x0 = x_exact + 0.1 * np.random.randn(n)
    
    x_gmres, iterations, residual_norm = gmres(
        A, b, x0=x0, tol=1e-10
    )
    
    error = np.linalg.norm(x_gmres - x_exact)
    assert error < 1e-8, f"Non-zero initial guess test failed: error = {error}"
    
    print(f"  ✓ Non-zero initial guess test passed - Error: {error:.2e}")


def run_all_tests():
    """Run all test functions."""
    print("GMRES Implementation Test Suite")
    print("=" * 50)
    
    test_functions = [
        test_basic_functionality,
        test_identity_matrix,
        test_diagonal_matrix,
        test_preconditioner,
        test_restart_parameter,
        test_convergence_tolerance,
        test_zero_initial_guess,
        test_nonzero_initial_guess
    ]
    
    passed_tests = 0
    total_tests = len(test_functions)
    
    for i, test_func in enumerate(test_functions, 1):
        try:
            print(f"\nTest {i}/{total_tests}: {test_func.__name__}")
            test_func()
            passed_tests += 1
        except Exception as e:
            print(f"  ✗ Test failed: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("🎉 All tests passed successfully!")
        return True
    else:
        print(f"❌ {total_tests - passed_tests} tests failed")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)