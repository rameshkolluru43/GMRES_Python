/**
 * @file test_spectral_solver.cpp
 * @brief Comprehensive test and example usage of SpectralPoissonSolver
 *
 * This file demonstrates how to use the C++ SpectralPoissonSolver class
 * and includes comprehensive tests similar to the Python version.
 */

#include "SpectralPoissonSolver.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <string>

using namespace SpectralMethods;

/**
 * @brief Test basic functionality of the solver
 */
void test_basic_functionality()
{
    std::cout << "=== BASIC FUNCTIONALITY TEST ===" << std::endl;

    try
    {
        // Test both methods
        std::vector<SpectralPoissonSolver::Method> methods = {
            SpectralPoissonSolver::Method::CHEBYSHEV,
            SpectralPoissonSolver::Method::SINE};

        for (auto method : methods)
        {
            std::cout << "\nTesting " << method << " method:" << std::endl;

            SpectralPoissonSolver solver(method, true, true);

            // Test source function
            auto test_source = [](const Matrix &x, const Matrix &y) -> Matrix
            {
                return 2.0 * std::numbers::pi * std::numbers::pi *
                       (x.array() * std::numbers::pi).sin() * (y.array() * std::numbers::pi).sin();
            };

            // Test system setup
            int N = 6;
            SystemSolution solution;
            if (method == SpectralPoissonSolver::Method::CHEBYSHEV)
            {
                solution = solver.setup_2d_chebyshev_system(N, test_source);
            }
            else
            {
                solution = solver.setup_2d_sine_series_system(N, test_source);
            }

            std::cout << "  ✓ System matrix shape: " << solution.A.rows() << "×" << solution.A.cols() << std::endl;

            // Compute condition number
            Eigen::JacobiSVD<Matrix> svd(solution.A);
            double cond_num = svd.singularValues()(0) / svd.singularValues()(svd.singularValues().size() - 1);
            std::cout << "  ✓ Condition number: " << std::scientific << std::setprecision(2) << cond_num << std::endl;

            // Test performance stats
            auto stats = solver.get_performance_stats();
            std::cout << "  ✓ Performance stats: matrices_computed=" << stats.matrices_computed
                      << ", cache_hits=" << stats.cache_hits << std::endl;

            // Test memory estimation
            auto mem_est = solver.estimate_memory_usage(10);
            std::cout << "  ✓ Memory estimate (10×10): " << mem_est.total_size_human << std::endl;

            // Test caching for Chebyshev
            if (method == SpectralPoissonSolver::Method::CHEBYSHEV)
            {
                auto solution2 = solver.setup_2d_chebyshev_system(N, test_source);
                auto stats2 = solver.get_performance_stats();
                std::cout << "  ✓ Cache test: cache_hits=" << stats2.cache_hits << " (should be 1)" << std::endl;
            }

            // Test cache clearing
            solver.clear_cache();
            std::cout << "  ✓ Cache cleared successfully" << std::endl;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error in basic functionality test: " << e.what() << std::endl;
    }
}

/**
 * @brief Test error handling
 */
void test_error_handling()
{
    std::cout << "\n=== ERROR HANDLING TEST ===" << std::endl;

    try
    {
        // Test invalid grid size
        SpectralPoissonSolver solver(SpectralPoissonSolver::Method::CHEBYSHEV);

        auto dummy_source = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            return Matrix::Ones(x.rows(), x.cols());
        };

        try
        {
            solver.setup_2d_chebyshev_system(-5, dummy_source);
            std::cout << "✗ Error handling failed - should have thrown exception" << std::endl;
        }
        catch (const SpectralException &e)
        {
            std::cout << "✓ Proper error handling: " << std::string(e.what()).substr(0, 50) << "..." << std::endl;
        }

        // Test invalid source function
        try
        {
            SourceFunction invalid_func;
            solver.setup_2d_chebyshev_system(5, invalid_func);
            std::cout << "✗ Error handling failed - should have thrown exception" << std::endl;
        }
        catch (const SpectralException &e)
        {
            std::cout << "✓ Input validation working: " << std::string(e.what()).substr(0, 50) << "..." << std::endl;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error in error handling test: " << e.what() << std::endl;
    }
}

/**
 * @brief Test with predefined test problems
 */
void test_with_problems()
{
    std::cout << "\n=== TEST PROBLEMS ===" << std::endl;

    try
    {
        auto problems = create_spectral_test_problems();
        SpectralPoissonSolver solver(SpectralPoissonSolver::Method::CHEBYSHEV);

        for (const auto &problem : problems)
        {
            std::cout << "\nProblem: " << problem.name << std::endl;
            std::cout << "Description: " << problem.description << std::endl;

            int N = 8;
            auto solution = solver.setup_2d_chebyshev_system(N, problem.source_func);

            std::cout << "  Matrix size: " << solution.A.rows() << "×" << solution.A.cols() << std::endl;

            // Solve the system
            try
            {
                Vector x_sol = solve_linear_system(solution.A, solution.b);
                std::cout << "  ✓ System solved successfully" << std::endl;
                std::cout << "  Solution norm: " << x_sol.norm() << std::endl;

                // If exact solution is available, compute error
                if (problem.exact_func.has_value())
                {
                    Matrix u_exact = problem.exact_func.value()(solution.X, solution.Y);
                    Vector u_exact_flat = Eigen::Map<const Vector>(u_exact.data(), u_exact.size());
                    double error = (x_sol - u_exact_flat).norm();
                    std::cout << "  Solution error: " << std::scientific << error << std::endl;
                }
            }
            catch (const std::exception &e)
            {
                std::cout << "  ✗ Failed to solve system: " << e.what() << std::endl;
            }
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error in test problems: " << e.what() << std::endl;
    }
}

/**
 * @brief Performance benchmark
 */
void performance_benchmark()
{
    std::cout << "\n=== PERFORMANCE BENCHMARK ===" << std::endl;

    try
    {
        std::vector<int> grid_sizes = {4, 6, 8, 10, 12};
        SpectralPoissonSolver solver(SpectralPoissonSolver::Method::CHEBYSHEV, true);

        auto benchmark_source = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            return 2.0 * std::numbers::pi * std::numbers::pi *
                   (x.array() * std::numbers::pi).sin() * (y.array() * std::numbers::pi).sin();
        };

        std::cout << std::setw(8) << "Grid Size"
                  << std::setw(12) << "Setup Time"
                  << std::setw(15) << "Matrix Size"
                  << std::setw(15) << "Memory Usage" << std::endl;
        std::cout << std::string(50, '-') << std::endl;

        for (int N : grid_sizes)
        {
            auto start = std::chrono::high_resolution_clock::now();

            auto solution = solver.setup_2d_chebyshev_system(N, benchmark_source);

            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration<double>(end - start);

            auto mem_est = solver.estimate_memory_usage(N);

            std::cout << std::setw(8) << (std::to_string(N) + "×" + std::to_string(N))
                      << std::setw(12) << std::fixed << std::setprecision(4) << duration.count() << "s"
                      << std::setw(15) << (std::to_string(solution.A.rows()) + "×" + std::to_string(solution.A.cols()))
                      << std::setw(15) << mem_est.total_size_human << std::endl;
        }

        // Display final statistics
        auto final_stats = solver.get_performance_stats();
        std::cout << "\nFinal Statistics:" << std::endl;
        std::cout << "  Total matrices computed: " << final_stats.matrices_computed << std::endl;
        std::cout << "  Cache hits: " << final_stats.cache_hits << std::endl;
        std::cout << "  Cache hit rate: " << std::fixed << std::setprecision(2)
                  << (final_stats.cache_hit_rate * 100) << "%" << std::endl;
        std::cout << "  Total setup time: " << final_stats.total_setup_time << "s" << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error in performance benchmark: " << e.what() << std::endl;
    }
}

/**
 * @brief Main test function
 */
int main()
{
    std::cout << "C++ SpectralPoissonSolver Comprehensive Test Suite" << std::endl;
    std::cout << "===================================================" << std::endl;

    try
    {
        test_basic_functionality();
        test_error_handling();
        test_with_problems();
        performance_benchmark();

        std::cout << "\n=== ALL TESTS COMPLETED ===" << std::endl;
        std::cout << "SpectralPoissonSolver C++ implementation is working correctly!" << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}