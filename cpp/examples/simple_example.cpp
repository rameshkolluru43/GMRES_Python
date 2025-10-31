/**
 * @file simple_example.cpp
 * @brief Simple example demonstrating basic usage of SpectralPoissonSolver
 *
 * This example shows how to solve a simple 2D Poisson equation
 * using the Chebyshev pseudospectral method.
 */

#include "SpectralPoissonSolver.hpp"
#include <iostream>
#include <iomanip>

using namespace SpectralMethods;

int main()
{
    std::cout << "Simple SpectralPoissonSolver Example" << std::endl;
    std::cout << "====================================" << std::endl;

    try
    {
        // Create solver using Chebyshev method with caching enabled
        SpectralPoissonSolver solver(
            SpectralPoissonSolver::Method::CHEBYSHEV,
            true, // enable caching
            true  // enable input validation
        );

        std::cout << "Created solver with method: " << solver.get_method() << std::endl;

        // Define the source function f(x,y) for the Poisson equation -∇²u = f
        // This example uses f(x,y) = 2π²sin(πx)sin(πy), which has the exact solution u(x,y) = sin(πx)sin(πy)
        auto source_function = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            const double pi = std::numbers::pi;
            return 2.0 * pi * pi * (x.array() * pi).sin() * (y.array() * pi).sin();
        };

        // Define the exact solution for error computation
        auto exact_solution = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            const double pi = std::numbers::pi;
            return (x.array() * pi).sin() * (y.array() * pi).sin();
        };

        // Set up the system for different grid sizes
        std::vector<int> grid_sizes = {8, 12, 16};

        std::cout << "\nSolving for different grid sizes:" << std::endl;
        std::cout << std::setw(12) << "Grid Size"
                  << std::setw(15) << "Matrix Size"
                  << std::setw(15) << "Condition #"
                  << std::setw(15) << "Solution Error"
                  << std::setw(12) << "Time (s)" << std::endl;
        std::cout << std::string(70, '-') << std::endl;

        for (int N : grid_sizes)
        {
            auto start_time = std::chrono::high_resolution_clock::now();

            // Set up the system
            auto system = solver.setup_2d_chebyshev_system(N, source_function);

            // Solve the linear system
            Vector solution_vec = solve_linear_system(system.A, system.b);

            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration<double>(end_time - start_time);

            // Compute exact solution for error calculation
            Matrix exact_vals = exact_solution(system.X, system.Y);
            Vector exact_vec = Eigen::Map<const Vector>(exact_vals.data(), exact_vals.size());

            // Compute solution error
            double error = (solution_vec - exact_vec).norm();

            // Compute condition number
            Eigen::JacobiSVD<Matrix> svd(system.A);
            double cond_num = svd.singularValues()(0) / svd.singularValues()(svd.singularValues().size() - 1);

            // Display results
            std::cout << std::setw(12) << (std::to_string(N) + "×" + std::to_string(N))
                      << std::setw(15) << (std::to_string(system.A.rows()) + "×" + std::to_string(system.A.cols()))
                      << std::setw(15) << std::scientific << std::setprecision(2) << cond_num
                      << std::setw(15) << std::scientific << std::setprecision(2) << error
                      << std::setw(12) << std::fixed << std::setprecision(4) << duration.count()
                      << std::endl;
        }

        // Display performance statistics
        auto stats = solver.get_performance_stats();
        std::cout << "\nPerformance Statistics:" << std::endl;
        std::cout << "  Total matrices computed: " << stats.matrices_computed << std::endl;
        std::cout << "  Cache hits: " << stats.cache_hits << std::endl;
        std::cout << "  Cache hit rate: " << std::fixed << std::setprecision(1)
                  << (stats.cache_hit_rate * 100) << "%" << std::endl;
        std::cout << "  Total setup time: " << stats.total_setup_time << "s" << std::endl;

        // Memory usage estimation
        auto mem_32 = solver.estimate_memory_usage(32);
        std::cout << "\nMemory Usage Estimate:" << std::endl;
        std::cout << "  32×32 grid would require: " << mem_32.total_size_human << std::endl;

        // Demonstrate sine series method for comparison
        std::cout << "\nComparing with Sine Series method:" << std::endl;
        SpectralPoissonSolver sine_solver(SpectralPoissonSolver::Method::SINE);

        int N = 16;
        auto sine_system = sine_solver.setup_2d_sine_series_system(N, source_function);
        Vector sine_solution = solve_linear_system(sine_system.A, sine_system.b);

        // Compute error for sine method
        Matrix sine_exact = exact_solution(sine_system.X, sine_system.Y);
        Vector sine_exact_vec = Eigen::Map<const Vector>(sine_exact.data(), sine_exact.size());
        double sine_error = (sine_solution - sine_exact_vec).norm();

        std::cout << "  Sine series error (16×16): " << std::scientific << sine_error << std::endl;

        auto sine_mem = sine_solver.estimate_memory_usage(32);
        std::cout << "  Sine method memory (32×32): " << sine_mem.total_size_human << std::endl;

        std::cout << "\nExample completed successfully!" << std::endl;
    }
    catch (const SpectralException &e)
    {
        std::cerr << "SpectralException: " << e.what() << std::endl;
        return 1;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}