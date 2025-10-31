/**
 * @file SpectralPoissonSolver.hpp
 * @brief High-performance spectral methods for 2D Poisson equation in C++
 *
 * This header provides a comprehensive C++ implementation of spectral methods
 * for solving the 2D Poisson equation with homogeneous Dirichlet boundary conditions.
 *
 * Features:
 * - Chebyshev pseudospectral collocation method
 * - Sine series spectral method
 * - Matrix caching for performance optimization
 * - Comprehensive error handling and validation
 * - Memory usage estimation
 * - Performance statistics tracking
 *
 * Requirements:
 * - Eigen3 library for linear algebra operations
 * - C++17 or later
 *
 * @author Numerical Methods Analysis Team
 * @date October 31, 2025
 */

#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <iostream>
#include <cmath>
#include <numbers>
#include <optional>

namespace SpectralMethods
{

    /**
     * @brief Exception class for spectral method specific errors
     */
    class SpectralException : public std::runtime_error
    {
    public:
        explicit SpectralException(const std::string &message)
            : std::runtime_error("SpectralException: " + message) {}
    };

    /**
     * @brief Type aliases for cleaner code
     */
    using Matrix = Eigen::MatrixXd;
    using Vector = Eigen::VectorXd;
    using SourceFunction = std::function<Matrix(const Matrix &, const Matrix &)>;

    /**
     * @brief Statistics structure for performance tracking
     */
    struct PerformanceStats
    {
        std::string method;
        int matrices_computed = 0;
        int cache_hits = 0;
        double total_setup_time = 0.0;
        double cache_hit_rate = 0.0;
        bool cache_enabled = false;
        std::optional<int> last_grid_size;
    };

    /**
     * @brief Memory usage estimation structure
     */
    struct MemoryEstimate
    {
        std::string grid_size;
        size_t matrix_bytes;
        size_t total_bytes;
        std::string matrix_size_human;
        std::string total_size_human;
        std::string method;
    };

    /**
     * @brief High-performance spectral methods solver for 2D Poisson equation
     *
     * This class implements two spectral approaches optimized for numerical efficiency:
     * 1. Sine series spectral method (diagonal system) - O(N²) complexity
     * 2. Chebyshev pseudospectral collocation method (dense system) - O(N⁴) complexity
     *
     * Mathematical Foundation:
     * The 2D Poisson equation -∇²u = f(x,y) on [0,1]² with u=0 on ∂Ω
     * is discretized using either:
     * - Chebyshev polynomials: exponential convergence for smooth solutions
     * - Sine series: diagonal systems with known eigenvalues
     *
     * Performance Notes:
     * - Chebyshev method: Dense matrices, O(N⁴) storage, spectral accuracy
     * - Sine series method: Diagonal matrices, O(N²) storage, limited to separable problems
     */
    class SpectralPoissonSolver
    {
    public:
        /**
         * @brief Supported spectral methods
         */
        enum class Method
        {
            CHEBYSHEV, ///< Chebyshev pseudospectral collocation
            SINE       ///< Sine series expansion
        };

        /**
         * @brief System solution structure
         */
        struct SystemSolution
        {
            Matrix A; ///< System matrix
            Vector b; ///< Right-hand side vector
            Matrix X; ///< X coordinate mesh
            Matrix Y; ///< Y coordinate mesh
        };

        /**
         * @brief Differentiation matrix result structure
         */
        struct DifferentiationResult
        {
            Matrix D2_interior; ///< Second derivative matrix (interior points only)
            Vector x_interior;  ///< Interior collocation points
        };

    private:
        // Class constants
        static constexpr double DEFAULT_TOLERANCE = 1e-12;
        static constexpr int MAX_GRID_SIZE = 128;

        // Member variables
        Method method_;
        bool cache_matrices_;
        bool validate_inputs_;

        // Performance optimization: matrix cache
        mutable std::unordered_map<std::string, DifferentiationResult> differentiation_cache_;
        mutable std::optional<int> last_grid_size_;

        // Statistics tracking
        mutable PerformanceStats stats_;

        // Helper methods
        std::string bytes_to_human(size_t bytes) const;
        std::string method_to_string(Method method) const;
        void validate_grid_size(int N) const;
        void validate_source_function(const SourceFunction &source_func) const;
        Matrix compute_dst_2d(const Matrix &input) const;
        Matrix compute_idst_2d(const Matrix &input) const;

    public:
        /**
         * @brief Constructor for SpectralPoissonSolver
         *
         * @param method Spectral method type (CHEBYSHEV or SINE)
         * @param cache_matrices Whether to cache differentiation matrices for reuse
         * @param validate_inputs Whether to perform input validation
         *
         * @throws SpectralException if parameters are invalid
         */
        explicit SpectralPoissonSolver(
            Method method = Method::CHEBYSHEV,
            bool cache_matrices = true,
            bool validate_inputs = true);

        /**
         * @brief Destructor
         */
        ~SpectralPoissonSolver() = default;

        // Copy and move constructors/assignment operators
        SpectralPoissonSolver(const SpectralPoissonSolver &) = default;
        SpectralPoissonSolver &operator=(const SpectralPoissonSolver &) = default;
        SpectralPoissonSolver(SpectralPoissonSolver &&) = default;
        SpectralPoissonSolver &operator=(SpectralPoissonSolver &&) = default;

        /**
         * @brief Compute optimized Chebyshev differentiation matrix for second derivative
         *
         * This implementation uses vectorized operations and caching for optimal performance.
         * The algorithm constructs the differentiation matrix using Chebyshev-Gauss-Lobatto
         * points and applies homogeneous Dirichlet boundary conditions.
         *
         * @param N Number of interior points (total N+2 including boundaries)
         * @return DifferentiationResult containing D2_interior and x_interior
         *
         * @throws SpectralException if N is invalid or computation fails
         */
        DifferentiationResult chebyshev_differentiation_matrix(int N) const;

        /**
         * @brief Set up optimized 2D Chebyshev pseudospectral system for Poisson equation
         *
         * Constructs the discrete 2D Laplacian operator using tensor products of 1D
         * differentiation matrices. Uses memory-efficient operations and validates
         * numerical stability throughout the process.
         *
         * @param N Number of interior points in each direction (total unknowns = N²)
         * @param source_func Source function f(x,y) -> Matrix
         * @return SystemSolution containing A, b, X, Y
         *
         * @throws SpectralException if setup fails
         */
        SystemSolution setup_2d_chebyshev_system(int N, const SourceFunction &source_func) const;

        /**
         * @brief Set up optimized 2D sine series spectral system for Poisson equation
         *
         * Creates a diagonal system using discrete sine transform (DST). This method
         * is highly efficient for separable problems and provides exact solutions
         * for compatible source functions.
         *
         * @param N Number of interior points in each direction
         * @param source_func Source function f(x,y) -> Matrix
         * @return SystemSolution containing A, b, X, Y
         *
         * @throws SpectralException if setup fails
         */
        SystemSolution setup_2d_sine_series_system(int N, const SourceFunction &source_func) const;

        /**
         * @brief Get performance statistics for the solver
         *
         * @return PerformanceStats structure with current statistics
         */
        PerformanceStats get_performance_stats() const;

        /**
         * @brief Clear the differentiation matrix cache to free memory
         */
        void clear_cache();

        /**
         * @brief Estimate memory usage for different grid sizes
         *
         * @param N Grid size to estimate
         * @return MemoryEstimate structure with usage information
         */
        MemoryEstimate estimate_memory_usage(int N) const;

        /**
         * @brief Get the current method being used
         *
         * @return Current Method enum value
         */
        Method get_method() const { return method_; }

        /**
         * @brief Check if caching is enabled
         *
         * @return true if caching is enabled
         */
        bool is_cache_enabled() const { return cache_matrices_; }

        /**
         * @brief Check if input validation is enabled
         *
         * @return true if validation is enabled
         */
        bool is_validation_enabled() const { return validate_inputs_; }
    };

    /**
     * @brief Factory function to create test problems for spectral method analysis
     *
     * @return Vector of test problem structures
     */
    struct TestProblem
    {
        std::string name;
        SourceFunction source_func;
        std::optional<std::function<Matrix(const Matrix &, const Matrix &)>> exact_func;
        std::string description;
    };

    std::vector<TestProblem> create_spectral_test_problems();

    /**
     * @brief Utility function to solve linear system using Eigen
     *
     * @param A System matrix
     * @param b Right-hand side vector
     * @return Solution vector
     */
    Vector solve_linear_system(const Matrix &A, const Vector &b);

    /**
     * @brief Utility function to compute 2D meshgrid
     *
     * @param x 1D vector for x coordinates
     * @param y 1D vector for y coordinates
     * @return pair of X and Y coordinate matrices
     */
    std::pair<Matrix, Matrix> meshgrid(const Vector &x, const Vector &y);

    /**
     * @brief Stream operator for Method enum
     */
    std::ostream &operator<<(std::ostream &os, SpectralPoissonSolver::Method method);

} // namespace SpectralMethods