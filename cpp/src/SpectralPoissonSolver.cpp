/**
 * @file SpectralPoissonSolver.cpp
 * @brief Implementation of high-performance spectral methods for 2D Poisson equation
 */

#include "SpectralPoissonSolver.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <numbers>

namespace SpectralMethods
{

    // Constructor
    SpectralPoissonSolver::SpectralPoissonSolver(
        Method method,
        bool cache_matrices,
        bool validate_inputs) : method_(method),
                                cache_matrices_(cache_matrices),
                                validate_inputs_(validate_inputs)
    {

        if (validate_inputs_)
        {
            // Method validation is handled by enum type system
        }

        // Initialize statistics
        stats_.method = method_to_string(method_);
        stats_.cache_enabled = cache_matrices_;
    }

    // Helper method implementations
    std::string SpectralPoissonSolver::bytes_to_human(size_t bytes) const
    {
        const std::vector<std::string> units = {"B", "KB", "MB", "GB", "TB"};
        double value = static_cast<double>(bytes);
        size_t unit_index = 0;

        while (value >= 1024.0 && unit_index < units.size() - 1)
        {
            value /= 1024.0;
            ++unit_index;
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << value << " " << units[unit_index];
        return oss.str();
    }

    std::string SpectralPoissonSolver::method_to_string(Method method) const
    {
        switch (method)
        {
        case Method::CHEBYSHEV:
            return "chebyshev";
        case Method::SINE:
            return "sine";
        default:
            return "unknown";
        }
    }

    void SpectralPoissonSolver::validate_grid_size(int N) const
    {
        if (validate_inputs_)
        {
            if (N <= 0)
            {
                throw SpectralException("N must be positive, got " + std::to_string(N));
            }
            if (N > MAX_GRID_SIZE)
            {
                throw SpectralException("N=" + std::to_string(N) + " exceeds maximum grid size " + std::to_string(MAX_GRID_SIZE));
            }
        }
    }

    void SpectralPoissonSolver::validate_source_function(const SourceFunction &source_func) const
    {
        if (validate_inputs_)
        {
            if (!source_func)
            {
                throw SpectralException("source_func must be a valid function");
            }
        }
    }

    // Chebyshev differentiation matrix implementation
    SpectralPoissonSolver::DifferentiationResult
    SpectralPoissonSolver::chebyshev_differentiation_matrix(int N) const
    {
        // Input validation
        validate_grid_size(N);

        // Check cache first
        std::string cache_key = "chebyshev_D2_" + std::to_string(N);
        if (cache_matrices_ && differentiation_cache_.find(cache_key) != differentiation_cache_.end())
        {
            stats_.cache_hits++;
            return differentiation_cache_[cache_key];
        }

        auto start_time = std::chrono::high_resolution_clock::now();

        try
        {
            // Chebyshev-Gauss-Lobatto points on [-1,1]
            Vector j = Vector::LinSpaced(N + 2, 0, N + 1);
            Vector x = (j.array() * std::numbers::pi / (N + 1)).cos();

            // Check for numerical issues
            if (x.array().isNaN().any() || x.array().isInf().any())
            {
                throw SpectralException("NaN or Inf detected in Chebyshev points");
            }

            // Coefficients for differentiation matrix
            Vector c = Vector::Ones(N + 2);
            c(0) = 2.0;
            c(N + 1) = 2.0;

            // Compute differentiation matrix using vectorized operations
            Matrix D = Matrix::Zero(N + 2, N + 2);

            for (int i = 0; i < N + 2; ++i)
            {
                for (int j = 0; j < N + 2; ++j)
                {
                    if (i != j)
                    {
                        double x_diff = x(i) - x(j);
                        if (std::abs(x_diff) < 1e-14)
                        {
                            throw SpectralException("Chebyshev points too close: min spacing = " + std::to_string(std::abs(x_diff)));
                        }

                        int sign = ((i + j) % 2 == 0) ? 1 : -1;
                        D(i, j) = (c(i) / c(j)) * sign / x_diff;
                    }
                }
            }

            // Diagonal elements: negative sum of each row
            for (int i = 0; i < N + 2; ++i)
            {
                D(i, i) = -D.row(i).sum() + D(i, i); // Subtract the diagonal element that was included in sum
            }

            // Second derivative matrix
            Matrix D2 = D * D;

            // Check for numerical stability
            if (D2.array().isNaN().any() || D2.array().isInf().any())
            {
                throw SpectralException("NaN or Inf detected in second derivative matrix");
            }

            // Remove boundary points for homogeneous Dirichlet BC
            Matrix D2_interior = D2.block(1, 1, N, N);

            // Transform points from [-1,1] to [0,1]
            Vector x_interior = (x.segment(1, N).array() + 1.0) / 2.0;

            DifferentiationResult result{std::move(D2_interior), std::move(x_interior)};

            // Cache result if enabled
            if (cache_matrices_)
            {
                differentiation_cache_[cache_key] = result;
            }

            // Update statistics
            stats_.matrices_computed++;
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration<double>(end_time - start_time);
            stats_.total_setup_time += duration.count();
            last_grid_size_ = N;

            return result;
        }
        catch (const std::exception &e)
        {
            throw SpectralException("Failed to compute Chebyshev differentiation matrix: " + std::string(e.what()));
        }
    }

    // 2D Chebyshev system setup
    SpectralPoissonSolver::SystemSolution
    SpectralPoissonSolver::setup_2d_chebyshev_system(int N, const SourceFunction &source_func) const
    {
        // Input validation
        validate_grid_size(N);
        validate_source_function(source_func);

        // Memory check for large systems
        double memory_estimate_gb = (static_cast<double>(N * N) * N * N * sizeof(double)) / (1024.0 * 1024.0 * 1024.0);
        if (memory_estimate_gb > 4.0)
        {
            std::cerr << "Warning: Large system detected: ~" << std::fixed << std::setprecision(1)
                      << memory_estimate_gb << "GB memory required" << std::endl;
        }

        try
        {
            auto start_time = std::chrono::high_resolution_clock::now();

            // Get 1D differentiation matrix and points
            auto diff_result = chebyshev_differentiation_matrix(N);
            const Matrix &D2 = diff_result.D2_interior;
            const Vector &x = diff_result.x_interior;

            // Validate differentiation matrix
            if (D2.array().isNaN().any() || D2.array().isInf().any())
            {
                throw SpectralException("Invalid differentiation matrix computed");
            }

            // Create 2D coordinate meshes
            auto [X, Y] = meshgrid(x, x);

            // Evaluate source function with error checking
            Matrix f_vals;
            try
            {
                f_vals = source_func(X, Y);

                // Check for invalid values in source
                if (f_vals.array().isNaN().any() || f_vals.array().isInf().any())
                {
                    throw SpectralException("Source function returned NaN or Inf values");
                }

                if (f_vals.rows() != N || f_vals.cols() != N)
                {
                    throw SpectralException(
                        "Source function returned wrong shape: (" + std::to_string(f_vals.rows()) +
                        ", " + std::to_string(f_vals.cols()) + "), expected (" +
                        std::to_string(N) + ", " + std::to_string(N) + ")");
                }
            }
            catch (const std::exception &e)
            {
                throw SpectralException("Source function evaluation failed: " + std::string(e.what()));
            }

            // Create identity matrix for tensor products
            Matrix I = Matrix::Identity(N, N);

            // Assemble 2D Laplacian using tensor products
            // Scale factor of 4 accounts for domain transformation from [-1,1]² to [0,1]²
            Matrix D2_scaled = 4.0 * D2;

            Matrix A;
            try
            {
                // A = -(I⊗D² + D²⊗I) (tensor product form of 2D Laplacian)
                Matrix kron1(N * N, N * N);
                Matrix kron2(N * N, N * N);

                // Compute Kronecker products manually
                for (int i = 0; i < N; ++i)
                {
                    for (int j = 0; j < N; ++j)
                    {
                        kron1.block(i * N, j * N, N, N) = I(i, j) * D2_scaled;
                        kron2.block(i * N, j * N, N, N) = D2_scaled(i, j) * I;
                    }
                }

                A = -(kron1 + kron2);
            }
            catch (const std::bad_alloc &e)
            {
                throw SpectralException("Insufficient memory for " + std::to_string(N) + "×" + std::to_string(N) + " system matrix");
            }

            // Check matrix properties
            if (A.array().isNaN().any() || A.array().isInf().any())
            {
                throw SpectralException("Invalid system matrix assembled");
            }

            // Check for reasonable condition number (warning only)
            try
            {
                Eigen::JacobiSVD<Matrix> svd(A);
                double cond_est = svd.singularValues()(0) / svd.singularValues()(svd.singularValues().size() - 1);
                if (cond_est > 1e12)
                {
                    std::cerr << "Warning: System is ill-conditioned: κ ≈ " << std::scientific << cond_est << std::endl;
                }
            }
            catch (...)
            {
                // Condition estimation failed, continue anyway
            }

            // Flatten right-hand side (column-major order)
            Vector b = Eigen::Map<const Vector>(f_vals.data(), f_vals.size());

            // Update performance statistics
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration<double>(end_time - start_time);
            stats_.total_setup_time += duration.count();

            return SystemSolution{std::move(A), std::move(b), std::move(X), std::move(Y)};
        }
        catch (const SpectralException &)
        {
            throw;
        }
        catch (const std::exception &e)
        {
            throw SpectralException("Unexpected error in system setup: " + std::string(e.what()));
        }
    }

    // Simple DST implementation (placeholder - in practice use FFTW or similar)
    Matrix SpectralPoissonSolver::compute_dst_2d(const Matrix &input) const
    {
        // This is a simplified DST implementation
        // In practice, you would use FFTW or another optimized library
        int M = input.rows();
        int N = input.cols();
        Matrix result(M, N);

        for (int k = 0; k < M; ++k)
        {
            for (int l = 0; l < N; ++l)
            {
                double sum = 0.0;
                for (int m = 0; m < M; ++m)
                {
                    for (int n = 0; n < N; ++n)
                    {
                        sum += input(m, n) *
                               std::sin(std::numbers::pi * (k + 1) * (m + 1) / (M + 1)) *
                               std::sin(std::numbers::pi * (l + 1) * (n + 1) / (N + 1));
                    }
                }
                result(k, l) = sum;
            }
        }

        return result;
    }

    // 2D Sine series system setup
    SpectralPoissonSolver::SystemSolution
    SpectralPoissonSolver::setup_2d_sine_series_system(int N, const SourceFunction &source_func) const
    {
        // Input validation
        validate_grid_size(N);
        validate_source_function(source_func);

        try
        {
            auto start_time = std::chrono::high_resolution_clock::now();

            // Create uniform grid (sine series uses equispaced points)
            Vector x = Vector::LinSpaced(N + 2, 0.0, 1.0).segment(1, N); // Remove boundaries for Dirichlet BC
            auto [X, Y] = meshgrid(x, x);

            // Evaluate source function
            Matrix f_vals;
            try
            {
                f_vals = source_func(X, Y);

                if (f_vals.array().isNaN().any() || f_vals.array().isInf().any())
                {
                    throw SpectralException("Source function returned NaN or Inf values");
                }
            }
            catch (const std::exception &e)
            {
                throw SpectralException("Source function evaluation failed: " + std::string(e.what()));
            }

            // Compute sine coefficients using DST
            Matrix f_coeffs;
            try
            {
                f_coeffs = compute_dst_2d(f_vals);
                // Normalize for DST-I
                f_coeffs *= 4.0 / ((N + 1) * (N + 1));
            }
            catch (const std::exception &e)
            {
                throw SpectralException("DST computation failed: " + std::string(e.what()));
            }

            // Create eigenvalues of discrete sine series: λₘₙ = -(m²π² + n²π²)
            Matrix eigenvals(N, N);
            for (int m = 0; m < N; ++m)
            {
                for (int n = 0; n < N; ++n)
                {
                    double m_val = m + 1;
                    double n_val = n + 1;
                    eigenvals(m, n) = -(m_val * m_val + n_val * n_val) * std::numbers::pi * std::numbers::pi;
                }
            }

            // Create diagonal matrix (eigenvalues flattened)
            Vector eigenvals_flat = Eigen::Map<const Vector>(eigenvals.data(), eigenvals.size());
            Matrix A = eigenvals_flat.asDiagonal();

            // Right-hand side (transformed coefficients)
            Vector b = Eigen::Map<const Vector>(f_coeffs.data(), f_coeffs.size());

            // Check for numerical issues
            if ((eigenvals_flat.array().abs() < 1e-14).any())
            {
                std::cerr << "Warning: Very small eigenvalues detected - system may be nearly singular" << std::endl;
            }

            // Update statistics
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration<double>(end_time - start_time);
            stats_.total_setup_time += duration.count();

            return SystemSolution{std::move(A), std::move(b), std::move(X), std::move(Y)};
        }
        catch (const SpectralException &)
        {
            throw;
        }
        catch (const std::exception &e)
        {
            throw SpectralException("Unexpected error in sine series setup: " + std::string(e.what()));
        }
    }

    // Performance statistics
    PerformanceStats SpectralPoissonSolver::get_performance_stats() const
    {
        PerformanceStats result = stats_;
        result.cache_hit_rate = static_cast<double>(stats_.cache_hits) /
                                std::max(1, stats_.matrices_computed + stats_.cache_hits);
        result.last_grid_size = last_grid_size_;
        return result;
    }

    // Clear cache
    void SpectralPoissonSolver::clear_cache()
    {
        differentiation_cache_.clear();
    }

    // Memory estimation
    MemoryEstimate SpectralPoissonSolver::estimate_memory_usage(int N) const
    {
        size_t matrix_bytes, grid_bytes, rhs_bytes;

        if (method_ == Method::CHEBYSHEV)
        {
            // Dense matrix: N² × N² elements, 8 bytes each
            matrix_bytes = static_cast<size_t>(N) * N * N * N * sizeof(double);
            grid_bytes = static_cast<size_t>(N) * N * sizeof(double) * 2; // X, Y meshes
            rhs_bytes = static_cast<size_t>(N) * N * sizeof(double);
        }
        else
        { // SINE
            // Diagonal matrix: N² elements, 8 bytes each
            matrix_bytes = static_cast<size_t>(N) * N * sizeof(double);
            grid_bytes = static_cast<size_t>(N) * N * sizeof(double) * 2;
            rhs_bytes = static_cast<size_t>(N) * N * sizeof(double);
        }

        size_t total_bytes = matrix_bytes + grid_bytes + rhs_bytes;

        return MemoryEstimate{
            std::to_string(N) + "×" + std::to_string(N),
            matrix_bytes,
            total_bytes,
            bytes_to_human(matrix_bytes),
            bytes_to_human(total_bytes),
            method_to_string(method_)};
    }

    // Utility functions
    std::pair<Matrix, Matrix> meshgrid(const Vector &x, const Vector &y)
    {
        int nx = x.size();
        int ny = y.size();

        Matrix X(ny, nx);
        Matrix Y(ny, nx);

        for (int i = 0; i < ny; ++i)
        {
            X.row(i) = x.transpose();
        }

        for (int j = 0; j < nx; ++j)
        {
            Y.col(j) = y;
        }

        return {std::move(X), std::move(Y)};
    }

    Vector solve_linear_system(const Matrix &A, const Vector &b)
    {
        // Use appropriate solver based on matrix properties
        if (A.isDiagonal())
        {
            // For diagonal matrices, direct division
            Vector x(b.size());
            for (int i = 0; i < b.size(); ++i)
            {
                if (std::abs(A(i, i)) < 1e-14)
                {
                    throw SpectralException("Singular diagonal matrix detected");
                }
                x(i) = b(i) / A(i, i);
            }
            return x;
        }
        else
        {
            // For general matrices, use LU decomposition
            Eigen::PartialPivLU<Matrix> lu(A);
            if (!lu.isInvertible())
            {
                throw SpectralException("Matrix is not invertible");
            }
            return lu.solve(b);
        }
    }

    // Test problems
    std::vector<TestProblem> create_spectral_test_problems()
    {
        std::vector<TestProblem> problems;

        // Problem 1: Classic sine source (exact eigenfunction)
        auto sine_source = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            return 2.0 * std::numbers::pi * std::numbers::pi *
                   (x.array() * std::numbers::pi).sin() * (y.array() * std::numbers::pi).sin();
        };

        auto sine_exact = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            return (x.array() * std::numbers::pi).sin() * (y.array() * std::numbers::pi).sin();
        };

        problems.push_back({"Sine Source",
                            sine_source,
                            sine_exact,
                            "Classic eigenfunction - optimal for spectral methods"});

        // Problem 2: Polynomial source
        auto poly_source = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            return -4.0 * Matrix::Ones(x.rows(), x.cols());
        };

        problems.push_back({"Polynomial Source",
                            poly_source,
                            std::nullopt,
                            "Polynomial source function"});

        // Problem 3: Exponential source
        auto exp_source = [](const Matrix &x, const Matrix &y) -> Matrix
        {
            return -2.0 * (x.array() + y.array()).exp();
        };

        problems.push_back({"Exponential Source",
                            exp_source,
                            std::nullopt,
                            "Exponential source - tests smooth function handling"});

        return problems;
    }

    // Stream operator
    std::ostream &operator<<(std::ostream &os, SpectralPoissonSolver::Method method)
    {
        switch (method)
        {
        case SpectralPoissonSolver::Method::CHEBYSHEV:
            os << "CHEBYSHEV";
            break;
        case SpectralPoissonSolver::Method::SINE:
            os << "SINE";
            break;
        default:
            os << "UNKNOWN";
            break;
        }
        return os;
    }

} // namespace SpectralMethods