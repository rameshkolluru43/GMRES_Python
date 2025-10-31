#!/bin/bash

# Build script for SpectralPoissonSolver C++
# This script handles the build process and provides useful options

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
BUILD_TYPE="Release"
BUILD_DIR="build"
CLEAN=false
RUN_TESTS=false
INSTALL=false
PARALLEL_JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to show usage
show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Build script for SpectralPoissonSolver C++

OPTIONS:
    -h, --help          Show this help message
    -d, --debug         Build in Debug mode (default: Release)
    -c, --clean         Clean build directory before building
    -t, --test          Run tests after building
    -i, --install       Install after building (requires sudo for system install)
    -j, --jobs N        Number of parallel jobs (default: $PARALLEL_JOBS)
    --build-dir DIR     Build directory (default: $BUILD_DIR)

EXAMPLES:
    $0                  # Basic release build
    $0 -d -t            # Debug build with tests
    $0 -c -t -i         # Clean build, test, and install
    $0 --jobs 8         # Build with 8 parallel jobs

EOF
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_usage
            exit 0
            ;;
        -d|--debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        -c|--clean)
            CLEAN=true
            shift
            ;;
        -t|--test)
            RUN_TESTS=true
            shift
            ;;
        -i|--install)
            INSTALL=true
            shift
            ;;
        -j|--jobs)
            PARALLEL_JOBS="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        *)
            print_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

# Main build process
main() {
    print_status "Starting SpectralPoissonSolver C++ build process"
    print_status "Build type: $BUILD_TYPE"
    print_status "Build directory: $BUILD_DIR"
    print_status "Parallel jobs: $PARALLEL_JOBS"
    
    # Check for required tools
    if ! command -v cmake &> /dev/null; then
        print_error "CMake is required but not installed"
        exit 1
    fi
    
    # Check for Eigen3
    if ! pkg-config --exists eigen3 2>/dev/null; then
        print_warning "Eigen3 not found via pkg-config. CMake will try to find it."
    else
        EIGEN_VERSION=$(pkg-config --modversion eigen3)
        print_status "Found Eigen3 version: $EIGEN_VERSION"
    fi
    
    # Clean if requested
    if [[ "$CLEAN" == true ]]; then
        print_status "Cleaning build directory"
        rm -rf "$BUILD_DIR"
    fi
    
    # Create build directory
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    
    # Configure
    print_status "Configuring with CMake"
    cmake \
        -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        ..
    
    if [[ $? -ne 0 ]]; then
        print_error "CMake configuration failed"
        exit 1
    fi
    
    # Build
    print_status "Building with $PARALLEL_JOBS jobs"
    make -j"$PARALLEL_JOBS"
    
    if [[ $? -ne 0 ]]; then
        print_error "Build failed"
        exit 1
    fi
    
    print_success "Build completed successfully"
    
    # Run tests if requested
    if [[ "$RUN_TESTS" == true ]]; then
        print_status "Running tests"
        
        if [[ -f "./test_spectral_solver" ]]; then
            ./test_spectral_solver
            if [[ $? -eq 0 ]]; then
                print_success "All tests passed"
            else
                print_error "Some tests failed"
                exit 1
            fi
        else
            print_error "Test executable not found"
            exit 1
        fi
    fi
    
    # Install if requested
    if [[ "$INSTALL" == true ]]; then
        print_status "Installing"
        
        if [[ "$EUID" -eq 0 ]]; then
            make install
        else
            print_status "Installing requires root privileges"
            sudo make install
        fi
        
        if [[ $? -eq 0 ]]; then
            print_success "Installation completed"
        else
            print_error "Installation failed"
            exit 1
        fi
    fi
    
    # Show final status
    echo
    print_success "Build process completed successfully!"
    
    if [[ -f "./test_spectral_solver" ]]; then
        print_status "Test executable: $BUILD_DIR/test_spectral_solver"
    fi
    
    if [[ -f "./libSpectralPoissonSolver.a" || -f "./libSpectralPoissonSolver.so" ]]; then
        print_status "Library built successfully"
    fi
    
    echo
    print_status "To run the test executable:"
    echo "  cd $BUILD_DIR && ./test_spectral_solver"
    echo
    print_status "To use in your project, include:"
    echo "  #include \"SpectralPoissonSolver.hpp\""
    echo "  // and link against the built library"
}

# Run main function
main "$@"