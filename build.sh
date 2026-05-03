#!/bin/bash

# ML Pipeline Library Build and Test Script

set -e  # Exit on error

echo "========================================="
echo "ML Pipeline Library - Build & Test"
echo "========================================="

# Create build directory
if [ -d "build" ]; then
    echo "Cleaning previous build..."
    rm -rf build
fi

mkdir -p build
cd build

# Configure with CMake
echo "Configuring project with CMake..."
cmake ..

# Build the project
echo "Building project..."
make

# Copy sample data to build directory
echo "Copying sample data..."
cp ../sample_data.csv .

# Run tests
echo ""
echo "========================================="
echo "Running test suite..."
echo "========================================="
./test_pipeline

echo ""
echo "========================================="
echo "✓ Build and test completed successfully!"
echo "========================================="

