# ML Pipeline Library Testing Guide

This is a comprehensive machine learning pipeline library written in C++ that includes Dataset loading, DataLoader batching, Linear Regression, SVM, and SGD optimization.

## Project Structure

```
src/
  ├── Model/              - Abstract base class for ML models
  │   ├── model.h
  │   ├── LinearRegression.cpp
  │   └── LinearRegression.h
  ├── Dataset/            - Data loading and preprocessing
  │   ├── Dataset.cpp
  │   └── Dataset.h
  ├── Dataloader/         - Batch processing with shuffling
  │   ├── DataLoader.cpp
  │   └── DataLoader.h
  ├── Optimizer/          - Abstract optimizer interface
  │   ├── Optimizer.cpp
  │   └── Optimizer.h
  ├── SGD/                - Stochastic Gradient Descent
  │   ├── SGD.cpp
  │   └── SGD.h
  └── SVM/                - Support Vector Machine
      ├── SVM.cpp
      └── SVM.h

test_pipeline.cpp        - Comprehensive test suite
sample_data.csv         - Sample dataset for testing
CMakeLists.txt          - CMake build configuration
build.sh                - Quick build script
```

## Features

### 1. **Dataset** (`src/Dataset/`)
- Load CSV files with automatic header detection
- Support for multiple delimiters (comma, tab, semicolon, etc.)
- Data access, slicing, and inspection
- Feature normalization and standardization
- Missing value handling (drop rows, fill with mean)

### 2. **DataLoader** (`src/Dataloader/`)
- Batch processing with configurable batch size
- Data shuffling with reproducible seeds
- Epoch-based iteration
- Progress tracking
- Iterator support for range-based loops

### 3. **LinearRegression** (`src/Model/`)
- Forward prediction using linear regression equation
- Mean squared error (MSE) loss
- Gradient computation for backpropagation
- Parameter storage and management

### 4. **SVM** (`src/SVM/`)
- Multiple kernel types: Linear, Polynomial, RBF
- Configurable regularization parameter C
- Hinge loss computation
- Kernel matrix generation

### 5. **SGD Optimizer** (`src/SGD/`)
- Stochastic Gradient Descent optimization
- Configurable learning rate
- Parameter updates based on gradients

## Building the Project

### Option 1: Using the Build Script (Recommended)

```bash
cd /path/to/project
chmod +x build.sh
./build.sh
```

### Option 2: Manual CMake Build

```bash
cd /path/to/project
mkdir -p build
cd build
cmake ..
make
```

### Option 3: Using Xcode (macOS)

```bash
cd /path/to/project
mkdir -p build
cd build
cmake -G Xcode ..
xcodebuild
```

## Running Tests

After building:

```bash
cd /path/to/project/build
./test_pipeline
```

## Test Suite Overview

The `test_pipeline.cpp` file includes 6 comprehensive tests:

### Test 1: Dataset Loading & Inspection
- Loads the sample CSV file
- Displays dataset statistics (number of samples, features)
- Shows first 3 samples with their labels

### Test 2: DataLoader - Batching & Shuffling
- Creates a DataLoader with batch size 4
- Demonstrates batch iteration
- Shows sample data in each batch

### Test 3: Linear Regression Training
- Trains a linear regression model for 5 epochs
- Uses SGD optimizer with learning rate 0.01
- Shows epoch-wise loss reduction
- Demonstrates forward pass, loss computation, backpropagation, and optimizer steps

### Test 4: SVM Kernel Functions
- Demonstrates all kernel types: Linear, Polynomial, RBF
- Computes kernel values between sample vectors
- Generates and displays kernel matrices

### Test 5: SVM Hinge Loss
- Computes hinge loss for binary classification
- Shows example predictions and true labels
- Demonstrates loss computation with regularization

### Test 6: Dataset Preprocessing
- Tests normalization and standardization
- Shows data state before and after preprocessing

## Sample Data

The `sample_data.csv` file includes 10 samples with:
- 4 numerical features (feature1, feature2, feature3, feature4)
- 1 numerical label

You can modify this file to test with your own data, or create new CSV files in the same format.

## Creating Your Own Tests

Edit `test_pipeline.cpp` to add custom tests:

```cpp
void testMyModel() {
    printSeparator("MY CUSTOM TEST");
    
    try {
        Dataset dataset("sample_data.csv");
        MyModel model(dataset.num_features());
        // Your test code here
        
        cout << "\n✓ My test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ My test failed: " << e.what() << "\n";
    }
}

// Then add to main():
int main() {
    // ... existing tests ...
    testMyModel();
    // ...
}
```

## Troubleshooting

### CMake not found
- Install CMake: `brew install cmake`

### Build fails with "model.h not found"
- Ensure all include directories are correctly set in CMakeLists.txt
- The project uses `-I` flags for each source directory

### Test fails with "sample_data.csv not found"
- Ensure test is run from the build directory or update the path
- The CSV file should be in the project root

### C++ version issues
- The project requires C++17
- Update your compiler if needed

## Extending the Library

### Adding a New Model
1. Create a header file inheriting from `Model`
2. Implement required virtual methods: `forward()`, `loss()`, `backward()`, `parameters()`, `gradients()`, `zero_grad()`
3. Create corresponding `.cpp` file with implementation
4. Add to CMakeLists.txt
5. Add test in test_pipeline.cpp

### Adding a New Optimizer
1. Create a class inheriting from `Optimizer`
2. Implement `step(Model& model)` method
3. Create test demonstrating usage

## Performance Notes

- The current implementation uses dense vectors for simplicity
- For large datasets, consider sparse matrix representations
- GPU acceleration is not currently implemented

## Next Steps

1. **Test the current implementation** using the build scripts above
2. **Modify sample_data.csv** with your own data
3. **Add more models** (Decision Trees, Neural Networks, etc.)
4. **Implement distributed training** across multiple machines
5. **Add GPU support** for faster computation
