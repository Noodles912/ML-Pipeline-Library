# ML Pipeline Library

A comprehensive C++17 machine learning pipeline library featuring dataset management, batch processing, linear regression, support vector machines (SVM), and stochastic gradient descent optimization.

## 🎯 Overview

This project implements a production-ready ML pipeline with modular components that can be easily integrated into larger machine learning systems. It provides essential tools for data preprocessing, model training, and optimization.

### Key Features

- **📊 Dataset Management** - Load CSV files, normalize/standardize features, handle missing values
- **🔄 DataLoader** - Efficient batch processing with shuffling and epoch management
- **📈 Linear Regression** - Forward prediction and MSE loss computation
- **🎯 Support Vector Machine** - Multiple kernel types (Linear, Polynomial, RBF)
- **⚙️ SGD Optimizer** - Stochastic gradient descent with configurable learning rates
- **✅ Comprehensive Testing** - 6 test suites covering all major components

## 🚀 Quick Start

### Prerequisites

- macOS with Xcode Command Line Tools
- CMake 3.10+
- C++17 compiler

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ml-pipeline-library.git
cd ml-pipeline-library

# Make the build script executable
chmod +x build.sh

# Build and run tests (one command)
./build.sh
```

### One-Command Build & Test

```bash
./build.sh
```

This will:
1. Clean previous builds
2. Configure the project with CMake
3. Compile all source files and create the library
4. Run the comprehensive test suite

## 📖 Usage

### Basic Example: Linear Regression

```cpp
#include "Dataset.h"
#include "LinearRegression.h"
#include "SGD.h"

// Load data from CSV
Dataset dataset("data.csv");

// Create model and optimizer
LinearRegression model(dataset.num_features());
SGD optimizer(0.01);  // learning rate

// Training loop
DataLoader loader(dataset, 32, true);  // batch_size=32, shuffle=true

while (loader.hasNext()) {
    auto [X, y] = loader.nextBatch();
    
    // Forward pass
    auto y_pred = model.forward(X);
    double loss_val = model.loss(y_pred, y);
    
    // Backward pass
    model.zero_grad();
    model.backward(X, y_pred, y);
    
    // Optimizer step
    optimizer.step(model);
}
```

### SVM with Different Kernels

```cpp
#include "SVM.h"

// Create SVM with RBF kernel
SVM svm(num_features, C=1.0, SVM::KernelType::RBF, gamma=0.5);

// Compute kernel matrix
auto K = svm.kernelMatrix(X);

// Compute hinge loss
double loss = svm.loss(predictions, labels);

// Switch kernels
svm.setLinearKernel();           // Linear kernel
svm.setPolynomialKernel(3, 1.0); // Polynomial degree 3
svm.setRBFKernel(0.5);           // RBF with gamma=0.5
```

### Dataset Preprocessing

```cpp
#include "Dataset.h"

Dataset dataset("raw_data.csv", ',');  // CSV with comma delimiter

// Data inspection
cout << "Samples: " << dataset.size() << "\n";
cout << "Features: " << dataset.num_features() << "\n";

// Slicing
Dataset subset = dataset.slice(0, 100);  // First 100 samples

// Normalization (min-max scaling)
dataset.normalize();

// Standardization (z-score)
dataset.standardize();

// Handle missing values
dataset.dropMissingRows();
dataset.fillMissingMean();
```

## 📁 Project Structure

```
ml-pipeline-library/
├── CMakeLists.txt              # Build configuration
├── build.sh                    # Automated build script
├── README.md                   # This file
├── test_pipeline.cpp           # Comprehensive test suite
├── sample_data.csv             # Example dataset
│
├── src/
│   ├── Model/
│   │   ├── model.h             # Base model interface
│   │   ├── Model.cpp           # Model implementation
│   │   ├── LinearRegression.h/cpp
│   │   └── ...
│   ├── Dataset/
│   │   ├── Dataset.h/cpp       # CSV loading and preprocessing
│   │   └── ...
│   ├── Dataloader/
│   │   ├── DataLoader.h/cpp    # Batch processing
│   │   └── ...
│   ├── Optimizer/
│   │   ├── Optimizer.h/cpp     # Base optimizer interface
│   │   └── ...
│   ├── SGD/
│   │   ├── SGD.h/cpp           # SGD implementation
│   │   └── ...
│   └── SVM/
│       ├── SVM.h/cpp           # SVM with multiple kernels
│       └── ...
│
└── build/                      # Build output (generated)
    ├── libMLPipeline.a         # Static library
    ├── test_pipeline           # Test executable
    └── sample_data.csv         # Test data
```

## 📚 Detailed Commands

### Building

```bash
# One-command build and test
./build.sh

# Manual build
mkdir -p build
cd build
cmake ..
make

# Rebuild after code changes
cd build
make

# Clean build
cd build
make clean
cmake ..
make
```

### Testing

```bash
# Run all tests
./build/test_pipeline

# Run tests with custom data
cp mydata.csv build/
./build/test_pipeline

# Modify and rebuild tests
# 1. Edit test_pipeline.cpp
# 2. Run: cd build && make && ./test_pipeline
```

### Using the Library

```bash
# Link against the static library
g++ -I src/Model -I src/Dataset -I src/Dataloader -I src/Optimizer -I src/SGD -I src/SVM \
    -L build -o myapp myapp.cpp -lMLPipeline -std=c++17

# Or use CMake in your project
# Add to your CMakeLists.txt:
# add_subdirectory(ml-pipeline-library)
# target_link_libraries(myapp MLPipeline)
```

## ✅ Test Suite

The project includes 6 comprehensive tests validating all components:

| Test | Coverage |
|------|----------|
| **TEST 1: Dataset Loading** | CSV parsing, data inspection, feature access |
| **TEST 2: DataLoader** | Batch creation, shuffling, epoch iteration |
| **TEST 3: Linear Regression** | Forward pass, MSE loss, backpropagation, training |
| **TEST 4: SVM Kernels** | Linear, polynomial, and RBF kernel computation |
| **TEST 5: SVM Hinge Loss** | Binary classification loss with regularization |
| **TEST 6: Preprocessing** | Normalization, standardization, data transformation |

Run all tests:
```bash
./build/test_pipeline
```

Expected output:
```
╔════════════════════════════════════════════════════╗
║   ML PIPELINE LIBRARY - COMPREHENSIVE TEST SUITE   ║
╚════════════════════════════════════════════════════╝

✓ TEST 1: Dataset Loading & Inspection
✓ TEST 2: DataLoader - Batching & Shuffling
✓ TEST 3: Linear Regression Training
✓ TEST 4: SVM Kernel Functions
✓ TEST 5: SVM Hinge Loss
✓ TEST 6: Dataset Preprocessing

Test suite execution completed successfully!
```

## 🔧 Component Details

### Dataset
- Load CSV files with automatic delimiter detection
- Support for headers and configurable delimiters
- Feature-label separation
- Min-max normalization
- Z-score standardization
- Missing value handling (drop/fill mean)

### DataLoader
- Configurable batch size
- Reproducible shuffling with seed
- Drop last batch option
- Progress tracking
- Iterator support for range-based loops

### LinearRegression
- Linear model: `y = Wx + b`
- Mean Squared Error (MSE) loss
- Gradient computation via backpropagation
- Parameter management and updates

### SVM
- Support for 3 kernel types:
  - **Linear**: `K(x₁, x₂) = x₁ · x₂`
  - **Polynomial**: `K(x₁, x₂) = (x₁ · x₂ + c)^d`
  - **RBF**: `K(x₁, x₂) = exp(-γ||x₁ - x₂||²)`
- Hinge loss for binary classification
- Kernel matrix computation
- Configurable regularization (C parameter)

### SGD Optimizer
- Parameter updates: `w ← w - lr × ∇L`
- Configurable learning rate
- Works with any Model implementation

## 🛠️ Customization

### Creating Your Own Test

Edit `test_pipeline.cpp`:

```cpp
void testMyModel() {
    printSeparator("TEST: My Custom Model");
    
    try {
        Dataset dataset("sample_data.csv");
        MyModel model(dataset.num_features());
        
        // Your test code
        auto predictions = model.forward(X);
        double loss = model.loss(predictions, y);
        
        cout << "\n✓ My test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ Failed: " << e.what() << "\n";
    }
}
```

Then rebuild and run:
```bash
cd build && make && ./test_pipeline
```

### Adding New Models

1. Create class inheriting from `Model`
2. Implement required virtual methods:
   - `forward()` - prediction
   - `loss()` - loss computation
   - `backward()` - gradient computation
   - `parameters()` - weight access
   - `gradients()` - gradient access
   - `zero_grad()` - gradient reset

3. Add to CMakeLists.txt
4. Create tests

## 📋 CSV Data Format

Expected format for input data:

```csv
feature1,feature2,feature3,feature4,label
2.5,3.1,1.2,0.5,15.2
3.2,2.8,1.5,0.8,18.5
1.8,2.2,0.9,0.3,12.1
...
```

Supported delimiters: comma, tab, semicolon (configurable)

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| `cmake: command not found` | Install CMake: `brew install cmake` |
| `build.sh: permission denied` | Run `chmod +x build.sh` |
| `Xcode Command Line Tools not found` | Run `xcode-select --install` |
| `compilation error` | Ensure C++17 support: `g++ --version` |
| `sample_data.csv not found` | Run build from project root or copy CSV to build directory |
| `undefined reference` | Run `make clean -C build && make -C build` |

## 📊 Performance Notes

- Uses dense vectors for simplicity
- Single-threaded implementation
- Suitable for datasets up to 10K+ samples on modern hardware
- Memory efficient with move semantics

For large-scale datasets, consider:
- Sparse matrix representations
- Parallel processing
- GPU acceleration

## 📝 Comments & Questions

For questions or issues:
1. Check [TESTING_GUIDE.md](TESTING_GUIDE.md) for detailed testing information
2. Review [QUICKSTART.md](QUICKSTART.md) for quick reference
3. Examine header files in `src/*/` for API documentation

## 📄 License

This project is provided for educational purposes.

## � License

This project is provided for educational purposes.

## 🙏 Acknowledgments

Built with modern C++ practices using CMake for cross-platform support. Designed to be modular, extensible, and production-ready.

---

**Ready to use!** Start with `./build.sh` to build and test the entire library.

For more information, see [TESTING_GUIDE.md](TESTING_GUIDE.md) and [QUICKSTART.md](QUICKSTART.md).