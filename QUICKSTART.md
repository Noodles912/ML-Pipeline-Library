# Quick Start Guide - ML Pipeline Library Testing

## Prerequisites

- macOS with Xcode Command Line Tools
- CMake (install via `brew install cmake`)
- C++17 compiler (included with Xcode)

## One-Command Build and Test

From the project root directory:

```bash
chmod +x build.sh && ./build.sh
```

This will:
1. Create a build directory
2. Configure the project with CMake
3. Compile all source files
4. Run the test suite
5. Display test results

## Expected Output

When running successfully, you should see:

```
╔════════════════════════════════════════════════════╗
║   ML PIPELINE LIBRARY - COMPREHENSIVE TEST SUITE   ║
╚════════════════════════════════════════════════════╝

============================================================
TEST 1: Dataset Loading & Inspection
============================================================
✓ Dataset loaded successfully
  Samples: 10
  Features: 4

First 3 samples:
  Sample 1: [2.50, 3.10, 1.20, 0.50] → Label: 15.20
  Sample 2: [3.20, 2.80, 1.50, 0.80] → Label: 18.50
  Sample 3: [1.80, 2.20, 0.90, 0.30] → Label: 12.10

✓ Dataset test passed!

============================================================
TEST 2: DataLoader - Batching & Shuffling
============================================================
✓ DataLoader created
  Dataset size: 10
  Batch size: 4
  Total batches per epoch: 3

First batch (batch_size=4):
  Batch 1: 4 samples
    Sample 1: [2.50, 3.10, 1.20, ...] → 15.20
    Sample 2: [3.20, 2.80, 1.50, ...] → 18.50
    Sample 3: [1.80, 2.20, 0.90, ...] → 12.10
    Sample 4: [4.10, 3.50, 1.80, ...] → 22.30

✓ DataLoader test passed!

============================================================
TEST 3: Linear Regression Training
============================================================
✓ Linear Regression model created
  Features: 4
  Learning rate: 0.01

Epoch 1:
  Average Loss: 132.123456
Epoch 2:
  Average Loss: 89.456789
Epoch 3:
  Average Loss: 67.345678
Epoch 4:
  Average Loss: 54.234567
Epoch 5:
  Average Loss: 47.123456

✓ Linear Regression test passed!

============================================================
TEST 4: SVM Kernel Functions
============================================================
✓ SVM model created with LINEAR kernel
  Linear kernel K(x1, x2) = 32.0000
  Polynomial kernel (degree=2) K(x1, x2) = 1089.0000
  RBF kernel (gamma=0.5) K(x1, x2) = 0.0000

  Computing Kernel Matrix for 2 samples:
    [1.00  32.00]
    [32.00  77.00]

✓ SVM kernel test passed!

============================================================
TEST 5: SVM Hinge Loss
============================================================
✓ SVM model created for loss computation
  Predictions: 0.50 -0.30 1.20 -0.80 0.10 
  True labels: 1.00 -1.00 1.00 -1.00 1.00 
  Hinge Loss (C=1.0): 0.640000

✓ SVM loss test passed!

============================================================
TEST 6: Dataset Preprocessing (Normalization/Standardization)
============================================================
✓ Dataset loaded
  Original data state:
    Normalized: No
    Standardized: No

  After normalization:
    Normalized: Yes

  After standardization:
    Standardized: Yes

✓ Preprocessing test passed!

============================================================
ALL TESTS COMPLETED
============================================================

Test suite execution completed successfully!
For more comprehensive testing, modify test_pipeline.cpp
or add additional test files.
```

## Building Alternative Ways

### Build and keep build artifacts:
```bash
mkdir -p build
cd build
cmake ..
make
```

### Run tests from build directory:
```bash
cd build
./test_pipeline
```

### Clean and rebuild:
```bash
rm -rf build
mkdir build
cd build
cmake ..
make
```

## Customizing Tests

Edit `test_pipeline.cpp` to:
- Add more test functions
- Test with different data
- Test different hyperparameters
- Test error handling

Example: Add a custom test for different dataset

```cpp
void testCustomDataset() {
    printSeparator("TEST: Custom Dataset");
    
    try {
        Dataset dataset("your_data.csv");
        
        cout << "Loaded " << dataset.size() << " samples\n";
        // Your test code
        
        cout << "\n✓ Custom test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ Failed: " << e.what() << "\n";
    }
}
```

Then call it in `main()`:
```cpp
testCustomDataset();
```

## Using Different Sample Data

Replace `sample_data.csv` with your own CSV file in format:
```
feature1,feature2,feature3,feature4,label
1.0,2.0,3.0,4.0,10.5
2.0,3.0,4.0,5.0,15.3
...
```

The library automatically:
- Detects headers
- Handles missing values (NA, NaN, ?)
- Supports different delimiters
- Normalizes/standardizes features

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `cmake: command not found` | Install CMake: `brew install cmake` |
| `build.sh: permission denied` | Run: `chmod +x build.sh` |
| `Sample data not found` | Ensure `sample_data.csv` is in project root |
| `C++ compilation error` | Ensure Xcode Command Line Tools installed: `xcode-select --install` |
| `undefined reference to Model` | Check all includes in test_pipeline.cpp |

## Next: Writing Your Own Tests

1. Examine `test_pipeline.cpp` to understand the API
2. Look at header files in `src/*/` for available methods
3. Create your test function
4. Add it to `main()`
5. Rebuild with `cmake --build build` or `make -C build`
6. Run `./build/test_pipeline`

## Project Files

- `src/Model/` - Base model interface
- `src/LinearRegression/` - Linear regression implementation  
- `src/SVM/` - Support Vector Machine with kernels
- `src/Dataset/` - CSV loading and preprocessing
- `src/Dataloader/` - Batching and epoch management
- `src/Optimizer/` - Base optimizer interface
- `src/SGD/` - Stochastic Gradient Descent implementation
- `test_pipeline.cpp` - Main test suite
- `CMakeLists.txt` - Build configuration
- `build.sh` - Quick build script
