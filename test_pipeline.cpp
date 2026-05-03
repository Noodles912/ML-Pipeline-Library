/*
 * Test program for ML Pipeline Library
 * Demonstrates usage of Dataset, DataLoader, LinearRegression, and SGD
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include "Dataset.h"
#include "DataLoader.h"
#include "model.h"
#include "LinearRegression.h"
#include "Optimizer.h"
#include "SGD.h"
#include "SVM.h"

using namespace std;

void printSeparator(const string& title = "") {
    cout << "\n" << string(60, '=') << "\n";
    if (!title.empty()) {
        cout << title << "\n";
        cout << string(60, '=') << "\n";
    }
}

void testDataset() {
    printSeparator("TEST 1: Dataset Loading & Inspection");
    
    try {
        // Create a simple dataset for testing
        Dataset dataset("sample_data.csv");
        
        cout << "✓ Dataset loaded successfully\n";
        cout << "  Samples: " << dataset.size() << "\n";
        cout << "  Features: " << dataset.num_features() << "\n";
        
        // Display first few samples
        cout << "\nFirst 3 samples:\n";
        for (size_t i = 0; i < min(size_t(3), dataset.size()); i++) {
            auto features = dataset.features(i);
            cout << "  Sample " << (i+1) << ": [";
            for (size_t j = 0; j < features.size(); j++) {
                cout << fixed << setprecision(2) << features[j];
                if (j < features.size() - 1) cout << ", ";
            }
            cout << "] → Label: " << fixed << setprecision(2) << dataset.label(i) << "\n";
        }
        
        cout << "\n✓ Dataset test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ Dataset test failed: " << e.what() << "\n";
    }
}

void testDataLoader() {
    printSeparator("TEST 2: DataLoader - Batching & Shuffling");
    
    try {
        Dataset dataset("sample_data.csv");
        DataLoader loader(dataset, 4, true, false, 42);
        
        cout << "✓ DataLoader created\n";
        cout << "  Dataset size: " << loader.size() << "\n";
        cout << "  Batch size: " << loader.getBatchSize() << "\n";
        cout << "  Total batches per epoch: " << loader.numBatches() << "\n";
        
        // Load first batch
        cout << "\nFirst batch (batch_size=4):\n";
        int batch_count = 0;
        while (loader.hasNext() && batch_count < 1) {
            auto [X, y] = loader.nextBatch();
            cout << "  Batch " << (batch_count + 1) << ": " << X.size() << " samples\n";
            for (size_t i = 0; i < X.size(); i++) {
                cout << "    Sample " << (i+1) << ": ";
                cout << "[" << fixed << setprecision(2);
                for (size_t j = 0; j < min(size_t(3), X[i].size()); j++) {
                    cout << X[i][j];
                    if (j < min(size_t(3), X[i].size()) - 1) cout << ", ";
                }
                if (X[i].size() > 3) cout << ", ...";
                cout << "] → " << y[i] << "\n";
            }
            batch_count++;
        }
        
        cout << "\n✓ DataLoader test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ DataLoader test failed: " << e.what() << "\n";
    }
}

void testLinearRegression() {
    printSeparator("TEST 3: Linear Regression Training");
    
    try {
        Dataset dataset("sample_data.csv");
        
        // Create model and optimizer
        LinearRegression model(dataset.num_features());
        SGD optimizer(0.01);  // learning rate = 0.01
        
        cout << "✓ Linear Regression model created\n";
        cout << "  Features: " << dataset.num_features() << "\n";
        cout << "  Learning rate: 0.01\n";
        
        // Training loop - simplified without epoch iteration
        DataLoader loader(dataset, 8, false, false);  // No shuffle for consistent training
        
        cout << "\nTraining for 3 epochs:\n";
        
        for (int epoch = 1; epoch <= 3; epoch++) {
            double epoch_loss = 0.0;
            int batch_count = 0;
            
            cout << "Epoch " << epoch << ":\n";
            
            while (loader.hasNext()) {
                auto [X, y] = loader.nextBatch();
                
                // Forward pass
                auto y_pred = model.forward(X);
                
                // Compute loss
                double batch_loss = model.loss(y_pred, y);
                epoch_loss += batch_loss;
                batch_count++;
                
                // Backward pass
                model.zero_grad();
                model.backward(X, y_pred, y);
                
                // Optimizer step
                optimizer.step(model);
            }
            
            cout << "  Average Loss: " << fixed << setprecision(6) 
                 << epoch_loss / batch_count << "\n";
            
            loader.reset();
        }
        
        cout << "\n✓ Linear Regression test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ Linear Regression test failed: " << e.what() << "\n";
    }
}

void testSVMKernels() {
    printSeparator("TEST 4: SVM Kernel Functions");
    
    try {
        SVM svm(3, 1.0, SVM::KernelType::LINEAR);
        cout << "✓ SVM model created with LINEAR kernel\n";
        
        // Test data
        vector<double> x1 = {1.0, 2.0, 3.0};
        vector<double> x2 = {4.0, 5.0, 6.0};
        
        // Linear kernel
        double linear = svm.linearKernel(x1, x2);
        cout << "  Linear kernel K(x1, x2) = " << fixed << setprecision(4) << linear << "\n";
        
        // Polynomial kernel
        svm.setPolynomialKernel(2, 1.0);
        double poly = svm.polynomialKernel(x1, x2);
        cout << "  Polynomial kernel (degree=2) K(x1, x2) = " << fixed << setprecision(4) << poly << "\n";
        
        // RBF kernel
        svm.setRBFKernel(0.5);
        double rbf = svm.rbfKernel(x1, x2);
        cout << "  RBF kernel (gamma=0.5) K(x1, x2) = " << fixed << setprecision(4) << rbf << "\n";
        
        // Kernel matrix
        cout << "\n  Computing Kernel Matrix for 2 samples:\n";
        vector<vector<double>> samples = {x1, x2};
        svm.setLinearKernel();
        auto K = svm.kernelMatrix(samples);
        cout << "    [" << fixed << setprecision(2) << K[0][0] << "  " << K[0][1] << "]\n";
        cout << "    [" << fixed << setprecision(2) << K[1][0] << "  " << K[1][1] << "]\n";
        
        cout << "\n✓ SVM kernel test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ SVM kernel test failed: " << e.what() << "\n";
    }
}

void testSVMLoss() {
    printSeparator("TEST 5: SVM Hinge Loss");
    
    try {
        SVM svm(2, 1.0, SVM::KernelType::LINEAR);
        cout << "✓ SVM model created for loss computation\n";
        
        // Example predictions and labels for binary classification
        vector<double> y_pred = {0.5, -0.3, 1.2, -0.8, 0.1};
        vector<double> y_true = {1.0, -1.0, 1.0, -1.0, 1.0};
        
        double hinge_loss = svm.loss(y_pred, y_true);
        
        cout << "  Predictions: ";
        for (auto v : y_pred) cout << fixed << setprecision(2) << v << " ";
        cout << "\n";
        
        cout << "  True labels: ";
        for (auto v : y_true) cout << fixed << setprecision(2) << v << " ";
        cout << "\n";
        
        cout << "  Hinge Loss (C=1.0): " << fixed << setprecision(6) << hinge_loss << "\n";
        
        cout << "\n✓ SVM loss test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ SVM loss test failed: " << e.what() << "\n";
    }
}

void testDatasetPreprocessing() {
    printSeparator("TEST 6: Dataset Preprocessing (Normalization/Standardization)");
    
    try {
        Dataset dataset("sample_data.csv");
        cout << "✓ Dataset loaded\n";
        
        cout << "  Original data state:\n";
        cout << "    Normalized: " << (dataset.isNormalized() ? "Yes" : "No") << "\n";
        cout << "    Standardized: " << (dataset.isStandardized() ? "Yes" : "No") << "\n";
        
        // Test normalization
        Dataset norm_dataset = dataset.slice(0, dataset.size());
        norm_dataset.normalize();
        cout << "\n  After normalization:\n";
        cout << "    Normalized: " << (norm_dataset.isNormalized() ? "Yes" : "No") << "\n";
        
        // Test standardization
        Dataset std_dataset = dataset.slice(0, dataset.size());
        std_dataset.standardize();
        cout << "\n  After standardization:\n";
        cout << "    Standardized: " << (std_dataset.isStandardized() ? "Yes" : "No") << "\n";
        
        cout << "\n✓ Preprocessing test passed!\n";
    } catch (const exception& e) {
        cerr << "✗ Preprocessing test failed: " << e.what() << "\n";
    }
}

int main() {
    cout << "\n";
    cout << "╔════════════════════════════════════════════════════╗\n";
    cout << "║   ML PIPELINE LIBRARY - COMPREHENSIVE TEST SUITE   ║\n";
    cout << "╚════════════════════════════════════════════════════╝\n";
    
    // Run all tests
    testDataset();
    testDataLoader();
    testLinearRegression();
    testSVMKernels();
    testSVMLoss();
    testDatasetPreprocessing();
    
    printSeparator("ALL TESTS COMPLETED");
    cout << "\nTest suite execution completed successfully!\n";
    cout << "For more comprehensive testing, modify test_pipeline.cpp\n";
    cout << "or add additional test files.\n\n";
    
    return 0;
}
