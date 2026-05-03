#include "SVM.h"
#include <stdexcept>
#include <cmath>
#include <algorithm>

using namespace std;

SVM::SVM(size_t num_features, 
         double C, 
         KernelType kernel_type,
         int degree,
         double gamma,
         double coef0)
    : num_features(num_features)
    , C(C)
    , kernel_type(kernel_type)
    , degree(degree)
    , gamma(gamma)
    , coef0(coef0) {
    
    if (num_features == 0) {
        throw invalid_argument("SVM Error: Number of features must be > 0.");
    }
    
    if (C <= 0) {
        throw invalid_argument("SVM Error: Regularization parameter C must be > 0.");
    }
    
    if (degree <= 0 && kernel_type == KernelType::POLYNOMIAL) {
        throw invalid_argument("SVM Error: Polynomial degree must be > 0.");
    }
    
    if (gamma <= 0 && kernel_type == KernelType::RBF) {
        this->gamma = 1.0 / static_cast<double>(num_features);
    }
}

SVM::~SVM() {
}

double SVM::linearKernel(const vector<double>& x1, 
                         const vector<double>& x2) const {
    if (x1.size() != num_features || x2.size() != num_features) {
        throw runtime_error("SVM Error: Feature vector size mismatch.");
    }
    
    double result = 0.0;
    for (size_t i = 0; i < num_features; i++) {
        result += x1[i] * x2[i];
    }
    return result;
}

double SVM::polynomialKernel(const vector<double>& x1,
                            const vector<double>& x2) const {
    double dot = linearKernel(x1, x2);
    double poly = dot + coef0;
    
    double result = 1.0;
    for (int i = 0; i < degree; i++) {
        result *= poly;
    }
    return result;
}

double SVM::squaredEuclideanDistance(const vector<double>& x1,
                                     const vector<double>& x2) const {
    double dist = 0.0;
    for (size_t i = 0; i < num_features; i++) {
        double diff = x1[i] - x2[i];
        dist += diff * diff;
    }
    return dist;
}

double SVM::rbfKernel(const vector<double>& x1,
                     const vector<double>& x2) const {
    double dist_sq = squaredEuclideanDistance(x1, x2);
    return exp(-gamma * dist_sq);
}

double SVM::kernel(const vector<double>& x1, 
                  const vector<double>& x2) const {
    switch (kernel_type) {
        case KernelType::LINEAR:
            return linearKernel(x1, x2);
        case KernelType::POLYNOMIAL:
            return polynomialKernel(x1, x2);
        case KernelType::RBF:
            return rbfKernel(x1, x2);
        default:
            throw runtime_error("SVM Error: Unknown kernel type.");
    }
}

vector<vector<double>> SVM::kernelMatrix(
    const vector<vector<double>>& X) const {
    
    size_t n = X.size();
    vector<vector<double>> K(n, vector<double>(n, 0.0));
    
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            double k_val = kernel(X[i], X[j]);
            K[i][j] = k_val;
            K[j][i] = k_val;
        }
    }
    
    return K;
}

void SVM::setLinearKernel() {
    kernel_type = KernelType::LINEAR;
}

void SVM::setPolynomialKernel(int degree, double coef0) {
    if (degree <= 0) {
        throw invalid_argument("SVM Error: Polynomial degree must be > 0.");
    }
    kernel_type = KernelType::POLYNOMIAL;
    this->degree = degree;
    this->coef0 = coef0;
}

void SVM::setRBFKernel(double gamma) {
    kernel_type = KernelType::RBF;
    if (gamma > 0) {
        this->gamma = gamma;
    } else {
        this->gamma = 1.0 / static_cast<double>(num_features);
    }
}

vector<double> SVM::forward(const vector<vector<double>>& X) {
    if (X.empty()) {
        return vector<double>();
    }
    
    for (size_t i = 0; i < X.size(); i++) {
        if (X[i].size() != num_features) {
            throw runtime_error("SVM Error: Feature size mismatch in forward pass.");
        }
    }
    
    // Placeholder until SVM-7/8 implemented
    return vector<double>(X.size(), 0.0);
}

double SVM::loss(const vector<double>& y_pred,
                const vector<double>& y_true) {
    if (y_pred.size() != y_true.size()) {
        throw runtime_error("SVM Error: Prediction and target size mismatch.");
    }
    
    size_t n = y_pred.size();
    double hinge_sum = 0.0;
    
    for (size_t i = 0; i < n; i++) {
        double margin = y_true[i] * y_pred[i];
        double hinge = max(0.0, 1.0 - margin);
        hinge_sum += hinge;
    }
    
    return C * hinge_sum / static_cast<double>(n);
}

void SVM::backward(const std::vector<std::vector<double>>& X,
                   const std::vector<double>& y_pred,
                   const std::vector<double>& y_true) {
    // Placeholder implementation for SVM backward pass
    // Full SVM training typically requires quadratic programming solvers
}

SVM::KernelType SVM::getKernelType() const {
    return kernel_type;
}

double SVM::getC() const {
    return C;
}

int SVM::getDegree() const {
    return degree;
}

double SVM::getGamma() const {
    return gamma;
}

double SVM::getCoef0() const {
    return coef0;
}

std::vector<double>& SVM::parameters() {
    return params;
}

std::vector<double>& SVM::gradients() {
    return grads;
}

void SVM::zero_grad() {
    for (auto& g : grads) {
        g = 0.0;
    }
}