/*
Support Vector Machine (SVM) implementation with multiple kernel types.
Supports linear, polynomial, and RBF kernels for binary classification.
*/

#ifndef SVM_H
#define SVM_H

#include <vector>
#include "model.h"

class SVM : public Model {
public:
    enum class KernelType {
        LINEAR,
        POLYNOMIAL,
        RBF
    };

    /*
    Constructor for SVM.
    Parameters:
    num_features - number of input features
    C - regularization parameter
    kernel_type - kernel function to use
    degree - polynomial degree (for polynomial kernel)
    gamma - kernel coefficient (for RBF kernel)
    coef0 - independent term (for polynomial kernel)
    */
    SVM(size_t num_features, 
        double C = 1.0, 
        KernelType kernel_type = KernelType::LINEAR,
        int degree = 3,
        double gamma = -1.0,
        double coef0 = 0.0);

    ~SVM();

    // Model interface implementation
    std::vector<double> forward(const std::vector<std::vector<double>>& X) override;
    double loss(const std::vector<double>& y_pred,
                const std::vector<double>& y_true) override;
    void backward(const std::vector<std::vector<double>>& X,
                  const std::vector<double>& y_pred,
                  const std::vector<double>& y_true) override;
    std::vector<double>& parameters() override;
    std::vector<double>& gradients() override;
    void zero_grad() override;

    // Kernel methods
    double linearKernel(const std::vector<double>& x1, 
                        const std::vector<double>& x2) const;
    double polynomialKernel(const std::vector<double>& x1,
                            const std::vector<double>& x2) const;
    double rbfKernel(const std::vector<double>& x1,
                     const std::vector<double>& x2) const;
    double kernel(const std::vector<double>& x1, 
                  const std::vector<double>& x2) const;
    std::vector<std::vector<double>> kernelMatrix(
        const std::vector<std::vector<double>>& X) const;

    // Kernel setters
    void setLinearKernel();
    void setPolynomialKernel(int degree, double coef0);
    void setRBFKernel(double gamma);

    // Getters
    KernelType getKernelType() const;
    double getC() const;
    int getDegree() const;
    double getGamma() const;
    double getCoef0() const;

private:
    double squaredEuclideanDistance(const std::vector<double>& x1,
                                    const std::vector<double>& x2) const;

    size_t num_features;
    double C;
    KernelType kernel_type;
    int degree;
    double gamma;
    double coef0;
    std::vector<double> params;
    std::vector<double> grads;
};

#endif // SVM_H
