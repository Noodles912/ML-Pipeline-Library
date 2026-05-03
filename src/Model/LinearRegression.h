/*
Linear regression model implementation using mean squared error loss.
Supports forward prediction and gradient computation for training.
*/

#ifndef LINEARREGRESSION_H
#define LINEARREGRESSION_H

#include <vector>
#include "model.h"

class LinearRegression : public Model
{
public:

    /*
    Function: Constructor
    Description:
    Initializes the linear regression model.

    Parameters:
    num_features - number of input features
    */
    LinearRegression(size_t num_features);

    /*
    Function: Destructor
    Description:
    Default destructor for LinearRegression class.
    */
    ~LinearRegression();

    std::vector<double> forward(const std::vector<std::vector<double>>& X);

    double loss(const std::vector<double>& y_pred,
                const std::vector<double>& y_true);

    void backward(const std::vector<std::vector<double>>& X,
                  const std::vector<double>& y_pred,
                  const std::vector<double>& y_true);

    std::vector<double>& parameters();

    std::vector<double>& gradients();

    void zero_grad();

private:

    size_t num_features;

    // parameters: [w1, w2, ... , wn, bias]
    std::vector<double> params;

    // gradients corresponding to parameters
    std::vector<double> grads;
};

#endif