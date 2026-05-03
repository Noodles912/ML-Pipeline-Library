/*
Abstract base class defining the interface for all machine learning models.
Provides methods for forward propagation, loss computation, gradient
calculation, and access to model parameters and gradients.
*/

#ifndef MODEL_H
#define MODEL_H

#include <vector>

class Model
{
public:

    /*
    Function: Destructor
    Description:
    Virtual destructor for base class.
    */
    virtual ~Model();

    /*
    Function: forward
    Description:
    Computes predictions for a batch of input samples.

    Parameters:
    X - matrix of feature vectors

    Returns:
    vector containing predicted values
    */
    virtual std::vector<double> forward(const std::vector<std::vector<double>>& X) = 0;

    /*
    Function: loss
    Description:
    Computes the loss between predicted and true values.

    Parameters:
    y_pred - predicted values
    y_true - actual values

    Returns:
    computed loss value
    */
    virtual double loss(const std::vector<double>& y_pred,
                        const std::vector<double>& y_true) = 0;

    /*
    Function: backward
    Description:
    Computes gradients of the loss with respect to model parameters.

    Parameters:
    X - batch feature matrix
    y_pred - predicted values
    y_true - actual values
    */
    virtual void backward(const std::vector<std::vector<double>>& X,
                          const std::vector<double>& y_pred,
                          const std::vector<double>& y_true) = 0;

    /*
    Function: parameters
    Description:
    Returns the model parameter vector.

    Returns:
    reference to parameter vector
    */
    virtual std::vector<double>& parameters() = 0;

    /*
    Function: gradients
    Description:
    Returns the gradient vector corresponding to parameters.

    Returns:
    reference to gradient vector
    */
    virtual std::vector<double>& gradients() = 0;

    /*
    Function: zero_grad
    Description:
    Resets gradients to zero before computing new gradients.
    */
    virtual void zero_grad() = 0;
};

#endif