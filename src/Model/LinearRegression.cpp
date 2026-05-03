/*
Implementation of the LinearRegression model class.
Provides forward prediction, mean squared error loss,
and gradient computation for linear regression training.
*/

#include "LinearRegression.h"
#include <stdexcept>

using namespace std;

/*
Function: Constructor
Description:
Initializes model parameters and gradient storage.

Parameters:
num_features - number of input features
*/
LinearRegression::LinearRegression(size_t num_features)
{
    this->num_features = num_features;

    params.resize(num_features + 1, 0.0);
    grads.resize(num_features + 1, 0.0);
}

/*
Function: Destructor
Description:
Default destructor.
*/
LinearRegression::~LinearRegression()
{
}

/*
Function: forward
Description:
Computes predictions using the linear regression equation y = Wx + b.

Parameters:
X - batch of feature vectors

Returns:
vector containing predicted values
*/
vector<double> LinearRegression::forward(const vector<vector<double>>& X)
{
    vector<double> predictions;

    for (size_t i = 0; i < X.size(); i++)
    {
        if (X[i].size() != num_features)
        {
            throw runtime_error("Feature size mismatch.");
        }

        double y = params[num_features];

        for (size_t j = 0; j < num_features; j++)
        {
            y += params[j] * X[i][j];
        }

        predictions.push_back(y);
    }

    return predictions;
}

/*
Function: loss
Description:
Computes Mean Squared Error between predictions and targets.

Parameters:
y_pred - predicted values
y_true - actual values

Returns:
mean squared error
*/
double LinearRegression::loss(const vector<double>& y_pred,
                              const vector<double>& y_true)
{
    if (y_pred.size() != y_true.size())
    {
        throw runtime_error("Loss input size mismatch.");
    }

    double mse = 0.0;

    for (size_t i = 0; i < y_pred.size(); i++)
    {
        double diff = y_pred[i] - y_true[i];
        mse += diff * diff;
    }

    return mse / y_pred.size();
}

/*
Function: backward
Description:
Computes gradients of the loss with respect to model parameters.

Parameters:
X - batch feature matrix
y_pred - predicted values
y_true - actual values
*/
void LinearRegression::backward(const vector<vector<double>>& X,
                                const vector<double>& y_pred,
                                const vector<double>& y_true)
{
    zero_grad();

    size_t batch_size = X.size();

    for (size_t i = 0; i < batch_size; i++)
    {
        double error = y_pred[i] - y_true[i];

        for (size_t j = 0; j < num_features; j++)
        {
            grads[j] += (2.0 / batch_size) * error * X[i][j];
        }

        grads[num_features] += (2.0 / batch_size) * error;
    }
}

/*
Function: parameters
Description:
Returns reference to model parameter vector.

Returns:
reference to parameter vector
*/
vector<double>& LinearRegression::parameters()
{
    return params;
}

/*
Function: gradients
Description:
Returns reference to gradient vector.

Returns:
reference to gradient vector
*/
vector<double>& LinearRegression::gradients()
{
    return grads;
}

/*
Function: zero_grad
Description:
Resets gradient values to zero.
*/
void LinearRegression::zero_grad()
{
    for (size_t i = 0; i < grads.size(); i++)
    {
        grads[i] = 0.0;
    }
}