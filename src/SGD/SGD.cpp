/**
 * Description: Implementation of the SGD optimizer.
 * Performs parameter updates using the gradient descent optimization rule.
 * Date: 2026-03-10
 */

#include "SGD.h"
#include "model.h"
#include <vector>

using namespace std;

/**
 * Constructor for SGD optimizer.
 *
 * Initializes the optimizer with a configurable learning rate.
 *
 * @param learning_rate Step size used during parameter updates.
 */
SGD::SGD(double learning_rate) { 
    this->learning_rate = learning_rate; 
}

/**
 * Destructor for SGD optimizer.
 */
SGD::~SGD() {}

/**
 * Performs a gradient descent update step.
 *
 * Updates each parameter of the model using:
 * parameter = parameter - learning_rate * gradient
 *
 * @param model Reference to the model being optimized.
 * @return None
 */
void SGD::step(Model& model) {
    vector<double>& params = model.parameters();
    vector<double>& grads = model.gradients();

    for (size_t i = 0; i < params.size(); i++) {
        params[i] -= learning_rate * grads[i];
    }
}

/**
 * Updates the learning rate of the optimizer.
 *
 * @param lr New learning rate value.
 * @return None
 */
void SGD::setLearningRate(double lr) { 
    learning_rate = lr; 
}

/**
 * Retrieves the current learning rate value.
 *
 * @return Current learning rate used by the optimizer.
 */
double SGD::getLearningRate() { 
    return learning_rate; 
}