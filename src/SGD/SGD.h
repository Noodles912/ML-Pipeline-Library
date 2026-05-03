/**
 * Description: Implements the SGD optimization algorithm.
 * Updates model parameters using gradients computed during backpropagation.
 * Date: 2026-03-10
 */

#ifndef SGD_H
#define SGD_H

#include "Optimizer.h"

class SGD : public Optimizer
{
public:

    /**
     * Constructor for SGD optimizer.
     *
     * Initializes the optimizer with a configurable learning rate.
     *
     * @param learning_rate Step size used when updating parameters.
     */
    SGD(double learning_rate);

    /**
     * Destructor for SGD optimizer.
     */
    ~SGD();

    /**
     * Performs one gradient descent update step.
     *
     * Updates the parameters of the provided model using the
     * stored gradient values.
     *
     * @param model Reference to the model whose parameters will be updated.
     * @return None
     */
    void step(Model& model);

    /**
     * Sets a new learning rate for the optimizer.
     *
     * @param lr New learning rate value.
     * @return None
     */
    void setLearningRate(double lr);

    /**
     * Retrieves the current learning rate.
     *
     * @return Current learning rate value.
     */
    double getLearningRate();

private:
    double learning_rate;
};

#endif