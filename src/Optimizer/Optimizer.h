/**
 * Description: Abstract optimizer interface used to update model parameters during training.
 * Provides a unified step method that all optimization algorithms must implement.
 * Date: 2026-03-10
 */

#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "model.h"

class Optimizer
{
public:

    /**
     * Virtual destructor for Optimizer base class.
     * Ensures derived optimizer classes clean up correctly.
     */
    virtual ~Optimizer();

    /**
     * Performs a single optimization step.
     *
     * Updates model parameters using the gradients currently
     * stored in the model.
     *
     * @param model Reference to the model whose parameters will be updated.
     * @return None
     */
    virtual void step(Model& model) = 0;
};

#endif