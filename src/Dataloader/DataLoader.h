#ifndef DATALOADER_H
#define DATALOADER_H

#include "Dataset.h"
#include <vector>
#include <utility>
#include <random>
#include <cstddef>
#include <functional>

class DataLoader {
private:
    Dataset dataset;                    // Reference to the dataset
    size_t batchSize;                    // Size of each batch
    std::vector<size_t> indices;         // Shuffled/ordered indices
    size_t cursor;                        // Current position in indices
    size_t currentEpoch;                   // DL-4: Current epoch counter
    bool shuffle;                          // Whether to shuffle data
    unsigned int seed;                     // Random seed for reproducibility
    bool dropLast;                          // Whether to drop last incomplete batch
    
    // DL-4: Callback for epoch completion
    std::function<void(int)> epochCallback;

    // Helper to generate indices based on shuffle setting
    void generateIndices();

public:
    // DL-1: Constructor with batch size and shuffle option
    // DL-2: Shuffling with reproducibility (seed parameter)
    // DL-3: Drop last batch option
    DataLoader(const Dataset& dataset, 
               size_t batch_size = 32, 
               bool shuffle = true,
               bool drop_last = false,
               unsigned int seed = 42);

    // DL-1: Check if there are more batches
    bool hasNext() const;

    // DL-1: Get the next batch as a pair (features, labels)
    std::pair<std::vector<std::vector<double>>, std::vector<double>> nextBatch();

    // DL-1: Reset the DataLoader to start from beginning
    void reset();

    // DL-4: Epoch-based iteration
    bool hasNextEpoch() const;            // Check if there are more epochs
    void nextEpoch();                      // Move to next epoch
    void setNumEpochs(size_t epochs);      // Set total number of epochs
    size_t getCurrentEpoch() const;        // Get current epoch number
    size_t getTotalEpochs() const;         // Get total epochs

    // DL-4: Progress tracking
    double epochProgress() const;           // Progress through current epoch (0.0 to 1.0)
    double totalProgress() const;           // Progress through all epochs (0.0 to 1.0)

    // DL-4: Callback support
    void setEpochCallback(std::function<void(int)> callback);  // Called after each epoch

    // Get total number of batches per epoch
    size_t numBatches() const;

    // Get batch size
    size_t getBatchSize() const;

    // Get dataset size
    size_t size() const;

    // Set new random seed (for reproducibility)
    void setSeed(unsigned int new_seed);

    // Toggle shuffle mode
    void setShuffle(bool do_shuffle);

    // Toggle drop last option
    void setDropLast(bool drop_last);

    // Get current progress within current epoch (0.0 to 1.0)
    double progress() const;

    // Iterator support for range-based for loops (DL-4)
    class Iterator {
    private:
        DataLoader* loader;
        size_t batchIndex;
        bool isEnd;
        
    public:
        Iterator(DataLoader* l, size_t idx, bool end = false);
        Iterator& operator++();
        bool operator!=(const Iterator& other) const;
        std::pair<std::vector<std::vector<double>>, std::vector<double>> operator*();
    };
    
    Iterator begin();
    Iterator end();
};

#endif // DATALOADER_H