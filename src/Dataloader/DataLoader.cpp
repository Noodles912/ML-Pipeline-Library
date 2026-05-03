#include "DataLoader.h"
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <iostream>

// ============================================================
// DL-1: Constructor and Index Generation
// DL-2: Shuffling with Reproducibility
// DL-3: Drop Last Batch Option
// ============================================================

DataLoader::DataLoader(const Dataset& dataset, 
                       size_t batch_size, 
                       bool shuffle,
                       bool drop_last,
                       unsigned int seed)
    : dataset(dataset)
    , batchSize(batch_size)
    , shuffle(shuffle)
    , seed(seed)
    , dropLast(drop_last)
    , cursor(0)
    , currentEpoch(0) {
    
    // Validate batch size
    if (batch_size == 0) {
        throw std::invalid_argument(
            "DataLoader Error: Batch size must be greater than 0.");
    }
    
    // Generate initial indices
    generateIndices();
}

void DataLoader::generateIndices() {
    size_t n = dataset.size();
    indices.resize(n);
    
    // Fill with sequential indices
    std::iota(indices.begin(), indices.end(), 0);
    
    // Shuffle if enabled (DL-2)
    if (shuffle) {
        std::mt19937 rng(seed + currentEpoch);  // Different shuffle each epoch
        std::shuffle(indices.begin(), indices.end(), rng);
    }
    
    cursor = 0;
}

// ============================================================
// DL-1: Batch Iteration
// ============================================================

bool DataLoader::hasNext() const {
    if (dropLast) {
        // DL-3: Drop last incomplete batch
        // Check if we have at least a full batch remaining
        return (cursor + batchSize) <= indices.size();
    } else {
        // Include incomplete last batch
        return cursor < indices.size();
    }
}

std::pair<std::vector<std::vector<double>>, std::vector<double>> DataLoader::nextBatch() {
    if (!hasNext()) {
        throw std::runtime_error(
            "DataLoader Error: No more batches available. Call nextEpoch() or reset() to continue.");
    }
    
    // Determine actual batch size (may be smaller for last batch if dropLast is false)
    size_t currentBatchSize = batchSize;
    if (!dropLast && cursor + batchSize > indices.size()) {
        currentBatchSize = indices.size() - cursor;
    }
    
    // Prepare batch containers
    std::vector<std::vector<double>> batchFeatures;
    std::vector<double> batchLabels;
    
    batchFeatures.reserve(currentBatchSize);
    batchLabels.reserve(currentBatchSize);
    
    // Collect samples for this batch using the shuffled/ordered indices
    for (size_t i = 0; i < currentBatchSize; ++i) {
        size_t idx = indices[cursor + i];
        batchFeatures.push_back(dataset.features(idx));
        batchLabels.push_back(dataset.label(idx));
    }
    
    // Move cursor forward
    cursor += currentBatchSize;
    
    return {batchFeatures, batchLabels};
}

// ============================================================
// DL-4: Epoch-based Iteration
// ============================================================

bool DataLoader::hasNextEpoch() const {
    // This can be configured to limit number of epochs
    // For now, always return true (infinite epochs)
    return true;
}

void DataLoader::nextEpoch() {
    // Trigger epoch callback if set
    if (epochCallback) {
        epochCallback(currentEpoch);
    }
    
    // Move to next epoch
    currentEpoch++;
    
    // Regenerate indices for new epoch (reshuffle if enabled)
    generateIndices();
}

void DataLoader::setNumEpochs(size_t epochs) {
    // This would be used with a max epoch limit
    // For now, we're not implementing a hard limit
}

size_t DataLoader::getCurrentEpoch() const {
    return currentEpoch;
}

size_t DataLoader::getTotalEpochs() const {
    // Return a large number for infinite epochs
    return std::numeric_limits<size_t>::max();
}

// ============================================================
// DL-4: Progress Tracking
// ============================================================

double DataLoader::epochProgress() const {
    if (indices.empty()) return 1.0;
    return static_cast<double>(cursor) / static_cast<double>(indices.size());
}

double DataLoader::totalProgress() const {
    // This would need a max epoch to be meaningful
    // For now, return progress through current epoch
    return epochProgress();
}

void DataLoader::setEpochCallback(std::function<void(int)> callback) {
    epochCallback = callback;
}

// ============================================================
// Utility Methods
// ============================================================

void DataLoader::reset() {
    cursor = 0;
    currentEpoch = 0;
    // Regenerate indices for first epoch
    generateIndices();
}

size_t DataLoader::numBatches() const {
    if (dropLast) {
        // DL-3: Drop last incomplete batch
        return indices.size() / batchSize;
    } else {
        // Include last incomplete batch
        return (indices.size() + batchSize - 1) / batchSize;
    }
}

size_t DataLoader::getBatchSize() const {
    return batchSize;
}

size_t DataLoader::size() const {
    return dataset.size();
}

void DataLoader::setSeed(unsigned int new_seed) {
    seed = new_seed;
    if (shuffle) {
        // Regenerate indices with new seed
        generateIndices();
    }
}

void DataLoader::setShuffle(bool do_shuffle) {
    if (shuffle != do_shuffle) {
        shuffle = do_shuffle;
        // Regenerate indices with new shuffle setting
        generateIndices();
    }
}

void DataLoader::setDropLast(bool drop_last) {
    if (dropLast != drop_last) {
        dropLast = drop_last;
        // No need to regenerate indices, just reset cursor
        cursor = 0;
    }
}

double DataLoader::progress() const {
    return epochProgress();
}

// ============================================================
// Iterator Implementation (DL-4)
// ============================================================

DataLoader::Iterator::Iterator(DataLoader* l, size_t idx, bool end)
    : loader(l), batchIndex(idx), isEnd(end) {}

DataLoader::Iterator& DataLoader::Iterator::operator++() {
    if (!isEnd) {
        batchIndex++;
        // Check if we've reached the end
        if (batchIndex >= loader->numBatches()) {
            isEnd = true;
        }
    }
    return *this;
}

bool DataLoader::Iterator::operator!=(const Iterator& other) const {
    return isEnd != other.isEnd || batchIndex != other.batchIndex;
}

std::pair<std::vector<std::vector<double>>, std::vector<double>> DataLoader::Iterator::operator*() {
    if (isEnd) {
        throw std::runtime_error("Cannot dereference end iterator");
    }
    
    // Reset cursor to the start of the requested batch
    loader->cursor = batchIndex * loader->batchSize;
    return loader->nextBatch();
}

DataLoader::Iterator DataLoader::begin() {
    reset();
    return Iterator(this, 0, false);
}

DataLoader::Iterator DataLoader::end() {
    return Iterator(this, numBatches(), true);
}