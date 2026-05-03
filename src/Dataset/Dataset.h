#ifndef DATASET_H
#define DATASET_H

#include <vector>
#include <string>
#include <stdexcept>
#include <cmath>

class Dataset {
private:
    std::vector<std::vector<double>> X; // feature matrix (rows x features)
    std::vector<double> Y;              // label vector

    // DS-3: Saved normalization/standardization parameters
    std::vector<double> norm_min;
    std::vector<double> norm_max;
    std::vector<double> std_mean;
    std::vector<double> std_dev;
    bool normalized = false;
    bool standardized = false;

    // Helper to detect if a string represents a missing value
    bool isMissing(const std::string& token) const;

    // Helper to trim whitespace from a string
    std::string trim(const std::string& str) const;

    // Private default constructor for slicing
    Dataset() = default;

public:
    // DS-1: Construct Dataset by loading a CSV file
    // Last column is treated as the label (Y), all others as features (X)
    // Supports configurable delimiter (comma, tab, semicolon, etc.)
    Dataset(const std::string& csv_path, char delimiter = ',');

    // DS-2: Data Access and Inspection
    size_t size() const;                              // number of samples (rows)
    size_t num_features() const;                      // number of features (columns in X)
    std::vector<double> features(size_t idx) const;   // feature vector for sample idx
    double label(size_t idx) const;                   // label for sample idx

    // Access full data
    const std::vector<std::vector<double>>& getX() const;
    const std::vector<double>& getY() const;

    // DS-2: Slicing – extract a subset of rows [start, end)
    Dataset slice(size_t start, size_t end) const;

    // DS-3: Feature Normalization / Standardization
    void normalize();                                   // min-max on all features
    void normalize(const std::vector<size_t>& cols);    // min-max on specific columns
    void standardize();                                 // z-score on all features
    void standardize(const std::vector<size_t>& cols);  // z-score on specific columns

    // Apply saved parameters to new data
    void applyNormalization(Dataset& other) const;
    void applyStandardization(Dataset& other) const;

    // Query state
    bool isNormalized() const;
    bool isStandardized() const;

    // DS-4: Missing Value Handling
    void dropMissingRows();                                   // drop rows with any NaN
    void dropMissingRows(const std::vector<size_t>& cols);    // drop rows with NaN in specific columns
    void fillMissingMean();                                   // fill all NaN with column mean
    void fillMissingMean(const std::vector<size_t>& cols);    // fill NaN in specific columns
    bool hasMissing() const;                                  // check if any NaN exists
};

#endif // DATASET_H