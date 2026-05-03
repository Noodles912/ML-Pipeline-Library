#include "Dataset.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <limits>
#include <numeric>
#include <iostream>

// ============================================================
// Private helpers
// ============================================================

bool Dataset::isMissing(const std::string& token) const {
    std::string t = trim(token);
    return t.empty() || t == "NA" || t == "na" || t == "N/A" ||
           t == "n/a" || t == "NaN" || t == "nan" || t == "?" || t == "-";
}

std::string Dataset::trim(const std::string& str) const {
    size_t first = str.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    size_t last = str.find_last_not_of(" \t\r\n");
    return str.substr(first, last - first + 1);
}

// ============================================================
// DS-1: CSV Loading (with delimiter support)
// DS-5: Error Handling and Validation is integrated throughout
// ============================================================

Dataset::Dataset(const std::string& csv_path, char delimiter) {
    std::ifstream file(csv_path);

    // DS-5: Validate file exists and can be opened
    if (!file.is_open()) {
        throw std::runtime_error(
            "Dataset Error: Cannot open file '" + csv_path +
            "'. Check that the path exists and is readable.");
    }

    std::string line;
    size_t line_number = 0;
    size_t expected_columns = 0;

    // Read first line to detect header and column count
    if (std::getline(file, line)) {
        line_number++;
        std::stringstream ss(line);
        std::string first_token;
        std::getline(ss, first_token, delimiter);
        first_token = trim(first_token);

        // Detect header: if first token is not a number, treat as header
        bool is_header = false;
        if (!first_token.empty()) {
            try {
                std::stod(first_token);
            } catch (...) {
                is_header = true;
            }
        }

        // Count columns
        {
            std::stringstream counter(line);
            std::string col;
            while (std::getline(counter, col, delimiter)) {
                expected_columns++;
            }
        }

        // DS-5: Must have at least 2 columns (features + label)
        if (expected_columns < 2) {
            throw std::runtime_error(
                "Dataset Error (line " + std::to_string(line_number) +
                "): CSV must have at least 2 columns (features + label). Found " +
                std::to_string(expected_columns) + ".");
        }

        // If not a header, parse the first line as data
        if (!is_header) {
            std::stringstream data_ss(line);
            std::string token;
            std::vector<double> row;
            size_t col_idx = 0;

            while (std::getline(data_ss, token, delimiter)) {
                col_idx++;
                if (isMissing(token)) {
                    row.push_back(std::numeric_limits<double>::quiet_NaN());
                } else {
                    try {
                        row.push_back(std::stod(trim(token)));
                    } catch (const std::exception&) {
                        // DS-5: Non-numeric value with line and column number
                        throw std::runtime_error(
                            "Dataset Error (line " + std::to_string(line_number) +
                            ", column " + std::to_string(col_idx) +
                            "): Cannot convert '" + trim(token) + "' to a number.");
                    }
                }
            }

            // DS-5: Column count validation
            if (row.size() != expected_columns) {
                throw std::runtime_error(
                    "Dataset Error (line " + std::to_string(line_number) +
                    "): Expected " + std::to_string(expected_columns) +
                    " columns but found " + std::to_string(row.size()) + ".");
            }

            Y.push_back(row.back());
            row.pop_back();
            X.push_back(row);
        }
    } else {
        // DS-5: Empty file
        throw std::runtime_error(
            "Dataset Error: File '" + csv_path + "' is empty.");
    }

    // Parse remaining data lines
    while (std::getline(file, line)) {
        line_number++;
        std::string trimmed = trim(line);
        if (trimmed.empty()) continue; // skip blank lines

        std::stringstream ss(line);
        std::string token;
        std::vector<double> row;
        size_t col_idx = 0;

        while (std::getline(ss, token, delimiter)) {
            col_idx++;
            if (isMissing(token)) {
                row.push_back(std::numeric_limits<double>::quiet_NaN());
            } else {
                try {
                    row.push_back(std::stod(trim(token)));
                } catch (const std::exception&) {
                    throw std::runtime_error(
                        "Dataset Error (line " + std::to_string(line_number) +
                        ", column " + std::to_string(col_idx) +
                        "): Cannot convert '" + trim(token) + "' to a number.");
                }
            }
        }

        // DS-5: Malformed CSV – inconsistent column count
        if (row.size() != expected_columns) {
            throw std::runtime_error(
                "Dataset Error (line " + std::to_string(line_number) +
                "): Expected " + std::to_string(expected_columns) +
                " columns but found " + std::to_string(row.size()) + ".");
        }

        Y.push_back(row.back());
        row.pop_back();
        X.push_back(row);
    }

    file.close();

    // DS-5: No valid data rows
    if (X.empty()) {
        throw std::runtime_error(
            "Dataset Error: File '" + csv_path + "' contains no data rows.");
    }
}

// ============================================================
// DS-2: Data Access and Inspection
// ============================================================

size_t Dataset::size() const {
    return X.size();
}

size_t Dataset::num_features() const {
    return X.empty() ? 0 : X[0].size();
}

std::vector<double> Dataset::features(size_t idx) const {
    if (idx >= X.size()) {
        throw std::out_of_range(
            "Dataset Error: Index " + std::to_string(idx) +
            " is out of range. Dataset has " + std::to_string(X.size()) + " samples.");
    }
    return X[idx];
}

double Dataset::label(size_t idx) const {
    if (idx >= Y.size()) {
        throw std::out_of_range(
            "Dataset Error: Index " + std::to_string(idx) +
            " is out of range. Dataset has " + std::to_string(Y.size()) + " samples.");
    }
    return Y[idx];
}

const std::vector<std::vector<double>>& Dataset::getX() const {
    return X;
}

const std::vector<double>& Dataset::getY() const {
    return Y;
}

Dataset Dataset::slice(size_t start, size_t end) const {
    if (start >= X.size() || end > X.size() || start >= end) {
        throw std::out_of_range(
            "Dataset Error: Invalid slice range [" + std::to_string(start) +
            ", " + std::to_string(end) + "). Dataset has " +
            std::to_string(X.size()) + " samples.");
    }

    Dataset result;
    result.X.assign(X.begin() + start, X.begin() + end);
    result.Y.assign(Y.begin() + start, Y.begin() + end);
    return result;
}

// ============================================================
// DS-3: Feature Normalization / Standardization
// ============================================================

void Dataset::normalize() {
    if (X.empty()) return;

    size_t nf = num_features();
    norm_min.resize(nf);
    norm_max.resize(nf);

    for (size_t j = 0; j < nf; j++) {
        double min_val = std::numeric_limits<double>::max();
        double max_val = std::numeric_limits<double>::lowest();
        size_t valid_count = 0;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                min_val = std::min(min_val, X[i][j]);
                max_val = std::max(max_val, X[i][j]);
                valid_count++;
            }
        }

        norm_min[j] = min_val;
        norm_max[j] = max_val;

        double range = max_val - min_val;
        if (valid_count == 0 || range == 0.0) continue;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                X[i][j] = (X[i][j] - min_val) / range;
            }
        }
    }
    normalized = true;
}

void Dataset::normalize(const std::vector<size_t>& cols) {
    if (X.empty()) return;

    size_t nf = num_features();
    norm_min.resize(nf, 0.0);
    norm_max.resize(nf, 1.0);

    for (size_t j : cols) {
        if (j >= nf) {
            throw std::out_of_range(
                "Dataset Error: Column index " + std::to_string(j) +
                " is out of range. Dataset has " + std::to_string(nf) + " features.");
        }

        double min_val = std::numeric_limits<double>::max();
        double max_val = std::numeric_limits<double>::lowest();
        size_t valid_count = 0;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                min_val = std::min(min_val, X[i][j]);
                max_val = std::max(max_val, X[i][j]);
                valid_count++;
            }
        }

        norm_min[j] = min_val;
        norm_max[j] = max_val;

        double range = max_val - min_val;
        if (valid_count == 0 || range == 0.0) continue;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                X[i][j] = (X[i][j] - min_val) / range;
            }
        }
    }
    normalized = true;
}

void Dataset::standardize() {
    if (X.empty()) return;

    size_t nf = num_features();
    std_mean.resize(nf);
    std_dev.resize(nf);

    for (size_t j = 0; j < nf; j++) {
        double sum = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                sum += X[i][j];
                valid_count++;
            }
        }

        if (valid_count == 0) {
            std_mean[j] = 0.0;
            std_dev[j] = 1.0;
            continue;
        }

        double mean = sum / static_cast<double>(valid_count);

        double sq_sum = 0.0;
        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                double diff = X[i][j] - mean;
                sq_sum += diff * diff;
            }
        }

        double stddev = std::sqrt(sq_sum / static_cast<double>(valid_count));
        std_mean[j] = mean;
        std_dev[j] = stddev;

        if (stddev == 0.0) continue;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                X[i][j] = (X[i][j] - mean) / stddev;
            }
        }
    }
    standardized = true;
}

void Dataset::standardize(const std::vector<size_t>& cols) {
    if (X.empty()) return;

    size_t nf = num_features();
    std_mean.resize(nf, 0.0);
    std_dev.resize(nf, 1.0);

    for (size_t j : cols) {
        if (j >= nf) {
            throw std::out_of_range(
                "Dataset Error: Column index " + std::to_string(j) +
                " is out of range. Dataset has " + std::to_string(nf) + " features.");
        }

        double sum = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                sum += X[i][j];
                valid_count++;
            }
        }

        if (valid_count == 0) continue;

        double mean = sum / static_cast<double>(valid_count);

        double sq_sum = 0.0;
        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                double diff = X[i][j] - mean;
                sq_sum += diff * diff;
            }
        }

        double stddev = std::sqrt(sq_sum / static_cast<double>(valid_count));
        std_mean[j] = mean;
        std_dev[j] = stddev;

        if (stddev == 0.0) continue;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                X[i][j] = (X[i][j] - mean) / stddev;
            }
        }
    }
    standardized = true;
}

void Dataset::applyNormalization(Dataset& other) const {
    if (!normalized) {
        throw std::runtime_error(
            "Dataset Error: Cannot apply normalization – this Dataset has not been normalized yet.");
    }
    if (other.num_features() != norm_min.size()) {
        throw std::runtime_error(
            "Dataset Error: Feature count mismatch. Expected " +
            std::to_string(norm_min.size()) + " but target has " +
            std::to_string(other.num_features()) + ".");
    }

    for (size_t j = 0; j < norm_min.size(); j++) {
        double range = norm_max[j] - norm_min[j];
        if (range == 0.0) continue;

        for (size_t i = 0; i < other.X.size(); i++) {
            if (!std::isnan(other.X[i][j])) {
                other.X[i][j] = (other.X[i][j] - norm_min[j]) / range;
            }
        }
    }
    other.normalized = true;
}

void Dataset::applyStandardization(Dataset& other) const {
    if (!standardized) {
        throw std::runtime_error(
            "Dataset Error: Cannot apply standardization – this Dataset has not been standardized yet.");
    }
    if (other.num_features() != std_mean.size()) {
        throw std::runtime_error(
            "Dataset Error: Feature count mismatch. Expected " +
            std::to_string(std_mean.size()) + " but target has " +
            std::to_string(other.num_features()) + ".");
    }

    for (size_t j = 0; j < std_mean.size(); j++) {
        if (std_dev[j] == 0.0) continue;

        for (size_t i = 0; i < other.X.size(); i++) {
            if (!std::isnan(other.X[i][j])) {
                other.X[i][j] = (other.X[i][j] - std_mean[j]) / std_dev[j];
            }
        }
    }
    other.standardized = true;
}

bool Dataset::isNormalized() const {
    return normalized;
}

bool Dataset::isStandardized() const {
    return standardized;
}

// ============================================================
// DS-4: Missing Value Handling
// ============================================================

void Dataset::dropMissingRows() {
    std::vector<std::vector<double>> newX;
    std::vector<double> newY;

    for (size_t i = 0; i < X.size(); i++) {
        bool has_nan = std::isnan(Y[i]);

        if (!has_nan) {
            for (size_t j = 0; j < X[i].size(); j++) {
                if (std::isnan(X[i][j])) {
                    has_nan = true;
                    break;
                }
            }
        }

        if (!has_nan) {
            newX.push_back(X[i]);
            newY.push_back(Y[i]);
        }
    }

    X = std::move(newX);
    Y = std::move(newY);
}

void Dataset::dropMissingRows(const std::vector<size_t>& cols) {
    size_t nf = num_features();
    for (size_t c : cols) {
        if (c >= nf) {
            throw std::out_of_range(
                "Dataset Error: Column index " + std::to_string(c) +
                " is out of range. Dataset has " + std::to_string(nf) + " features.");
        }
    }

    std::vector<std::vector<double>> newX;
    std::vector<double> newY;

    for (size_t i = 0; i < X.size(); i++) {
        bool has_nan = false;
        for (size_t c : cols) {
            if (std::isnan(X[i][c])) {
                has_nan = true;
                break;
            }
        }

        if (!has_nan) {
            newX.push_back(X[i]);
            newY.push_back(Y[i]);
        }
    }

    X = std::move(newX);
    Y = std::move(newY);
}

void Dataset::fillMissingMean() {
    if (X.empty()) return;

    size_t nf = num_features();

    // Fill NaN in feature columns
    for (size_t j = 0; j < nf; j++) {
        double sum = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                sum += X[i][j];
                valid_count++;
            }
        }

        if (valid_count == 0) continue;

        double mean = sum / static_cast<double>(valid_count);

        for (size_t i = 0; i < X.size(); i++) {
            if (std::isnan(X[i][j])) {
                X[i][j] = mean;
            }
        }
    }

    // Fill NaN in label column
    double y_sum = 0.0;
    size_t y_valid = 0;
    for (size_t i = 0; i < Y.size(); i++) {
        if (!std::isnan(Y[i])) {
            y_sum += Y[i];
            y_valid++;
        }
    }
    if (y_valid > 0) {
        double y_mean = y_sum / static_cast<double>(y_valid);
        for (size_t i = 0; i < Y.size(); i++) {
            if (std::isnan(Y[i])) {
                Y[i] = y_mean;
            }
        }
    }
}

void Dataset::fillMissingMean(const std::vector<size_t>& cols) {
    if (X.empty()) return;

    size_t nf = num_features();

    for (size_t j : cols) {
        if (j >= nf) {
            throw std::out_of_range(
                "Dataset Error: Column index " + std::to_string(j) +
                " is out of range. Dataset has " + std::to_string(nf) + " features.");
        }

        double sum = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isnan(X[i][j])) {
                sum += X[i][j];
                valid_count++;
            }
        }

        if (valid_count == 0) continue;

        double mean = sum / static_cast<double>(valid_count);

        for (size_t i = 0; i < X.size(); i++) {
            if (std::isnan(X[i][j])) {
                X[i][j] = mean;
            }
        }
    }
}

bool Dataset::hasMissing() const {
    for (size_t i = 0; i < Y.size(); i++) {
        if (std::isnan(Y[i])) return true;
    }
    for (size_t i = 0; i < X.size(); i++) {
        for (size_t j = 0; j < X[i].size(); j++) {
            if (std::isnan(X[i][j])) return true;
        }
    }
    return false;
}