#ifndef STATISTICALUTILS_H
#define STATISTICALUTILS_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace StatisticalUtils {

    // Structure to hold linear regression results
    struct RegressionResult {
        double alpha;           // Intercept
        double beta;            // Slope (coefficient)
        double r_squared;       // Coefficient of determination
        double residual_std;    // Standard deviation of residuals
        std::vector<double> residuals;  // Regression residuals
        bool is_valid;          // Whether regression was successful

        RegressionResult() : alpha(0.0), beta(0.0), r_squared(0.0),
                           residual_std(0.0), is_valid(false) {}
    };

    /**
     * Performs simple linear regression: y = alpha + beta * x + epsilon
     * @param x Independent variable (e.g., market returns)
     * @param y Dependent variable (e.g., stock returns)
     * @return RegressionResult containing alpha, beta, r_squared, residuals
     */
    inline RegressionResult linearRegression(const std::vector<double>& x,
                                            const std::vector<double>& y) {
        RegressionResult result;

        if (x.size() != y.size() || x.size() < 3) {
            return result;  // Invalid: need at least 3 points and matching sizes
        }

        size_t n = x.size();

        // Calculate means
        double mean_x = std::accumulate(x.begin(), x.end(), 0.0) / n;
        double mean_y = std::accumulate(y.begin(), y.end(), 0.0) / n;

        // Calculate sums for regression
        double sum_xy = 0.0;
        double sum_xx = 0.0;
        double sum_yy = 0.0;

        for (size_t i = 0; i < n; ++i) {
            double dx = x[i] - mean_x;
            double dy = y[i] - mean_y;
            sum_xy += dx * dy;
            sum_xx += dx * dx;
            sum_yy += dy * dy;
        }

        // Calculate beta (slope)
        if (sum_xx < 1e-10) {
            return result;  // Invalid: x has no variance
        }

        result.beta = sum_xy / sum_xx;
        result.alpha = mean_y - result.beta * mean_x;

        // Calculate R-squared
        if (sum_yy > 1e-10) {
            result.r_squared = (sum_xy * sum_xy) / (sum_xx * sum_yy);
        }

        // Calculate residuals and residual standard deviation
        result.residuals.reserve(n);
        double sum_squared_residuals = 0.0;

        for (size_t i = 0; i < n; ++i) {
            double predicted = result.alpha + result.beta * x[i];
            double residual = y[i] - predicted;
            result.residuals.push_back(residual);
            sum_squared_residuals += residual * residual;
        }

        // Use n-2 degrees of freedom for simple linear regression
        result.residual_std = std::sqrt(sum_squared_residuals / (n - 2));
        result.is_valid = true;

        return result;
    }

    /**
     * Calculates the autocorrelation function (ACF) for a given lag
     * @param data Time series data
     * @param lag Lag value for autocorrelation
     * @return Autocorrelation coefficient at specified lag
     */
    inline double autocorrelation(const std::vector<double>& data, int lag) {
        if (data.size() < static_cast<size_t>(lag + 10)) {
            return 0.0;  // Need sufficient data points
        }

        size_t n = data.size();

        // Calculate mean
        double mean = std::accumulate(data.begin(), data.end(), 0.0) / n;

        // Calculate variance (denominator)
        double variance = 0.0;
        for (double val : data) {
            double diff = val - mean;
            variance += diff * diff;
        }

        if (variance < 1e-10) {
            return 0.0;  // No variance
        }

        // Calculate autocovariance (numerator)
        double autocovariance = 0.0;
        for (size_t t = 0; t < n - static_cast<size_t>(lag); ++t) {
            autocovariance += (data[t] - mean) * (data[t + lag] - mean);
        }

        return autocovariance / variance;
    }

    /**
     * Estimates mean reversion speed (kappa) from autocorrelation
     * Uses the formula: kappa ≈ -log(ACF(lag=1)) * frequency
     * @param data Time series data (e.g., volatility series)
     * @param frequency Frequency factor (e.g., 252 for daily data to annualize)
     * @return Estimated kappa value
     */
    inline double estimateKappaFromACF(const std::vector<double>& data, double frequency = 252.0) {
        double acf1 = autocorrelation(data, 1);

        // Ensure ACF is in valid range (0, 1) for mean reversion
        acf1 = std::max(0.01, std::min(0.99, acf1));

        double kappa = -std::log(acf1) * frequency;

        // Bound kappa to reasonable range (typically 0.5 to 5.0 for daily data)
        kappa = std::max(0.5, std::min(5.0, kappa));

        return kappa;
    }

    /**
     * Calculates the correlation between two time series
     * @param x First time series
     * @param y Second time series
     * @return Correlation coefficient (-1 to 1)
     */
    inline double correlation(const std::vector<double>& x, const std::vector<double>& y) {
        if (x.size() != y.size() || x.size() < 2) {
            return 0.0;
        }

        size_t n = x.size();

        // Calculate means
        double mean_x = std::accumulate(x.begin(), x.end(), 0.0) / n;
        double mean_y = std::accumulate(y.begin(), y.end(), 0.0) / n;

        // Calculate covariance and standard deviations
        double cov = 0.0;
        double var_x = 0.0;
        double var_y = 0.0;

        for (size_t i = 0; i < n; ++i) {
            double dx = x[i] - mean_x;
            double dy = y[i] - mean_y;
            cov += dx * dy;
            var_x += dx * dx;
            var_y += dy * dy;
        }

        double denom = std::sqrt(var_x * var_y);
        if (denom < 1e-10) {
            return 0.0;
        }

        return cov / denom;
    }

    /**
     * Estimates rho (leverage effect) from correlation between returns and volatility changes
     * @param returns Daily returns
     * @param volatility_series Realized volatility series (must be same length as returns)
     * @return Estimated rho value (typically negative for stocks)
     */
    inline double estimateRhoFromData(const std::vector<double>& returns,
                                     const std::vector<double>& volatility_series) {
        if (returns.size() != volatility_series.size() || returns.size() < 10) {
            return -0.5;  // Default fallback
        }

        // Calculate changes in volatility
        std::vector<double> vol_changes;
        vol_changes.reserve(volatility_series.size() - 1);

        for (size_t i = 1; i < volatility_series.size(); ++i) {
            vol_changes.push_back(volatility_series[i] - volatility_series[i-1]);
        }

        // Calculate correlation between returns and simultaneous volatility changes
        // Need to align the series (returns and vol_changes should have matching indices)
        std::vector<double> aligned_returns(returns.begin() + 1, returns.end());

        if (aligned_returns.size() != vol_changes.size()) {
            return -0.5;  // Fallback if alignment fails
        }

        double rho = correlation(aligned_returns, vol_changes);

        // Bound rho to valid range [-1, 1], with typical range for stocks [-0.9, 0]
        rho = std::max(-0.9, std::min(0.0, rho));

        return rho;
    }

    /**
     * Calculates rolling standard deviation (realized volatility)
     * @param data Time series data (e.g., returns)
     * @param window_size Window size for rolling calculation
     * @return Vector of rolling standard deviations
     */
    inline std::vector<double> rollingStdDev(const std::vector<double>& data, int window_size) {
        std::vector<double> result;

        if (data.size() < static_cast<size_t>(window_size)) {
            return result;  // Not enough data
        }

        for (size_t i = window_size; i <= data.size(); ++i) {
            // Calculate std dev for window [i-window_size, i)
            std::vector<double> window(data.begin() + i - window_size, data.begin() + i);

            double mean = std::accumulate(window.begin(), window.end(), 0.0) / window_size;
            double variance = 0.0;

            for (double val : window) {
                double diff = val - mean;
                variance += diff * diff;
            }

            double std_dev = std::sqrt(variance / (window_size - 1));
            result.push_back(std_dev);
        }

        return result;
    }

} // namespace StatisticalUtils

#endif // STATISTICALUTILS_H