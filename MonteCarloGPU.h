#ifndef MONTECARLOGPU_H
#define MONTECARLOGPU_H

#include <vector>
#include <string>

// Structure to hold Heston model parameters
struct HestonParams {
    double kappa;  // Mean reversion speed
    double theta;  // Long-term variance
    double xi;     // Volatility of volatility
    double rho;    // Correlation between price and variance
};

// Structure to hold Jump-Diffusion parameters
struct JumpParams {
    double intensity;  // Jump frequency (lambda)
    double mean;       // Average jump size
    double std;        // Jump size volatility
};

// Structure to hold market correlation parameters
struct MarketParams {
    double beta;         // Market beta (correlation with market)
    double idiosync_vol; // Idiosyncratic volatility
};

// Structure to hold stock data
struct StockData {
    std::vector<double> close_prices;
    bool is_valid = false;
};

// Structure to hold simulation results
struct SimulationResults {
    std::vector<double> final_prices;
    double mean_final_price;
    double median_final_price;
    double min_final_price;
    double max_final_price;
};

// Structure to hold GPU information
struct GPUInfo {
    bool cuda_available;
    int device_count;
    size_t total_memory;
    std::string device_name;
    int compute_capability_major;
    int compute_capability_minor;
};

class MonteCarloGPU {
private:
    GPUInfo gpu_info;

    // GPU information methods
    void initializeGPU();
    GPUInfo getGPUInfo();
    void printGPUInfo();

    // Simulation methods
    SimulationResults runMonteCarloSimulation(const StockData& stock_data,
                                              const std::string& ticker,
                                              int num_simulations,
                                              int time_horizon);

    SimulationResults runSimulationParallel(const StockData& stock_data,
                                           const std::string& ticker,
                                           int num_simulations,
                                           int time_horizon);

#ifdef __CUDACC__
    SimulationResults runSimulationGPU(const StockData& stock_data,
                                       const std::string& ticker,
                                       int num_simulations,
                                       int time_horizon);
#endif

    // Data processing methods
    std::vector<double> calculateReturns(const std::vector<double>& prices);
    void calibrateEnhancedParameters(const std::vector<double>& daily_returns,
                                     double sigma,
                                     HestonParams& heston_params,
                                     JumpParams& jump_params,
                                     MarketParams& market_params,
                                     const std::vector<double>& market_returns = std::vector<double>());

    void validateCurrentPrice(const std::vector<double>& price_series, const std::string& ticker);

    // Stock data methods
    StockData getStockDataOnline(const std::string& ticker);
    StockData downloadStockData(const std::string& ticker, int days_back = 500);
    StockData downloadStockDataCSV(const std::string& ticker, int days_back = 500);
    StockData parseCSVData(const std::string& filename);
    StockData parseYahooChartJson(const std::string& json_content);

    // Market index data methods
    StockData downloadMarketIndexData(int days_back = 500);

    bool downloadWithCurl(const std::string& url, const std::string& output_file);
    std::string readFileContent(const std::string& filename);

    // Analysis methods
    void analyzeProjection(const StockData& stock_data,
                          const std::vector<double>& final_prices,
                          const std::string& ticker, int days);

    // Export methods
    void exportResultsToCSV(const std::string& ticker,
                           int num_simulations,
                           int time_horizon,
                           double last_price,
                           const SimulationResults& results);

    // Statistical utility methods
    double calculateMean(const std::vector<double>& data);
    double calculateStdDev(const std::vector<double>& data);
    double calculateMedian(std::vector<double> data);
    double calculatePercentile(std::vector<double> data, double percentile);

public:
    MonteCarloGPU();
    void run();
};

#endif // MONTECARLOGPU_H
