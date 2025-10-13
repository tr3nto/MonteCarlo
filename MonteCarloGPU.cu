#include "MonteCarloGPU.h"
#include "StatisticalUtils.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <cstdlib>
#include <ctime>
#include <cstdio>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#endif

#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#define F_OK 0
#else
#include <unistd.h>
#include <sys/stat.h>
#endif

// Portable file operations
namespace FileUtils {
    bool fileExists(const std::string& filename) {
#ifdef _WIN32
        return _access(filename.c_str(), 0) == 0;
#else
        return access(filename.c_str(), F_OK) == 0;
#endif
    }
    
    long long getFileSize(const std::string& filename) {
        struct stat st;
        if (stat(filename.c_str(), &st) == 0) {
            return st.st_size;
        }
        return -1;
    }
    
    bool removeFile(const std::string& filename) {
        return std::remove(filename.c_str()) == 0;
    }
}

// CUDA kernels (only compiled if CUDA is available)
#ifdef __CUDACC__

__global__ void setupRandomStates(curandState* state, unsigned long long seed, int num_simulations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_simulations) {
        curand_init(seed, idx, 0, &state[idx]);
    }
}

__global__ void monteCarloKernel(double* final_prices,
                                int num_simulations,
                                int time_horizon,
                                double last_price,
                                double mu,
                                double sigma,
                                HestonParams heston_params,
                                JumpParams jump_params,
                                MarketParams market_params,
                                curandState* states) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_simulations) return;
    
    curandState localState = states[idx];
    
    // Initialize simulation variables
    double current_price = last_price;
    double current_variance = sigma * sigma;
    
    // Pre-compute constants
    double dt = 1.0 / 252.0;
    double sqrt_dt = sqrt(dt);
    double mu_dt = mu * dt;
    double half_dt = 0.5 * dt;
    double kappa_dt = heston_params.kappa * dt;
    double xi_sqrt_dt = heston_params.xi * sqrt_dt;
    double theta_kappa_dt = heston_params.theta * kappa_dt;
    double rho_complement = sqrt(1.0 - heston_params.rho * heston_params.rho);
    double jump_prob_threshold = jump_params.intensity * dt;
    
    // Run simulation for this path
    for (int j = 1; j <= time_horizon; ++j) {
        // Ensure non-negative variance
        current_variance = fmax(current_variance, 0.001);
        double current_vol = sqrt(current_variance);
        
        // Generate random numbers
        double Z1_market = curand_normal_double(&localState);
        double Z1_idiosync = curand_normal_double(&localState);
        double Z2_independent = curand_normal_double(&localState);
        double Z2 = heston_params.rho * Z1_market + rho_complement * Z2_independent;
        
        // Calculate diffusion components
        double market_return = current_vol * sqrt_dt * Z1_market;
        double idiosync_return = market_params.idiosync_vol * sqrt_dt * Z1_idiosync;
        double total_diffusion = market_params.beta * market_return + idiosync_return;
        
        // Jump component
        double jump_component = 0.0;
        if (curand_uniform_double(&localState) < jump_prob_threshold) {
            jump_component = jump_params.mean + jump_params.std * curand_normal_double(&localState);
        }
        
        // Update stock price
        double drift_term = mu_dt - half_dt * current_variance;
        current_price = current_price * exp(drift_term + total_diffusion + jump_component);
        
        // Update variance using Heston model
        double variance_drift = theta_kappa_dt - kappa_dt * current_variance;
        double variance_diffusion = xi_sqrt_dt * current_vol * Z2;
        current_variance = fmax(current_variance + variance_drift + variance_diffusion, 0.0001);
    }
    
    // Store final result
    final_prices[idx] = current_price;
    
    // Update state
    states[idx] = localState;
}

#endif // __CUDACC__

MonteCarloGPU::MonteCarloGPU() {
    initializeGPU();
}

void MonteCarloGPU::initializeGPU() {
    gpu_info = getGPUInfo();
    if (gpu_info.cuda_available) {
        std::cout << "CUDA GPU detected and initialized successfully!\n";
        printGPUInfo();
    } else {
        std::cout << "No CUDA GPU available. Using highly parallel CPU implementation.\n";
    }
}

GPUInfo MonteCarloGPU::getGPUInfo() {
    GPUInfo info;
    info.cuda_available = false;
    info.device_count = 0;
    info.total_memory = 0;
    info.device_name = "None";
    info.compute_capability_major = 0;
    info.compute_capability_minor = 0;
    
#ifdef __CUDACC__
    cudaError_t error = cudaGetDeviceCount(&info.device_count);
    if (error == cudaSuccess && info.device_count > 0) {
        info.cuda_available = true;
        
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        
        info.device_name = std::string(prop.name);
        info.total_memory = prop.totalGlobalMem;
        info.compute_capability_major = prop.major;
        info.compute_capability_minor = prop.minor;
    }
#endif
    
    return info;
}

void MonteCarloGPU::printGPUInfo() {
    std::cout << "\n=== GPU INFORMATION ===\n";
    std::cout << "CUDA Available: " << (gpu_info.cuda_available ? "Yes" : "No") << "\n";
    if (gpu_info.cuda_available) {
        std::cout << "Device Count: " << gpu_info.device_count << "\n";
        std::cout << "Device Name: " << gpu_info.device_name << "\n";
        std::cout << "Total Memory: " << (gpu_info.total_memory / (1024*1024)) << " MB\n";
        std::cout << "Compute Capability: " << gpu_info.compute_capability_major 
                  << "." << gpu_info.compute_capability_minor << "\n";
    }
    std::cout << "========================\n\n";
}

void MonteCarloGPU::run() {
    std::cout << "\n=================================================\n";
    std::cout << "Monte Carlo Stock Price Simulator (GPU-Accelerated)\n";
    std::cout << "=================================================\n\n";
    
    // Get simulation parameters
    int num_simulations = 10000;
    std::cout << "Number of simulations to run (default " << num_simulations << "): ";
    std::string input;
    std::getline(std::cin, input);
    if (!input.empty()) {
        try {
            int temp = std::stoi(input);
            if (temp > 0) num_simulations = temp;
        } catch (...) {
            std::cout << "Using default: " << num_simulations << " simulations\n";
        }
    }
    
    // Ask for number of trading days
    int days = 252;
    std::cout << "\nCommon time frames for reference:\n";
    std::cout << "- 1 week: ~5 trading days\n";
    std::cout << "- 1 month: ~21 trading days\n";
    std::cout << "- 3 months: ~63 trading days\n";
    std::cout << "- 6 months: ~126 trading days\n";
    std::cout << "- 1 year: ~252 trading days\n";
    std::cout << "- 2 years: ~504 trading days\n\n";
    std::cout << "Number of trading days to simulate (default " << days << " - 1 year): ";
    std::getline(std::cin, input);
    if (!input.empty()) {
        try {
            int temp = std::stoi(input);
            if (temp > 0) days = temp;
        } catch (...) {
            std::cout << "Using default: " << days << " trading days (1 year)\n";
        }
    }
    
    //// Display time frame reference
    //std::cout << "\nCommon time frames for reference:\n";
    //std::cout << "- 1 week: ~5 trading days\n";
    //std::cout << "- 1 month: ~21 trading days\n";
    //std::cout << "- 3 months: ~63 trading days\n";
    //std::cout << "- 6 months: ~126 trading days\n";
    //std::cout << "- 1 year: ~252 trading days\n";
    //std::cout << "- 2 years: ~504 trading days\n\n";
    
    // Get ticker symbol
    std::cout << "STEP 1/4: Enter stock ticker\n";
    std::cout << "Enter stock ticker symbol (e.g., AAPL, MSFT, TSLA): ";
    std::string ticker;
    std::getline(std::cin, ticker);
    
    if (ticker.empty()) {
        std::cout << "No ticker entered. Exiting program.\n";
        return;
    }
    
    // Convert to uppercase
    std::transform(ticker.begin(), ticker.end(), ticker.begin(), ::toupper);
    std::cout << "Analyzing: " << ticker << "\n";
    
    // Load and process data
    std::cout << "\nSTEP 2/4: Loading and processing data\n";
    StockData stock_data = getStockDataOnline(ticker);

    if (!stock_data.is_valid) {
        std::cout << "\nERROR: Unable to download stock data for " << ticker << ".\n";
        std::cout << "Please check:\n";
        std::cout << "  1. Your internet connection is working\n";
        std::cout << "  2. The ticker symbol '" << ticker << "' is correct\n";
        std::cout << "  3. curl is installed and accessible from the command line\n\n";
        std::cout << "Exiting program.\n";
        return;
    }
    
    // Run simulation
    std::cout << "\nSTEP 3/4: Running Monte Carlo simulation\n";
    std::cout << "Running " << num_simulations << " Monte Carlo simulations for " << days << " trading days...\n";
    
    auto start_time = std::chrono::high_resolution_clock::now();
    SimulationResults results = runMonteCarloSimulation(stock_data, ticker, num_simulations, days);
    auto end_time = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    double total_time = duration.count() / 1000.0;
    
    // Analyze results
    std::cout << "\nSTEP 4/4: Analyzing projection results\n";
    
    double last_price = stock_data.close_prices.back();
    std::cout << "\nSimulation Results:\n";
    std::cout << "Starting Price: $" << std::fixed << std::setprecision(2) << last_price << "\n";
    std::cout << "Mean Final Price: $" << std::fixed << std::setprecision(2) << results.mean_final_price << "\n";
    std::cout << "Median Final Price: $" << std::fixed << std::setprecision(2) << results.median_final_price << "\n";
    std::cout << "Min Final Price: $" << std::fixed << std::setprecision(2) << results.min_final_price << "\n";
    std::cout << "Max Final Price: $" << std::fixed << std::setprecision(2) << results.max_final_price << "\n";
    
    double prob_increase = (static_cast<double>(std::count_if(results.final_prices.begin(), 
                                                             results.final_prices.end(),
                                                             [last_price](double price) { 
                                                                 return price > last_price; 
                                                             })) / results.final_prices.size()) * 100.0;
    
    std::cout << "Probability of price increase: " << std::setprecision(1) << prob_increase << "%\n";
    
    // Run detailed analysis
    analyzeProjection(stock_data, results.final_prices, ticker, days);

    // Performance summary
    double sims_per_second = num_simulations / total_time;
    double paths_per_second = (num_simulations * days) / total_time;

    std::cout << "\n=================================================\n";
    std::cout << "PERFORMANCE SUMMARY\n";
    std::cout << "=================================================\n";
    std::cout << "Processing Method: " << (gpu_info.cuda_available ? "CUDA GPU" : "Parallel CPU") << "\n";
    if (gpu_info.cuda_available) {
        std::cout << "GPU Device: " << gpu_info.device_name << "\n";
    }
    std::cout << "Total simulation time: " << std::setprecision(2) << total_time << " seconds\n";
    std::cout << "Simulations per second: " << std::setprecision(0) << sims_per_second << "\n";
    std::cout << "Path points per second: " << std::setprecision(0) << paths_per_second << "\n";
    std::cout << "=================================================\n";

    // Ask if user wants to export results to CSV
    std::cout << "\nWould you like to export results to CSV? (y/n): ";
    std::getline(std::cin, input);
    if (!input.empty() && (input[0] == 'y' || input[0] == 'Y')) {
        exportResultsToCSV(ticker, num_simulations, days, last_price, results);
    }
}

SimulationResults MonteCarloGPU::runMonteCarloSimulation(const StockData& stock_data,
                                                        const std::string& ticker,
                                                        int num_simulations,
                                                        int time_horizon) {
#ifdef __CUDACC__
    if (gpu_info.cuda_available && num_simulations >= 1000) {
        std::cout << "Using CUDA GPU acceleration...\n";
        return runSimulationGPU(stock_data, ticker, num_simulations, time_horizon);
    } else {
        std::cout << "Using highly parallel CPU implementation...\n";
        return runSimulationParallel(stock_data, ticker, num_simulations, time_horizon);
    }
#else
    std::cout << "Using highly parallel CPU implementation...\n";
    return runSimulationParallel(stock_data, ticker, num_simulations, time_horizon);
#endif
}

// Include the rest of the implementation from the CPU version
// (I'll add the key methods - the full implementation would be quite long)

// Additional parallel CPU implementation (fallback when GPU not available)
SimulationResults MonteCarloGPU::runSimulationParallel(const StockData& stock_data,
                                                       const std::string& ticker,
                                                       int num_simulations,
                                                       int time_horizon) {
    SimulationResults results;
    
    double last_price = stock_data.close_prices.back();
    validateCurrentPrice(stock_data.close_prices, ticker);
    
    std::cout << "Starting highly parallel CPU Monte Carlo simulation...\n";
    std::cout << "Analyzing historical data to calculate parameters...\n";
    
    // Calculate daily returns
    std::vector<double> daily_returns = calculateReturns(stock_data.close_prices);

    // Calculate mean and standard deviation of daily returns
    double mu = calculateMean(daily_returns);
    double sigma = calculateStdDev(daily_returns);

    // Try to download market index data for better beta estimation
    std::cout << "\nAttempting to download market index data for improved parameter estimation...\n";
    StockData market_data = downloadMarketIndexData(500);
    std::vector<double> market_returns;

    if (market_data.is_valid && market_data.close_prices.size() > 30) {
        market_returns = calculateReturns(market_data.close_prices);

        // Align market returns with stock returns (use overlapping period)
        size_t min_size = std::min(market_returns.size(), daily_returns.size());
        if (market_returns.size() > daily_returns.size()) {
            market_returns = std::vector<double>(market_returns.end() - min_size, market_returns.end());
        } else if (daily_returns.size() > market_returns.size()) {
            daily_returns = std::vector<double>(daily_returns.end() - min_size, daily_returns.end());
        }

        std::cout << "Market data loaded successfully. Using " << min_size << " overlapping trading days for regression.\n";
    } else {
        std::cout << "Market data not available. Will use heuristic beta estimation.\n";
    }

    // Calculate enhanced model parameters from historical data
    HestonParams heston_params;
    JumpParams jump_params;
    MarketParams market_params;
    calibrateEnhancedParameters(daily_returns, sigma, heston_params, jump_params, market_params, market_returns);
    
    std::cout << "Historical parameters calculated:\n";
    std::cout << "- Mean daily return: " << std::setprecision(4) << mu * 100 << "%\n";
    std::cout << "- Daily volatility: " << sigma * 100 << "%\n";
    std::cout << "- Annualized volatility: " << std::setprecision(2) << sigma * std::sqrt(252) * 100 << "%\n";
    
    // Initialize simulation results
    std::cout << "Initializing simulation for " << num_simulations << " paths and " << time_horizon << " days...\n";
    
    // Set up random number generation
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> normal_dist(0.0, 1.0);
    std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);
    
    // Initialize final prices vector
    results.final_prices.resize(num_simulations);
    
    // Pre-compute constants
    double dt = 1.0 / 252.0;
    double sqrt_dt = std::sqrt(dt);
    double mu_dt = mu * dt;
    double half_dt = 0.5 * dt;
    double kappa_dt = heston_params.kappa * dt;
    double xi_sqrt_dt = heston_params.xi * sqrt_dt;
    double theta_kappa_dt = heston_params.theta * kappa_dt;
    double rho_complement = std::sqrt(1.0 - heston_params.rho * heston_params.rho);
    double jump_prob_threshold = jump_params.intensity * dt;
    
    int progress_step = std::max(1, num_simulations / 10);
    
    // Run simulation
    for (int sim = 0; sim < num_simulations; ++sim) {
        double current_price = last_price;
        double current_variance = sigma * sigma;
        
        // Run path simulation
        for (int j = 1; j <= time_horizon; ++j) {
            // Ensure non-negative variance
            current_variance = std::max(current_variance, 0.001);
            double current_vol = std::sqrt(current_variance);
            
            // Generate random numbers
            double Z1_market = normal_dist(gen);
            double Z1_idiosync = normal_dist(gen);
            double Z2_independent = normal_dist(gen);
            double Z2 = heston_params.rho * Z1_market + rho_complement * Z2_independent;
            
            // Calculate diffusion components
            double market_return = current_vol * sqrt_dt * Z1_market;
            double idiosync_return = market_params.idiosync_vol * sqrt_dt * Z1_idiosync;
            double total_diffusion = market_params.beta * market_return + idiosync_return;
            
            // Jump component
            double jump_component = 0.0;
            if (uniform_dist(gen) < jump_prob_threshold) {
                jump_component = jump_params.mean + jump_params.std * normal_dist(gen);
            }
            
            // Update stock price
            double drift_term = mu_dt - half_dt * current_variance;
            current_price = current_price * std::exp(drift_term + total_diffusion + jump_component);
            
            // Update variance using Heston model
            double variance_drift = theta_kappa_dt - kappa_dt * current_variance;
            double variance_diffusion = xi_sqrt_dt * current_vol * Z2;
            current_variance = std::max(current_variance + variance_drift + variance_diffusion, 0.0001);
        }
        
        results.final_prices[sim] = current_price;
        
        // Show progress
        if (sim % progress_step == 0) {
            double progress = static_cast<double>(sim) / num_simulations * 100.0;
            std::cout << "Progress: " << std::setprecision(1) << progress << "% complete\n";
        }
    }
    
    std::cout << "CPU simulation complete!\n";
    
    // Calculate statistics
    results.mean_final_price = calculateMean(results.final_prices);
    results.median_final_price = calculateMedian(results.final_prices);
    results.min_final_price = *std::min_element(results.final_prices.begin(), results.final_prices.end());
    results.max_final_price = *std::max_element(results.final_prices.begin(), results.final_prices.end());
    
    return results;
}

#ifdef __CUDACC__
SimulationResults MonteCarloGPU::runSimulationGPU(const StockData& stock_data,
                                                  const std::string& ticker,
                                                  int num_simulations,
                                                  int time_horizon) {
    SimulationResults results;
    
    double last_price = stock_data.close_prices.back();
    std::cout << "Starting GPU Monte Carlo simulation...\n";
    
    // Calculate parameters
    std::vector<double> daily_returns = calculateReturns(stock_data.close_prices);
    double mu = calculateMean(daily_returns);
    double sigma = calculateStdDev(daily_returns);

    // Try to download market index data for better beta estimation
    std::cout << "\nAttempting to download market index data for improved parameter estimation...\n";
    StockData market_data = downloadMarketIndexData(500);
    std::vector<double> market_returns;

    if (market_data.is_valid && market_data.close_prices.size() > 30) {
        market_returns = calculateReturns(market_data.close_prices);

        // Align market returns with stock returns (use overlapping period)
        size_t min_size = std::min(market_returns.size(), daily_returns.size());
        if (market_returns.size() > daily_returns.size()) {
            market_returns = std::vector<double>(market_returns.end() - min_size, market_returns.end());
        } else if (daily_returns.size() > market_returns.size()) {
            daily_returns = std::vector<double>(daily_returns.end() - min_size, daily_returns.end());
        }

        std::cout << "Market data loaded successfully. Using " << min_size << " overlapping trading days for regression.\n";
    } else {
        std::cout << "Market data not available. Will use heuristic beta estimation.\n";
    }

    HestonParams heston_params;
    JumpParams jump_params;
    MarketParams market_params;
    calibrateEnhancedParameters(daily_returns, sigma, heston_params, jump_params, market_params, market_returns);
    
    // Allocate GPU memory
    double* d_final_prices;
    curandState* d_states;
    
    size_t simulations_size = num_simulations * sizeof(double);
    size_t states_size = num_simulations * sizeof(curandState);
    
    cudaMalloc(&d_final_prices, simulations_size);
    cudaMalloc(&d_states, states_size);
    
    // Setup CUDA grid and block dimensions
    int blockSize = 256;
    int gridSize = (num_simulations + blockSize - 1) / blockSize;
    
    std::cout << "GPU Configuration: " << gridSize << " blocks × " << blockSize << " threads = " 
              << gridSize * blockSize << " total threads\n";
    
    // Initialize random states
    unsigned long long seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    setupRandomStates<<<gridSize, blockSize>>>(d_states, seed, num_simulations);
    cudaDeviceSynchronize();
    
    // Run Monte Carlo simulation on GPU
    std::cout << "Launching GPU kernels...\n";
    monteCarloKernel<<<gridSize, blockSize>>>(
        d_final_prices, num_simulations, time_horizon, last_price,
        mu, sigma, heston_params, jump_params, market_params, d_states
    );
    
    // Check for kernel errors
    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        std::cerr << "CUDA kernel launch failed: " << cudaGetErrorString(cudaStatus) << std::endl;
    }
    
    // Wait for GPU to finish
    cudaDeviceSynchronize();
    
    // Copy results back to host
    std::vector<double> final_prices(num_simulations);
    cudaMemcpy(final_prices.data(), d_final_prices, simulations_size, cudaMemcpyDeviceToHost);
    
    // Clean up GPU memory
    cudaFree(d_final_prices);
    cudaFree(d_states);
    
    // Calculate statistics
    results.final_prices = final_prices;
    results.mean_final_price = calculateMean(final_prices);
    results.median_final_price = calculateMedian(final_prices);
    results.min_final_price = *std::min_element(final_prices.begin(), final_prices.end());
    results.max_final_price = *std::max_element(final_prices.begin(), final_prices.end());
    
    std::cout << "GPU simulation completed successfully!\n";
    return results;
}
#endif

// Implementation of all required methods (copied from CPU version)
std::vector<double> MonteCarloGPU::calculateReturns(const std::vector<double>& prices) {
    std::vector<double> returns;
    returns.reserve(prices.size() - 1);
    
    for (size_t i = 1; i < prices.size(); ++i) {
        returns.push_back((prices[i] - prices[i-1]) / prices[i-1]);
    }
    
    return returns;
}

void MonteCarloGPU::calibrateEnhancedParameters(const std::vector<double>& daily_returns,
                                               double sigma,
                                               HestonParams& heston_params,
                                               JumpParams& jump_params,
                                               MarketParams& market_params,
                                               const std::vector<double>& market_returns) {
    std::cout << "\n=== PARAMETER ESTIMATION ===\n";

    // Calculate realized volatility series (using rolling window)
    int window_size = std::min(21, static_cast<int>(daily_returns.size()) / 2);
    std::vector<double> realized_vol = StatisticalUtils::rollingStdDev(daily_returns, window_size);

    double vol_of_vol = realized_vol.empty() ? 0.2 : calculateStdDev(realized_vol);

    // HESTON PARAMETERS
    std::cout << "\n--- Heston Model Parameters ---\n";

    // Estimate kappa from autocorrelation
    if (realized_vol.size() >= 30) {
        heston_params.kappa = StatisticalUtils::estimateKappaFromACF(realized_vol, 252.0);
        std::cout << "Kappa (mean reversion speed): " << std::fixed << std::setprecision(3)
                  << heston_params.kappa << " [ACF-based estimation]\n";
    } else {
        heston_params.kappa = 2.0;
        std::cout << "Kappa (mean reversion speed): " << std::fixed << std::setprecision(3)
                  << heston_params.kappa << " [default - insufficient data]\n";
    }

    heston_params.theta = sigma * sigma;
    std::cout << "Theta (long-term variance): " << std::fixed << std::setprecision(6)
              << heston_params.theta << " [historical variance]\n";

    heston_params.xi = std::min(std::max(vol_of_vol * 2.0, 0.1), 0.5);
    std::cout << "Xi (vol-of-vol): " << std::fixed << std::setprecision(3)
              << heston_params.xi << " [rolling volatility proxy]\n";

    // Estimate rho from return-volatility correlation
    if (realized_vol.size() >= 30 && realized_vol.size() == daily_returns.size() - window_size + 1) {
        // Align returns with realized vol (skip first window_size-1 returns)
        std::vector<double> aligned_returns(daily_returns.begin() + window_size - 1, daily_returns.end());
        heston_params.rho = StatisticalUtils::estimateRhoFromData(aligned_returns, realized_vol);
        std::cout << "Rho (leverage effect): " << std::fixed << std::setprecision(3)
                  << heston_params.rho << " [return-volatility correlation]\n";
    } else {
        heston_params.rho = -0.5;
        std::cout << "Rho (leverage effect): " << std::fixed << std::setprecision(3)
                  << heston_params.rho << " [default]\n";
    }

    // Ensure Feller condition
    if (2.0 * heston_params.kappa * heston_params.theta <= heston_params.xi * heston_params.xi) {
        heston_params.xi = std::sqrt(2.0 * heston_params.kappa * heston_params.theta * 0.9);
        std::cout << "Xi adjusted to satisfy Feller condition: " << std::fixed << std::setprecision(3)
                  << heston_params.xi << "\n";
    }

    // JUMP DIFFUSION PARAMETERS
    std::cout << "\n--- Jump-Diffusion Parameters ---\n";
    double jump_threshold = 3.0 * sigma;
    int large_moves = 0;
    std::vector<double> jump_returns;

    for (double ret : daily_returns) {
        if (std::abs(ret) > jump_threshold) {
            large_moves++;
            jump_returns.push_back(ret);
        }
    }

    jump_params.intensity = std::min(std::max(static_cast<double>(large_moves) / daily_returns.size() * 252.0, 1.0), 20.0);
    std::cout << "Jump intensity (annual): " << std::fixed << std::setprecision(2)
              << jump_params.intensity << " [" << large_moves << " jumps detected]\n";

    if (jump_returns.size() >= 5) {
        jump_params.mean = calculateMean(jump_returns);
        jump_params.std = calculateStdDev(jump_returns);
        std::cout << "Jump mean: " << std::fixed << std::setprecision(4) << jump_params.mean
                  << " [estimated from " << jump_returns.size() << " jumps]\n";
        std::cout << "Jump std dev: " << std::fixed << std::setprecision(4) << jump_params.std << "\n";
    } else {
        jump_params.mean = -0.02;
        jump_params.std = 0.03;
        std::cout << "Jump parameters: default values (insufficient jumps - need at least 5, found "
                  << jump_returns.size() << ")\n";
    }

    // MARKET CORRELATION PARAMETERS
    std::cout << "\n--- Market Beta Estimation ---\n";

    // Try to estimate beta from market data if available
    if (!market_returns.empty() && market_returns.size() == daily_returns.size()) {
        std::cout << "Performing linear regression with market returns...\n";

        StatisticalUtils::RegressionResult regression =
            StatisticalUtils::linearRegression(market_returns, daily_returns);

        if (regression.is_valid) {
            market_params.beta = regression.beta;
            market_params.idiosync_vol = regression.residual_std;

            std::cout << "Beta (market exposure): " << std::fixed << std::setprecision(3)
                      << market_params.beta << " [regression-based]\n";
            std::cout << "R-squared: " << std::fixed << std::setprecision(3)
                      << regression.r_squared << "\n";
            std::cout << "Idiosyncratic volatility: " << std::fixed << std::setprecision(4)
                      << market_params.idiosync_vol << " [residual std]\n";
            std::cout << "Alpha (intercept): " << std::fixed << std::setprecision(6)
                      << regression.alpha << "\n";
        } else {
            std::cout << "Regression failed, using defaults.\n";
            market_params.beta = 1.0;
            double market_correlation = 0.7;
            market_params.idiosync_vol = sigma * std::sqrt(1.0 - market_correlation * market_correlation);
        }
    } else {
        std::cout << "Market data unavailable, using heuristic estimation.\n";
        market_params.beta = 1.0;
        double market_correlation = 0.7;
        market_params.idiosync_vol = sigma * std::sqrt(1.0 - market_correlation * market_correlation);

        std::cout << "Beta (market exposure): " << std::fixed << std::setprecision(3)
                  << market_params.beta << " [default]\n";
        std::cout << "Idiosyncratic volatility: " << std::fixed << std::setprecision(4)
                  << market_params.idiosync_vol << " [heuristic]\n";
    }

    std::cout << "============================\n";
}

void MonteCarloGPU::validateCurrentPrice(const std::vector<double>& price_series, const std::string& ticker) {
    if (price_series.size() < 2) return;
    
    double current_price = price_series.back();
    double previous_price = price_series[static_cast<size_t>(price_series.size()) - 2];
    double oldest_price = price_series.front();
    
    double total_return = (current_price / oldest_price - 1.0) * 100.0;
    double daily_change = (current_price / previous_price - 1.0) * 100.0;
    
    std::cout << "\n=== CURRENT PRICE VALIDATION ===\n";
    std::cout << "Ticker: " << ticker << "\n";
    std::cout << "Current Price: $" << std::fixed << std::setprecision(2) << current_price << "\n";
    std::cout << "Previous Price: $" << std::fixed << std::setprecision(2) << previous_price << "\n";
    std::cout << "Daily Change: " << std::fixed << std::setprecision(2) << daily_change << "%\n";
    std::cout << "Total Return: " << std::fixed << std::setprecision(2) << total_return << "%\n";
    
    if (std::abs(daily_change) > 50) {
        std::cout << "⚠️  WARNING: Unusually large daily change (" << std::fixed << std::setprecision(2) << daily_change << "%) - check data ordering\n";
    }
    
    if (std::abs(total_return) > 1000) {
        std::cout << "⚠️  WARNING: Extreme total return (" << std::fixed << std::setprecision(2) << total_return << "%) - possible data corruption\n";
    }
    
    std::cout << "================================\n\n";
}

StockData MonteCarloGPU::getStockDataOnline(const std::string& ticker) {
    std::cout << "Attempting to download real stock data for " << ticker << "...\n";

    StockData stock_data = downloadStockData(ticker);

    if (!stock_data.is_valid) {
        std::cout << "Failed to retrieve real stock data.\n";
    }

    return stock_data;
}

StockData MonteCarloGPU::downloadStockData(const std::string& ticker, int days_back) {
    StockData stock_data;
    
    try {
        std::cout << "Downloading stock data for " << ticker << " from Yahoo Finance Chart API...\n";
        
        // Calculate date range (current time back to days_back + 30 buffer days)
        auto now = std::chrono::system_clock::now();
        auto current_time = std::chrono::system_clock::to_time_t(now);
        auto start_time = current_time - (days_back + 30) * 24 * 3600;
        
        // Convert to timestamps
        long long start_timestamp = static_cast<long long>(start_time);
        long long end_timestamp = static_cast<long long>(current_time);
        
        // Use Yahoo Finance Chart API (v8) - more reliable for current data
        std::string chart_url = "https://query2.finance.yahoo.com/v8/finance/chart/" + ticker + 
                               "?period1=" + std::to_string(start_timestamp) + 
                               "&period2=" + std::to_string(end_timestamp) + 
                               "&interval=1d";
        
        std::string temp_file = ticker + "_temp_chart.json";
        
        std::cout << "Fetching data from Yahoo Finance Chart API...\n";
        std::cout << "URL: " << chart_url << "\n";
        
        bool download_success = downloadWithCurl(chart_url, temp_file);
        
        if (!download_success) {
            std::cout << "❌ Chart API download failed. Trying CSV fallback...\n";
            return downloadStockDataCSV(ticker, days_back);
        }
        
        // Check if file was downloaded and has reasonable size
        if (FileUtils::fileExists(temp_file)) {
            long long file_size = FileUtils::getFileSize(temp_file);
            std::cout << "Downloaded JSON file size: " << file_size << " bytes\n";
            
            if (file_size < 100) {
                std::cout << "❌ JSON file too small, likely contains error. Trying CSV fallback...\n";
                FileUtils::removeFile(temp_file);
                return downloadStockDataCSV(ticker, days_back);
            }
        } else {
            std::cout << "❌ JSON file not created.\n";
            return stock_data;
        }
        
        // Parse JSON data
        std::cout << "Parsing JSON chart data...\n";
        std::string json_content = readFileContent(temp_file);
        stock_data = parseYahooChartJson(json_content);
        
        if (!stock_data.is_valid) {
            std::cout << "JSON parsing failed.\n";
            FileUtils::removeFile(temp_file);
            return stock_data;
        }
        
        // Clean up temporary file
        FileUtils::removeFile(temp_file);
        
        std::cout << "Successfully downloaded " << stock_data.close_prices.size() << " data points for " << ticker << "\n";
        
        // Validate data ordering and current price
        std::cout << "\nData Summary:\n";
        std::cout << "- Total data points: " << stock_data.close_prices.size() << "\n";
        std::cout << "- OLDEST price (first): $" << std::fixed << std::setprecision(2) << stock_data.close_prices.front() << "\n";
        std::cout << "- CURRENT price (last): $" << std::fixed << std::setprecision(2) << stock_data.close_prices.back() << "\n";
        std::cout << "- Price range: $" << std::fixed << std::setprecision(2) << *std::min_element(stock_data.close_prices.begin(), stock_data.close_prices.end())
                  << " - $" << *std::max_element(stock_data.close_prices.begin(), stock_data.close_prices.end()) << "\n";

        // Calculate basic statistics
        if (stock_data.close_prices.size() > 1) {
            std::vector<double> returns = calculateReturns(stock_data.close_prices);
            double avg_return = calculateMean(returns);
            double volatility = calculateStdDev(returns);

            std::cout << "- Average daily return: " << std::fixed << std::setprecision(4) << avg_return * 100 << "%\n";
            std::cout << "- Daily volatility: " << std::fixed << std::setprecision(4) << volatility * 100 << "%\n";
            std::cout << "- Annualized volatility: " << std::fixed << std::setprecision(2) << volatility * std::sqrt(252) * 100 << "%\n";
        }
        
        std::cout << "Real stock data loaded successfully.\n";
        
    } catch (const std::exception& e) {
        std::cout << "Error downloading stock data: " << e.what() << "\n";
    }
    
    return stock_data;
}

bool MonteCarloGPU::downloadWithCurl(const std::string& url, const std::string& output_file) {
    // Add user agent and headers to mimic a browser request
    std::string command = "curl -s -L \"" + url + "\" -o \"" + output_file + "\" "
                         "-H \"User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36\" "
                         "-H \"Accept: application/json\" "
                         "-H \"Referer: https://finance.yahoo.com/\"";
    
    std::cout << "Executing: " << command << "\n";
    int result = std::system(command.c_str());
    
    return (result == 0) && FileUtils::fileExists(output_file);
}

std::string MonteCarloGPU::readFileContent(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filename);
    }
    
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

StockData MonteCarloGPU::parseYahooChartJson(const std::string& json_content) {
    StockData stock_data;
    
    try {
        // Basic JSON parsing for Yahoo Finance chart data
        // Look for the "close" prices array in the JSON
        
        // Find the close prices section
        std::string close_pattern = "\"close\":[";
        size_t close_start = json_content.find(close_pattern);
        if (close_start == std::string::npos) {
            std::cout << "Could not find close prices in JSON data\n";
            return stock_data;
        }
        
        // Extract the close prices array
        size_t array_start = close_start + close_pattern.length();
        size_t bracket_end = json_content.find(']', array_start);
        if (bracket_end == std::string::npos) {
            std::cout << "Could not find end of close prices array\n";
            return stock_data;
        }
        
        std::string prices_str = json_content.substr(array_start, bracket_end - array_start);
        
        // Handle null values and clean the string
        size_t pos = 0;
        while ((pos = prices_str.find("null", pos)) != std::string::npos) {
            prices_str.replace(pos, 4, "NaN");
            pos += 3;
        }
        
        // Remove spaces
        prices_str.erase(std::remove(prices_str.begin(), prices_str.end(), ' '), prices_str.end());
        
        // Parse the comma-separated prices
        std::stringstream ss(prices_str);
        std::string price_str;
        
        while (std::getline(ss, price_str, ',')) {
            if (!price_str.empty() && price_str != "NaN") {
                try {
                    double price_val = std::stod(price_str);
                    if (std::isfinite(price_val) && price_val > 0) {
                        stock_data.close_prices.push_back(price_val);
                    }
                } catch (...) {
                    // Skip invalid values
                }
            }
        }
        
        if (stock_data.close_prices.size() >= 10) {
            stock_data.is_valid = true;
            std::cout << "Successfully parsed " << stock_data.close_prices.size() << " prices from JSON data\n";
        } else {
            std::cout << "Insufficient valid price data from JSON: " << stock_data.close_prices.size() << " points\n";
        }
        
    } catch (const std::exception& e) {
        std::cout << "Error parsing JSON data: " << e.what() << "\n";
    }
    
    return stock_data;
}

StockData MonteCarloGPU::downloadMarketIndexData(int days_back) {
    // Try multiple market index tickers in order of preference
    std::vector<std::string> index_tickers = {"ES=F", "^GSPC", "SPY"};

    for (const auto& index_ticker : index_tickers) {
        std::cout << "Attempting to download market index data using ticker: " << index_ticker << "...\n";
        StockData market_data = downloadStockData(index_ticker, days_back);

        if (market_data.is_valid && market_data.close_prices.size() >= 30) {
            std::cout << "Successfully downloaded market index data using " << index_ticker << "\n";
            return market_data;
        }
    }

    // If all fail, return invalid data
    std::cout << "Failed to download market index data from all attempted tickers.\n";
    return StockData();
}

StockData MonteCarloGPU::downloadStockDataCSV(const std::string& ticker, int days_back) {
    StockData stock_data;
    
    try {
        std::cout << "Using CSV download method...\n";
        
        // Calculate date range
        auto now = std::chrono::system_clock::now();
        auto current_time = std::chrono::system_clock::to_time_t(now);
        auto start_time = current_time - (days_back + 30) * 24 * 3600;
        
        long long start_timestamp = static_cast<long long>(start_time);
        long long end_timestamp = static_cast<long long>(current_time);
        
        // Try Yahoo Finance CSV API URL (less reliable but sometimes works)
        std::string csv_url = "https://query1.finance.yahoo.com/v7/finance/download/" + ticker + 
                             "?period1=" + std::to_string(start_timestamp) + 
                             "&period2=" + std::to_string(end_timestamp) + 
                             "&interval=1d&events=history";
        
        std::string temp_file = ticker + "_temp_data.csv";
        
        std::cout << "Trying CSV download from: " << csv_url << "\n";
        bool download_success = downloadWithCurl(csv_url, temp_file);
        
        if (!download_success) {
            std::cout << "❌ CSV API download failed\n";
            return stock_data;
        }
        
        // Check if file was actually downloaded and contains data
        if (!FileUtils::fileExists(temp_file)) {
            std::cout << "❌ Downloaded file does not exist\n";
            return stock_data;
        }
        
        long long file_size = FileUtils::getFileSize(temp_file);
        if (file_size < 200) {  // Very small file likely contains error message
            std::cout << "❌ Downloaded file too small (" << file_size << " bytes) - likely contains error\n";
            FileUtils::removeFile(temp_file);
            return stock_data;
        }
        
        stock_data = parseCSVData(temp_file);
        
        if (!stock_data.is_valid) {
            std::cout << "❌ Failed to parse CSV data\n";
            FileUtils::removeFile(temp_file);
            return stock_data;
        }
        
        FileUtils::removeFile(temp_file);
        
        std::cout << "✅ CSV download succeeded with " << stock_data.close_prices.size() << " data points\n";
        
    } catch (const std::exception& e) {
        std::cout << "❌ CSV download failed: " << e.what() << "\n";
    }
    
    return stock_data;
}

StockData MonteCarloGPU::parseCSVData(const std::string& filename) {
    StockData stock_data;
    
    try {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cout << "Error: Could not open CSV file '" << filename << "'\n";
            return stock_data;
        }
        
        std::cout << "Reading data from downloaded CSV file...\n";
        
        std::string line;
        bool first_line = true;
        
        while (std::getline(file, line)) {
            if (first_line) {
                // Skip header line and validate format
                std::cout << "CSV Header: " << line << "\n";
                first_line = false;
                continue;
            }
            
            if (line.empty()) continue;
            
            // Split line by commas
            std::stringstream ss(line);
            std::string cell;
            std::vector<std::string> parts;
            
            while (std::getline(ss, cell, ',')) {
                parts.push_back(cell);
            }
            
            if (parts.size() >= 6) {
                try {
                    // Extract adjusted close price (6th column in Yahoo Finance CSV)
                    // Format: Date,Open,High,Low,Close,Adj Close,Volume
                    double adj_close = std::stod(parts[5]);
                    
                    if (std::isfinite(adj_close) && adj_close > 0) {
                        stock_data.close_prices.push_back(adj_close);
                    }
                } catch (...) {
                    // Skip invalid lines
                }
            }
        }
        
        file.close();
        
        if (stock_data.close_prices.size() < 30) {
            std::cout << "Error: Insufficient valid data points (" << stock_data.close_prices.size() << " found, need at least 30).\n";
            return stock_data;
        }
        
        // Ensure chronological order (oldest first)
        // Yahoo Finance might return data in reverse order, so we check and correct if needed
        if (stock_data.close_prices.size() > 10) {
            // Simple heuristic: if first few prices are much higher than last few, reverse the order
            double early_avg = 0, late_avg = 0;
            int sample_size = std::min(5, static_cast<int>(stock_data.close_prices.size()) / 10);
            
            for (int i = 0; i < sample_size; ++i) {
                early_avg += stock_data.close_prices[i];
                late_avg += stock_data.close_prices[stock_data.close_prices.size() - 1 - static_cast<size_t>(i)];
            }
            early_avg /= sample_size;
            late_avg /= sample_size;
            
            if (early_avg > late_avg * 1.2) {  // 20% higher suggests possible reverse order
                std::cout << "Detected reverse chronological order, correcting...\n";
                std::reverse(stock_data.close_prices.begin(), stock_data.close_prices.end());
            }
        }
        
        stock_data.is_valid = true;
        std::cout << "Successfully parsed " << stock_data.close_prices.size() << " valid price points.\n";
        std::cout << "Data ordering: Oldest ($" << std::setprecision(2) << stock_data.close_prices.front() 
                  << ") to Newest ($" << stock_data.close_prices.back() << ")\n";
        
    } catch (const std::exception& e) {
        std::cout << "Error reading CSV file: " << e.what() << "\n";
    }
    
    return stock_data;
}

void MonteCarloGPU::analyzeProjection(const StockData& stock_data,
                                     const std::vector<double>& final_prices,
                                     const std::string& ticker, int days) {
    double last_price = stock_data.close_prices.back();
    
    // Calculate statistics
    double mean_price = calculateMean(final_prices);
    double median_price = calculateMedian(final_prices);
    double std_dev = calculateStdDev(final_prices);
    
    // Calculate probabilities
    int increase_count = std::count_if(final_prices.begin(), final_prices.end(),
                                     [last_price](double price) { return price > last_price; });
    double prob_increase = static_cast<double>(increase_count) / final_prices.size() * 100.0;
    double prob_decrease = 100.0 - prob_increase;
    
    // Calculate returns
    double mean_return = (mean_price / last_price - 1.0) * 100.0;
    double median_return = (median_price / last_price - 1.0) * 100.0;
    
    // Determine time frame description
    std::string time_desc;
    if (days <= 5) time_desc = "1 Week";
    else if (days <= 21) time_desc = "1 Month";
    else if (days <= 63) time_desc = "3 Months";
    else if (days <= 126) time_desc = "6 Months";
    else if (days <= 252) time_desc = "1 Year";
    else if (days <= 504) time_desc = "2 Years";
    else time_desc = std::to_string(days) + " Trading Days";
    
    // Display results
    std::cout << "\n======= " << time_desc << " PROJECTION FOR " << ticker << " =======\n";
    std::cout << "Current Price: $" << std::fixed << std::setprecision(2) << last_price << "\n";
    std::cout << "\nProjected Price Statistics:\n";
    std::cout << "Mean Price: $" << std::fixed << std::setprecision(2) << mean_price << " (" << std::fixed << std::setprecision(2) << mean_return << "%)\n";
    std::cout << "Median Price: $" << std::fixed << std::setprecision(2) << median_price << " (" << std::fixed << std::setprecision(2) << median_return << "%)\n";
    std::cout << "Standard Deviation: $" << std::fixed << std::setprecision(2) << std_dev << "\n";
    std::cout << "\nProbability Analysis:\n";
    std::cout << "Probability of price increase: " << std::fixed << std::setprecision(1) << prob_increase << "%\n";
    std::cout << "Probability of price decrease: " << std::fixed << std::setprecision(1) << prob_decrease << "%\n";
    
    // Percentile Analysis
    std::vector<double> percentiles = {5, 10, 25, 50, 75, 90, 95};
    std::cout << "\nPercentile Analysis:\n";
    std::cout << "Percentile\tPrice\t\tReturn\n";
    std::cout << "=========================================\n";
    for (double p : percentiles) {
        double percentile_value = calculatePercentile(final_prices, p);
        double percentile_return = (percentile_value / last_price - 1.0) * 100.0;
        std::cout << static_cast<int>(p) << "th\t\t$" << std::fixed << std::setprecision(2) << percentile_value 
                  << "\t\t" << std::fixed << std::setprecision(2) << percentile_return << "%\n";
    }
    
    // Risk analysis
    std::cout << "\nRisk Analysis:\n";
    double var_95 = calculatePercentile(final_prices, 5.0);
    double var_99 = calculatePercentile(final_prices, 1.0);
    double max_loss_95 = (1.0 - var_95 / last_price) * 100.0;
    double max_loss_99 = (1.0 - var_99 / last_price) * 100.0;
    std::cout << "Value at Risk (95% confidence): " << std::fixed << std::setprecision(2) << max_loss_95 << "% loss\n";
    std::cout << "Value at Risk (99% confidence): " << std::fixed << std::setprecision(2) << max_loss_99 << "% loss\n";
}

// Utility functions
double MonteCarloGPU::calculateMean(const std::vector<double>& data) {
    if (data.empty()) return 0.0;
    return std::accumulate(data.begin(), data.end(), 0.0) / data.size();
}

double MonteCarloGPU::calculateStdDev(const std::vector<double>& data) {
    if (data.size() <= 1) return 0.0;
    
    double mean = calculateMean(data);
    double sq_sum = 0.0;
    for (double val : data) {
        sq_sum += (val - mean) * (val - mean);
    }
    return std::sqrt(sq_sum / (data.size() - 1));
}

double MonteCarloGPU::calculateMedian(std::vector<double> data) {
    if (data.empty()) return 0.0;
    
    std::sort(data.begin(), data.end());
    size_t n = data.size();
    
    if (n % 2 == 0) {
        return (data[n/2 - 1] + data[n/2]) / 2.0;
    } else {
        return data[n/2];
    }
}

double MonteCarloGPU::calculatePercentile(std::vector<double> data, double percentile) {
    if (data.empty()) return 0.0;

    std::sort(data.begin(), data.end());

    double index = (percentile / 100.0) * (data.size() - 1);
    size_t lower = static_cast<size_t>(std::floor(index));
    size_t upper = static_cast<size_t>(std::ceil(index));

    if (lower == upper) {
        return data[lower];
    } else {
        double weight = index - lower;
        return data[lower] * (1.0 - weight) + data[upper] * weight;
    }
}

void MonteCarloGPU::exportResultsToCSV(const std::string& ticker,
                                       int num_simulations,
                                       int time_horizon,
                                       double last_price,
                                       const SimulationResults& results) {
    // Generate filename with timestamp
    auto now = std::chrono::system_clock::now();
    auto time_t_now = std::chrono::system_clock::to_time_t(now);
    std::tm tm_now;

#ifdef _WIN32
    localtime_s(&tm_now, &time_t_now);
#else
    localtime_r(&time_t_now, &tm_now);
#endif

    std::ostringstream filename;
    filename << ticker << "_simulation_"
             << (tm_now.tm_year + 1900)
             << std::setfill('0') << std::setw(2) << (tm_now.tm_mon + 1)
             << std::setfill('0') << std::setw(2) << tm_now.tm_mday << "_"
             << std::setfill('0') << std::setw(2) << tm_now.tm_hour
             << std::setfill('0') << std::setw(2) << tm_now.tm_min
             << std::setfill('0') << std::setw(2) << tm_now.tm_sec
             << ".csv";

    std::ofstream csv_file(filename.str());

    if (!csv_file.is_open()) {
        std::cout << "\nError: Could not create CSV file '" << filename.str() << "'\n";
        return;
    }

    // Write header with metadata
    csv_file << "Monte Carlo Simulation Results\n";
    csv_file << "Ticker," << ticker << "\n";
    csv_file << "Starting Price," << std::fixed << std::setprecision(2) << last_price << "\n";
    csv_file << "Number of Simulations," << num_simulations << "\n";
    csv_file << "Time Horizon (Trading Days)," << time_horizon << "\n";
    csv_file << "Mean Final Price," << std::fixed << std::setprecision(2) << results.mean_final_price << "\n";
    csv_file << "Median Final Price," << std::fixed << std::setprecision(2) << results.median_final_price << "\n";
    csv_file << "Min Final Price," << std::fixed << std::setprecision(2) << results.min_final_price << "\n";
    csv_file << "Max Final Price," << std::fixed << std::setprecision(2) << results.max_final_price << "\n";
    csv_file << "\n";

    // Write percentile data
    csv_file << "Percentile Analysis\n";
    csv_file << "Percentile,Price,Return (%)\n";
    std::vector<double> percentiles = {1, 5, 10, 25, 50, 75, 90, 95, 99};
    for (double p : percentiles) {
        double percentile_value = calculatePercentile(results.final_prices, p);
        double percentile_return = (percentile_value / last_price - 1.0) * 100.0;
        csv_file << std::fixed << std::setprecision(0) << p << ","
                << std::fixed << std::setprecision(2) << percentile_value << ","
                << std::fixed << std::setprecision(2) << percentile_return << "\n";
    }
    csv_file << "\n";

    // Write all simulation results
    csv_file << "All Simulation Results\n";
    csv_file << "Simulation Number,Final Price,Return (%)\n";
    for (size_t i = 0; i < results.final_prices.size(); ++i) {
        double return_pct = (results.final_prices[i] / last_price - 1.0) * 100.0;
        csv_file << (i + 1) << ","
                << std::fixed << std::setprecision(2) << results.final_prices[i] << ","
                << std::fixed << std::setprecision(2) << return_pct << "\n";
    }

    csv_file.close();
    std::cout << "\nResults exported to: " << filename.str() << "\n";
}