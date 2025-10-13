# GPU-Accelerated Monte Carlo Stock Price Simulator

A high-performance Monte Carlo simulation tool for forecasting stock price movements using CUDA GPU acceleration (with CPU fallback). This program downloads real historical stock data and uses advanced stochastic models to simulate thousands of possible future price paths.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Building the Project](#building-the-project)
- [Usage](#usage)
- [Program Flow](#program-flow)
- [Technical Details](#technical-details)
- [Output Explanation](#output-explanation)
- [Limitations](#limitations)

## Overview

This Monte Carlo simulator uses historical stock price data to project potential future prices over a specified time horizon. By running thousands of simulations in parallel (leveraging GPU acceleration when available), it provides statistical insights into possible price movements, risk metrics, and probability distributions.

**Key Capabilities:**
- Downloads real-time stock data from Yahoo Finance
- Runs 1,000 to 1,000,000+ simulations in seconds
- Uses sophisticated financial models (Heston, Jump Diffusion, Market Correlation)
- Automatically detects and utilizes NVIDIA GPUs for massive speedup
- Falls back to highly optimized CPU implementation when GPU unavailable

## Features

### Financial Models
- **Geometric Brownian Motion (GBM)**: Base stochastic process for stock price evolution
- **Heston Stochastic Volatility**: Models time-varying volatility (more realistic than constant volatility)
- **Jump Diffusion (Merton)**: Captures sudden price movements (earnings reports, news events)
- **Market Correlation**: Accounts for systematic market risk vs. idiosyncratic risk

### Performance
- **GPU Acceleration**: CUDA-enabled parallel processing
- **CPU Fallback**: Optimized serial implementation for systems without CUDA
- **Real-time Progress**: Progress indicators during simulation
- **Performance Metrics**: Detailed timing and throughput statistics

### Statistical Analysis
- Mean, median, min, max projected prices
- Percentile analysis (5th, 10th, 25th, 50th, 75th, 90th, 95th)
- Value at Risk (VaR) at 95% and 99% confidence levels
- Probability of price increase/decrease
- Historical volatility analysis

### User Experience
- **Interactive Menu System**: Clean welcome screen and main menu interface
- **CSV Export**: Save simulation results to timestamped CSV files for further analysis
- **Continuous Operation**: Run multiple simulations without restarting the program
- **User-Friendly Navigation**: Easy-to-use menu-driven interface

## Requirements

### Minimum Requirements
- C++11 compatible compiler
- `curl` command-line tool (for downloading stock data)
- Internet connection

### Optional (for GPU Acceleration)
- NVIDIA GPU with CUDA support (Compute Capability 3.0+)
- CUDA Toolkit 10.0 or later
- NVCC compiler

### Supported Platforms
- Windows (tested with MSVC and CUDA)
- Linux (tested with GCC and CUDA)
- macOS (CPU-only, no CUDA support)

## Building the Project

### With CUDA (GPU + CPU support)
```bash
nvcc -o monte_carlo main.cu MonteCarloGPU.cu -std=c++11
```

### Without CUDA (CPU-only)
```bash
g++ -o monte_carlo main.cu MonteCarloGPU.cu -std=c++11
```

### Using CMake (if available)
```bash
mkdir build
cd build
cmake ..
make
```

## Usage

### Running the Program
```bash
./monte_carlo
```

### Main Menu System
The program now features an interactive menu system that allows you to:
- Run multiple simulations without restarting the program
- Navigate easily between simulations
- Export results to CSV after each simulation

**Main Menu Options:**
1. **Run Monte Carlo Simulation**: Start a new simulation
2. **Exit Program**: Close the application

### Interactive Prompts
When you select "Run Monte Carlo Simulation", you'll be prompted for:

1. **Number of Simulations**: Enter number of paths to simulate (default: 10,000)
   - More simulations = more accurate statistics but longer runtime
   - Recommended: 10,000 - 100,000 for most use cases
2. **Time Horizon**: Enter number of trading days to forecast (default: 252 = 1 year)
   - 5 days ≈ 1 week
   - 21 days ≈ 1 month
   - 63 days ≈ 3 months
   - 252 days ≈ 1 year
3. **Stock Ticker**: Enter stock symbol (e.g., AAPL, MSFT, TSLA, GOOGL)
4. **Export to CSV**: After simulation completes, option to save results

### Example Session
```
==========================================
           MAIN MENU
==========================================
1. Run Monte Carlo Simulation
2. Exit Program
==========================================
Enter your choice (1-2): 1

Number of simulations to run (default 10000): 50000
Number of trading days to simulate (default 252 - 1 year): 126

STEP 1/4: Enter stock ticker
Enter stock ticker symbol (e.g., AAPL, MSFT, TSLA): AAPL

STEP 2/4: Loading and processing data
Attempting to download real stock data for AAPL...
Successfully downloaded 530 data points for AAPL

STEP 3/4: Running Monte Carlo simulation
Using CUDA GPU acceleration...
Running 50000 Monte Carlo simulations for 126 trading days...

STEP 4/4: Analyzing projection results
...

Would you like to export results to CSV? (y/n): y
Results exported to: AAPL_simulation_20250113_143025.csv

Simulation complete!

[Returns to Main Menu]
```

## Program Flow

### 1. Initialization Phase
```
MonteCarloGPU Constructor
    ↓
initializeGPU()
    ↓
Detect CUDA-capable GPU
    ↓
Print GPU info or CPU fallback message
```

### 2. User Input Phase
```
Prompt for simulation count → num_simulations
    ↓
Prompt for time horizon → days
    ↓
Prompt for stock ticker → ticker (converted to uppercase)
```

### 3. Data Acquisition Phase
```
getStockDataOnline(ticker)
    ↓
downloadStockData(ticker)
    ↓
Try Yahoo Finance Chart API (JSON)
    ├─ Success → parseYahooChartJson()
    └─ Failure → Try Yahoo Finance CSV API
        ├─ Success → parseCSVData()
        └─ Failure → Exit with error message
    ↓
Validate data (minimum 10-30 data points)
    ↓
Display data summary (price range, current price, volatility)
```

### 4. Parameter Calibration Phase
```
Calculate historical returns
    ↓
Calculate mean (μ) and standard deviation (σ)
    ↓
calibrateEnhancedParameters()
    ├─ Heston Parameters (stochastic volatility)
    │   ├─ κ (kappa): mean reversion speed = 2.0
    │   ├─ θ (theta): long-term variance = σ²
    │   ├─ ξ (xi): volatility of volatility (0.1 - 0.5)
    │   └─ ρ (rho): correlation = -0.5 (leverage effect)
    │
    ├─ Jump Diffusion Parameters
    │   ├─ λ (intensity): jump frequency (1.0 - 20.0 per year)
    │   ├─ μ_J (mean): average jump size
    │   └─ σ_J (std): jump size volatility
    │
    └─ Market Parameters
        ├─ β (beta): market correlation = 1.0
        └─ σ_idio: idiosyncratic volatility
```

### 5. Simulation Execution Phase

**GPU Path (if CUDA available):**
```
runSimulationGPU()
    ↓
Allocate GPU memory for:
    - Final prices array
    - Random number generator states
    ↓
Launch setupRandomStates kernel
    (Initialize cuRAND states for each simulation)
    ↓
Launch monteCarloKernel
    ├─ Each GPU thread simulates one price path
    ├─ For each trading day:
    │   ├─ Generate random numbers (Gaussian & Uniform)
    │   ├─ Calculate market return component
    │   ├─ Calculate idiosyncratic return component
    │   ├─ Check for jump event
    │   ├─ Update stock price: S_t = S_{t-1} * exp(drift + diffusion + jump)
    │   └─ Update variance using Heston model
    └─ Store final price
    ↓
Copy results back to CPU
    ↓
Free GPU memory
```

**CPU Path (no CUDA or simulation count < 1000):**
```
runSimulationParallel()
    ↓
For each simulation (serial loop):
    ├─ Initialize price = current_price
    ├─ Initialize variance = σ²
    │
    └─ For each trading day:
        ├─ Generate random numbers (std::mt19937)
        ├─ Calculate market return component
        ├─ Calculate idiosyncratic return component
        ├─ Check for jump event
        ├─ Update price using stochastic differential equation
        ├─ Update variance using Heston model
        └─ Store final price if last day
```

### 6. Statistical Analysis Phase
```
Calculate statistics from final price array:
    ├─ Mean price
    ├─ Median price
    ├─ Min/Max prices
    ├─ Standard deviation
    ├─ Percentiles (5th, 10th, 25th, 50th, 75th, 90th, 95th)
    └─ Value at Risk (VaR) at 95% and 99% confidence
    ↓
Calculate probabilities:
    ├─ Probability price > current price
    └─ Probability price < current price
    ↓
Display results to user
```

## Technical Details

### Stochastic Differential Equations

The simulator uses the following model for stock price evolution:

**Stock Price Dynamics:**
```
dS_t = μ S_t dt + √v_t S_t (β dW₁ + σ_idio dW₂) + S_t dJ_t
```

Where:
- `S_t` = Stock price at time t
- `μ` = Expected return (drift)
- `v_t` = Variance at time t (stochastic)
- `β` = Market beta (systematic risk)
- `σ_idio` = Idiosyncratic volatility (firm-specific risk)
- `dW₁, dW₂` = Independent Brownian motions
- `dJ_t` = Jump component

**Variance Dynamics (Heston Model):**
```
dv_t = κ(θ - v_t)dt + ξ√v_t dW₃
```

Where:
- `κ` = Mean reversion speed (how fast variance returns to long-term level)
- `θ` = Long-term variance
- `ξ` = Volatility of volatility
- `dW₃` = Brownian motion correlated with dW₁ (correlation ρ)

**Jump Process (Merton):**
```
dJ_t = (e^Y - 1) dN_t
```

Where:
- `Y ~ N(μ_J, σ_J²)` = Jump size (normally distributed)
- `N_t` = Poisson process with intensity λ

### Discretization Scheme

The continuous-time model is discretized using the Euler-Maruyama method:

```
S_{t+Δt} = S_t * exp(μΔt - 0.5v_t Δt + √(v_t Δt)(βZ₁ + σ_idio Z₂) + J)
v_{t+Δt} = max(v_t + κ(θ - v_t)Δt + ξ√(v_t Δt)Z₃, 0.0001)
```

Where:
- `Δt = 1/252` (one trading day)
- `Z₁, Z₂, Z₃` = Independent standard normal random variables
- `J` = Jump component (occurs with probability λΔt)

### GPU Parallelization Strategy

**Thread Mapping:**
- Each CUDA thread = 1 independent simulation
- Block size: 256 threads per block
- Grid size: `⌈num_simulations / 256⌉` blocks

**Memory Layout:**
- Global memory: Final prices array (coalesced writes)
- Per-thread: cuRAND state (independent RNG per thread)
- No shared memory required (simulations are independent)

**Performance Characteristics:**
- GPU can achieve 10-100x speedup over CPU for large simulation counts
- Typical throughput: 10-100 million path-days per second (GPU dependent)
- CPU fallback: 100k - 1M path-days per second

## Output Explanation

### Data Summary
Shows the downloaded historical data:
- Total data points (typically 500-530 days)
- Oldest price (first data point)
- Current price (last data point = starting point for simulation)
- Price range over historical period
- Average daily return
- Daily volatility (standard deviation of returns)
- Annualized volatility (daily volatility * √252)

### Current Price Validation
Displays the most recent price data:
- Current price (last closing price)
- Previous price (prior day's close)
- Daily change percentage
- Total return over historical period

**Warnings:**
- Large daily changes (>50%) may indicate data ordering issues
- Extreme returns (>1000%) may indicate data corruption

### Simulation Results
Statistics from the Monte Carlo simulation:
- **Mean Final Price**: Average of all simulated paths
- **Median Final Price**: 50th percentile (more robust to outliers)
- **Min/Max Final Price**: Range of simulated outcomes
- **Probability of price increase**: % of simulations ending above current price

### Percentile Analysis
Price levels at various percentiles:
- **5th percentile**: 95% of simulations end above this price (pessimistic scenario)
- **25th percentile**: Lower quartile
- **50th percentile**: Median (same as above)
- **75th percentile**: Upper quartile
- **95th percentile**: Only 5% of simulations end above this price (optimistic scenario)

### Value at Risk (VaR)
Downside risk metrics:
- **VaR 95%**: Maximum expected loss at 95% confidence level
  - Example: "VaR 95% = 15% loss" means there's a 5% chance of losing more than 15%
- **VaR 99%**: Maximum expected loss at 99% confidence level
  - More conservative risk measure

### Performance Summary
- **Processing Method**: GPU or CPU
- **Total simulation time**: Wall-clock time in seconds
- **Simulations per second**: Throughput metric
- **Path points per second**: num_simulations × time_horizon / time
  - Useful for comparing performance across different configurations

### CSV Export Format
When you choose to export results to CSV, the file includes:

**Metadata Section:**
- Ticker symbol
- Starting price
- Number of simulations
- Time horizon (trading days)
- Summary statistics (mean, median, min, max)

**Percentile Analysis:**
- 1st, 5th, 10th, 25th, 50th, 75th, 90th, 95th, 99th percentiles
- Corresponding prices and return percentages

**All Simulation Results:**
- Individual simulation number
- Final price for each simulation
- Return percentage for each simulation

**File Naming:**
- Format: `TICKER_simulation_YYYYMMDD_HHMMSS.csv`
- Example: `AAPL_simulation_20250113_143025.csv`

This format allows for easy import into Excel, Python (pandas), R, or other data analysis tools.

## Limitations

### Model Limitations
1. **Assumes continuous trading**: Real markets have discrete trading hours
2. **Assumes liquid markets**: May not apply to thinly traded stocks
3. **Historical calibration**: Past volatility may not predict future volatility
4. **No market microstructure**: Ignores bid-ask spreads, transaction costs, slippage
5. **No external events**: Cannot predict mergers, regulatory changes, etc.

### Technical Limitations
1. **Requires internet**: Must download real-time data from Yahoo Finance
2. **Data availability**: Limited to stocks available on Yahoo Finance
3. **Historical data window**: Uses most recent ~500 trading days
4. **No intraday data**: Uses daily closing prices only
5. **Single asset**: Does not support portfolio simulation or correlations between stocks

### Statistical Limitations
1. **Not financial advice**: Simulations are theoretical models, not predictions
2. **Confidence intervals**: More simulations provide better estimates but still subject to model risk
3. **Tail risk**: Extreme events (black swans) may be underestimated
4. **Parameter uncertainty**: Calibrated parameters have estimation error

### Practical Considerations
- **Simulation count**: 10,000+ recommended for stable statistics
- **Time horizon**: Accuracy decreases for longer horizons (>2 years)
- **Volatility regimes**: Model assumes stationary volatility characteristics
- **Market conditions**: Calibrated to current market regime

## Project Structure

```
MonteCarlo/
├── README.md              # This file
├── main.cu                # Entry point, user interaction
├── MonteCarloGPU.h        # Class declaration, data structures
├── MonteCarloGPU.cu       # Implementation (GPU + CPU)
└── CMakeLists.txt         # Build configuration (optional)
```

## Advanced Usage

### High-Performance Configuration
For maximum performance with NVIDIA GPU:
```bash
# Compile with optimizations
nvcc -o monte_carlo main.cu MonteCarloGPU.cu -O3 -std=c++11 -arch=sm_75

# Run with large simulation count
./monte_carlo
# Enter: 1000000 simulations
```

### CPU-Only Optimized Build
For systems without CUDA:
```bash
g++ -o monte_carlo main.cu MonteCarloGPU.cu -O3 -std=c++11 -march=native
```

## References

### Financial Mathematics
- Black, F., & Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities"
- Heston, S. L. (1993). "A Closed-Form Solution for Options with Stochastic Volatility"
- Merton, R. C. (1976). "Option Pricing When Underlying Stock Returns Are Discontinuous"

### Computational Methods
- Glasserman, P. (2003). "Monte Carlo Methods in Financial Engineering"
- Kloeden, P. E., & Platen, E. (1992). "Numerical Solution of Stochastic Differential Equations"

### CUDA Programming
- NVIDIA CUDA C Programming Guide
- Sanders, J., & Kandrot, E. (2010). "CUDA by Example"

---

**Disclaimer**: This software is for educational and research purposes only. It is not financial advice. Stock market investments carry risk, and past performance does not guarantee future results. Always consult with a qualified financial advisor before making investment decisions.