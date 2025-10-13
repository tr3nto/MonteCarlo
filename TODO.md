# Monte Carlo Simulation - Parameter Estimation Improvements

This document outlines improvements to make the Monte Carlo simulation more realistic by addressing parameter estimation simplifications identified in `parameter_estimation_simplifications.txt`.

## Overview

Currently, the simulation uses clever heuristics and proxies for parameter estimation rather than rigorous statistical methods. While fast and robust, these simplifications reduce realism. This TODO tracks work to implement more sophisticated parameter estimation.

---

## 1. Market Beta Estimation

**Current State**: Hardcoded to `beta = 1.0` (assumes stock moves exactly with market)

**Location**: `MonteCarloGPU.cu:592` in `calibrateEnhancedParameters()`

**What to Implement**:
- [ ] Add functionality to download market index data (e.g., S&P 500, ^GSPC)
- [ ] Implement linear regression: `stock_returns = alpha + beta * market_returns + epsilon`
- [ ] Calculate beta from regression slope coefficient
- [ ] Handle edge cases (insufficient market data, API failures)

**Impact**: Critical - Beta determines systematic risk exposure. Tech stocks often have beta > 1, utilities < 1.

---

## 2. Idiosyncratic Volatility Calculation

**Current State**: Derived algebraically from total volatility using assumed market correlation of 0.7

**Location**: `MonteCarloGPU.cu:594` in `calibrateEnhancedParameters()`

**What to Implement**:
- [ ] After beta regression, extract residuals (unexplained component of returns)
- [ ] Calculate standard deviation of residuals = true idiosyncratic volatility
- [ ] Replace formula-based approximation with regression-based calculation

**Impact**: High - Idiosyncratic volatility represents stock-specific risk independent of market.

---

## 3. Heston Kappa Estimation (Mean Reversion Speed)

**Current State**: Hardcoded to `kappa = 2.0`

**Location**: `MonteCarloGPU.cu:559` in `calibrateEnhancedParameters()`

**What to Implement**:
- [ ] Create rolling volatility time series (already partially done for xi calculation)
- [ ] Implement autocorrelation function (ACF) analysis on volatility series
- [ ] Estimate kappa from ACF decay rate: `kappa ≈ -log(ACF(lag=1)) * 252`
- [ ] Validate against reasonable bounds (typically 0.5 to 5.0)

**Impact**: High - Kappa controls how quickly volatility shocks dissipate. Critical for multi-period forecasts.

---

## 4. Heston Rho Estimation (Leverage Effect)

**Current State**: Hardcoded to `rho = -0.5` (assumes negative correlation between returns and volatility)

**Location**: `MonteCarloGPU.cu:562` in `calibrateEnhancedParameters()`

**What to Implement**:
- [ ] Calculate changes in realized volatility between periods
- [ ] Compute correlation between daily returns and simultaneous volatility changes
- [ ] Use empirical correlation as rho estimate
- [ ] Alternative: Use lagged correlation (return_t vs vol_change_{t+1})

**Impact**: Medium-High - Rho captures the leverage effect (volatility rises when prices fall). Important for downside risk modeling.

---

## 5. Heston Theta Estimation (Long-term Variance)

**Current State**: Set to overall historical variance `theta = sigma^2`

**Location**: `MonteCarloGPU.cu:560` in `calibrateEnhancedParameters()`

**What to Implement**:
- [ ] Consider using median or trimmed mean of realized variance series
- [ ] Implement weighted average favoring more recent variance observations
- [ ] For advanced approach: Estimate jointly with other Heston parameters via MLE

**Impact**: Medium - Theta is the long-run variance target. Current approximation is reasonable but could be refined.

---

## 6. Heston Xi Estimation (Vol-of-Vol)

**Current State**: Calculated as `std(rolling_volatility) * 2.0` (proxy-based heuristic)

**Location**: `MonteCarloGPU.cu:556-561` in `calibrateEnhancedParameters()`

**Status**: ✓ Current method is reasonably good

**Optional Improvements**:
- [ ] Experiment with different rolling window sizes
- [ ] Consider using GARCH models to extract vol-of-vol
- [ ] For advanced approach: Estimate jointly via MLE

**Impact**: Low-Medium - Current proxy method is already quite good.

---

## 7. Jump Detection Improvements

**Current State**: Heuristic threshold of 3σ defines a "jump"

**Location**: `MonteCarloGPU.cu:570-579` in `calibrateEnhancedParameters()`

**What to Implement**:
- [ ] Implement Barndorff-Nielsen-Shephard (BNS) jump test
- [ ] Alternative: Use Lee-Mykland jump test
- [ ] Make threshold adaptive based on statistical significance tests
- [ ] Consider separating positive vs negative jumps (asymmetric)

**Impact**: Medium - More robust jump detection improves tail risk modeling. Current 3σ rule is reasonable but arbitrary.

---

## 8. Joint Parameter Estimation (Advanced)

**Current State**: Each parameter estimated separately using heuristics

**Location**: Entire `calibrateEnhancedParameters()` function

**What to Implement**:
- [ ] Create new function `calibrateHestonMLE()` for Maximum Likelihood Estimation
- [ ] Implement objective function: log-likelihood of observed returns given Heston model
- [ ] Use numerical optimization (e.g., Nelder-Mead, L-BFGS-B) to find optimal parameters
- [ ] Handle convergence failures gracefully (fall back to heuristic method)
- [ ] Add user option to choose "fast heuristic" vs "rigorous MLE" calibration

**Impact**: High (if implemented well) - Joint estimation finds parameters that best explain the data as a whole, but computationally expensive and may fail to converge.

---

## Implementation Strategy

### Phase 1: Market-Based Parameters (Highest Priority)
1. Beta estimation via market regression
2. True idiosyncratic volatility from regression residuals

**Rationale**: These require external data but are straightforward to implement and have high impact.

### Phase 2: Volatility Dynamics
3. Kappa estimation from ACF
4. Rho estimation from return-volatility correlation

**Rationale**: These use existing stock data and significantly improve volatility modeling realism.

### Phase 3: Refinements
5. Improved jump detection
6. Theta refinement

**Rationale**: Lower priority - current methods are reasonable approximations.

### Phase 4: Advanced (Optional)
7. Joint MLE calibration

**Rationale**: High complexity, high benefit. Only if other phases complete successfully.

---

## Technical Considerations

### New Dependencies/Utilities Needed
- [ ] Linear regression implementation (for beta)
- [ ] Autocorrelation function calculation (for kappa)
- [ ] Rolling correlation calculation (for rho)
- [ ] Statistical jump tests (BNS or Lee-Mykland)
- [ ] Numerical optimization library (for MLE) - consider using existing C++ libraries

### Code Organization
- [ ] Consider creating `StatisticalUtils.h/.cu` for regression/estimation functions
- [ ] Add `MarketDataDownloader` class/functions for index data retrieval
- [ ] Maintain backward compatibility: keep heuristic method as fallback/quick mode

### GPU Considerations
- Parameter calibration happens on CPU before simulation
- No changes needed to GPU kernel code
- Both `runSimulationGPU()` and `runSimulationParallel()` use same calibrated parameters

### Testing Strategy
- [ ] Create test cases with known parameter values
- [ ] Compare heuristic vs rigorous estimates on real stock data
- [ ] Validate that simulated paths have similar statistical properties to historical data
- [ ] Backtest: Check if actual future prices fall within predicted confidence intervals

---

## User Experience Enhancements

### Configuration Options
- [ ] Add command-line flag: `--calibration-mode [fast|rigorous]`
- [ ] Display which calibration method is being used
- [ ] Show parameter estimation confidence/quality metrics

### Output Improvements
- [ ] Display estimated parameters with explanations
- [ ] Show comparison: "Historical beta vs market: 1.35 (estimated) vs 1.0 (previous default)"
- [ ] Add parameter sensitivity analysis option

---

## References

- Heston Model: Heston, S. L. (1993). "A Closed-Form Solution for Options with Stochastic Volatility"
- Jump Detection: Barndorff-Nielsen, O. E., & Shephard, N. (2006). "Econometrics of Testing for Jumps in Financial Economics"
- Beta Estimation: Standard CAPM regression methodology
- MLE for Heston: Aït-Sahalia, Y., & Kimmel, R. (2007). "Maximum Likelihood Estimation of Stochastic Volatility Models"

---

## Notes

**Why Keep Heuristics?**
The current heuristic approach is valuable:
- Fast and always produces reasonable parameters
- No external dependencies (no market data needed for beta)
- Robust (never fails due to convergence issues)
- Good enough for many use cases

**Recommendation**: Implement rigorous methods but keep heuristics as:
1. Fallback when rigorous methods fail
2. "Quick mode" option for users who want speed
3. Initial guess for MLE optimization

---

Last Updated: 2025-10-10
