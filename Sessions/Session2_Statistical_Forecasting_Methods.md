# Session 2: Statistical Forecasting Methods
## Duration: 3 hours
## Prerequisites: Session 1 or basic time series knowledge

---

## 🎯 Learning Objectives
By the end of this session, participants will be able to:
- Implement moving averages and exponential smoothing techniques
- Build and interpret ARIMA and SARIMA models
- Evaluate forecasting model performance using appropriate metrics
- Apply model diagnostics and residual analysis

---

## 📚 Session Outline

### 2.1 Moving Averages and Smoothing Techniques (60 minutes)

#### Simple Moving Average (SMA)

**Concept:**
- Calculates average of past n observations
- Smooths short-term fluctuations
- Lags behind actual data by (n-1)/2 periods

**Formula:**
```
SMA(t) = [y(t) + y(t-1) + ... + y(t-n+1)] / n

# For centered moving average (no lag):
SMA_centered(t) = [y(t-k) + ... + y(t) + ... + y(t+k)] / (2k + 1)
```

**Implementation:**
```python
import pandas as pd
import numpy as np

def simple_moving_average(ts, window=3):
    """Calculate simple moving average"""
    return ts.rolling(window=window).mean()

def centered_moving_average(ts, window=3):
    """Calculate centered moving average (no phase shift)"""
    return ts.rolling(window=window, center=True).mean()

# Example usage
sales_data = pd.Series([100, 110, 105, 115, 120, 125, 130, 125, 140, 145])
sma_3 = simple_moving_average(sales_data, window=3)
sma_centered = centered_moving_average(sales_data, window=3)
```

**Pros and Cons:**
✅ *Pros:* Simple to understand and implement, smooths noise
❌ *Cons:* All past observations equally weighted, lag effect

#### Weighted Moving Average (WMA)

**Concept:**
- Recent observations get higher weights
- Reduces lag compared to simple moving average

**Formula:**
```
WMA(t) = [w1*y(t) + w2*y(t-1) + ... + wn*y(t-n+1)] / (w1 + w2 + ... + wn)

# Linear weights example:
WMA(t) = [3*y(t) + 2*y(t-1) + 1*y(t-2)] / 6
```

**Implementation:**
```python
def weighted_moving_average(ts, weights):
    """Calculate weighted moving average"""
    if len(weights) != len(ts) and len(weights) < len(ts):
        # Apply weights to most recent observations
        n = len(weights)
        weighted_sum = sum(w * y for w, y in zip(weights[::-1], ts[-n:]))
        total_weight = sum(weights)
        return weighted_sum / total_weight
    else:
        return np.nan

# Rolling weighted moving average
def rolling_weighted_average(ts, weights):
    """Apply WMA to each window"""
    n = len(weights)
    wma_values = []

    for i in range(len(ts) - n + 1):
        window = ts[i:i+n]
        weighted_sum = sum(w * y for w, y in zip(weights, window))
        wma_values.append(weighted_sum / sum(weights))

    # Pad with NaN for initial values
    result = pd.Series([np.nan] * (n-1) + wma_values, index=ts.index)
    return result

# Example with linearly decreasing weights (recent = more important)
weights = [3, 2, 1]  # Most recent gets weight 3
wma_series = rolling_weighted_average(sales_data, weights)
```

#### Exponential Smoothing

**Single Exponential Smoothing (SES):**
- Single parameter α (smoothing constant)
- Good for data with no trend or seasonality
- Recent observations exponentially more important

**Formula:**
```
S(t) = α*y(t) + (1-α)*S(t-1)
ŷ(t+1) = S(t)

Where:
- S(t) = smoothed value at time t
- y(t) = actual value at time t
- α = smoothing parameter (0 < α < 1)
```

**Implementation:**
```python
def single_exponential_smoothing(ts, alpha=0.3):
    """Single exponential smoothing"""
    smoothed = pd.Series(index=ts.index, dtype=float)
    smoothed.iloc[0] = ts.iloc[0]  # First value remains the same

    for t in range(1, len(ts)):
        smoothed.iloc[t] = alpha * ts.iloc[t] + (1 - alpha) * smoothed.iloc[t-1]

    return smoothed

def forecast_ses(ts, alpha=0.3, steps_ahead=1):
    """Forecast using SES"""
    smoothed = single_exponential_smoothing(ts, alpha)
    last_smoothed = smoothed.iloc[-1]
    forecast = [last_smoothed] * steps_ahead
    return pd.Series(forecast, name='forecast')
```

**Choosing α:**
- α close to 1: More responsive to recent changes, less smoothing
- α close to 0: More smoothing, slower response to changes
- Typical range: 0.1 to 0.3

### 2.2 Double and Triple Exponential Smoothing (45 minutes)

#### Double Exponential Smoothing (Holt's Method)

**For data with trend but no seasonality:**
- Two smoothing equations
- One for level, one for trend

**Formulas:**
```
Level: S(t) = α*y(t) + (1-α)*(S(t-1) + T(t-1))
Trend: T(t) = β*(S(t) - S(t-1)) + (1-β)*T(t-1)
Forecast: ŷ(t+h) = S(t) + h*T(t)

Where:
- S(t) = smoothed level at time t
- T(t) = smoothed trend at time t
- α = level smoothing parameter
- β = trend smoothing parameter
```

**Implementation:**
```python
def double_exponential_smoothing(ts, alpha=0.3, beta=0.1):
    """Holt's double exponential smoothing"""
    smoothed = pd.Series(index=ts.index, dtype=float)
    trend = pd.Series(index=ts.index, dtype=float)

    # Initialize
    smoothed.iloc[0] = ts.iloc[0]
    trend.iloc[0] = ts.iloc[1] - ts.iloc[0]  # Initial trend

    for t in range(1, len(ts)):
        smoothed.iloc[t] = alpha * ts.iloc[t] + (1 - alpha) * (smoothed.iloc[t-1] + trend.iloc[t-1])
        trend.iloc[t] = beta * (smoothed.iloc[t] - smoothed.iloc[t-1]) + (1 - beta) * trend.iloc[t-1]

    return smoothed, trend

def forecast_double_exponential(ts, alpha=0.3, beta=0.1, steps_ahead=5):
    """Forecast using double exponential smoothing"""
    smoothed, trend = double_exponential_smoothing(ts, alpha, beta)

    # Generate forecasts
    last_level = smoothed.iloc[-1]
    last_trend = trend.iloc[-1]

    forecast_values = []
    for h in range(1, steps_ahead + 1):
        forecast_val = last_level + h * last_trend
        forecast_values.append(forecast_val)

    return pd.Series(forecast_values, name='forecast')
```

#### Triple Exponential Smoothing (Holt-Winters Method)

**For data with trend and seasonality:**
- Three smoothing equations
- Level, trend, and seasonal components

**Additive Seasonality Formulas:**
```
Level: S(t) = α*(y(t) - I(t-s)) + (1-α)*(S(t-1) + T(t-1))
Trend: T(t) = β*(S(t) - S(t-1)) + (1-β)*T(t-1)
Seasonal: I(t) = γ*(y(t) - S(t)) + (1-γ)*I(t-s)
Forecast: ŷ(t+h) = S(t) + h*T(t) + I(t+h-s)

Where:
- s = seasonal length (e.g., 12 for monthly data)
- I = seasonal indices
- γ = seasonal smoothing parameter
```

**Implementation:**
```python
def triple_exponential_smoothing(ts, seasonal_periods=12, alpha=0.3, beta=0.1, gamma=0.2):
    """Holt-Winters triple exponential smoothing"""
    n = len(ts)
    s = seasonal_periods

    # Initialize arrays
    level = np.zeros(n)
    trend = np.zeros(n)
    seasonal = np.zeros(n)
    fitted = np.zeros(n)

    # Initial values
    level[0] = ts.iloc[0]
    trend[0] = ts.iloc[1] - ts.iloc[0]  # Initial trend

    # Initial seasonal indices
    for i in range(s):
        seasonal_indices = [ts.iloc[i + j*s] for j in range(min(n//s, 3))]
        seasonal[i] = np.mean(seasonal_indices) - level[0]

    fitted[0] = ts.iloc[0]

    # Main loop
    for t in range(1, min(n, s)):
        # Update level
        level[t] = alpha * (ts.iloc[t] - seasonal[t]) + (1 - alpha) * (level[t-1] + trend[t-1])

        # Update trend
        trend[t] = beta * (level[t] - level[t-1]) + (1 - beta) * trend[t-1]

        # Update seasonal
        seasonal[t] = gamma * (ts.iloc[t] - level[t]) + (1 - gamma) * seasonal[t-s] if t >= s else seasonal[t]

        # Fitted value
        fitted[t] = level[t] + trend[t] + seasonal[t]

    # Continue for remaining values
    for t in range(s, n):
        level[t] = alpha * (ts.iloc[t] - seasonal[t-s]) + (1 - alpha) * (level[t-1] + trend[t-1])
        trend[t] = beta * (level[t] - level[t-1]) + (1 - beta) * trend[t-1]
        seasonal[t] = gamma * (ts.iloc[t] - level[t]) + (1 - gamma) * seasonal[t-s]
        fitted[t] = level[t] + trend[t] + seasonal[t]

    return pd.Series(fitted, index=ts.index), pd.Series(level, index=ts.index), \
           pd.Series(trend, index=ts.index), pd.Series(seasonal, index=ts.index)
```

### 2.3 ARIMA and Seasonal ARIMA Models (75 minutes)

#### Autoregressive (AR) Models

**Concept:**
- Current value depends on past values (autoregression)
- Order p specifies number of lagged terms

**Formula:**
```
AR(p): y(t) = μ + φ1*y(t-1) + φ2*y(t-2) + ... + φp*y(t-p) + ε(t)

Where:
- μ = constant (mean)
- φi = autoregressive parameters
- ε(t) = white noise error
```

**Implementation:**
```python
from statsmodels.tsa.arima.model import ARIMA

# AR(1) model
model_ar1 = ARIMA(data, order=(1, 0, 0))
results_ar1 = model_ar1.fit()
print(results_ar1.summary())

# AR(2) model
model_ar2 = ARIMA(data, order=(2, 0, 0))
results_ar2 = model_ar2.fit()
print(results_ar2.summary())
```

#### Moving Average (MA) Models

**Concept:**
- Current value depends on past forecast errors
- Order q specifies number of lagged error terms

**Formula:**
```
MA(q): y(t) = μ + ε(t) + θ1*ε(t-1) + θ2*ε(t-2) + ... + θq*ε(t-q)

Where:
- θi = moving average parameters
- ε(t-i) = error terms at previous times
```

#### Integration (I) Component

**Concept:**
- Differencing to achieve stationarity
- Order d specifies number of differences needed

**Types of Differencing:**
```python
# First-order differencing (d=1)
diff_1 = data.diff().dropna()
diff_1_stationary = check_stationarity(diff_1)

# Second-order differencing (d=2)
diff_2 = data.diff().diff().dropna()
diff_2_stationary = check_stationarity(diff_2)

# Seasonal differencing (for SARIMA)
seasonal_diff = data.diff(12).dropna()  # Assuming monthly data
seasonal_diff_stationary = check_stationarity(seasonal_diff)
```

#### Complete ARIMA(p,d,q) Model

**Implementation:**
```python
# General ARIMA model
def fit_arima_model(data, p=1, d=1, q=1):
    """Fit ARIMA model and return results"""

    # Create and fit ARIMA model
    model = ARIMA(data, order=(p, d, q))
    results = model.fit()

    # Print model summary
    print("ARIMA Model Summary:")
    print("=" * 50)
    print(results.summary())

    return results

# Example usage
air_passengers_data = load_air_passengers_data()  # Monthly airline passengers
results = fit_arima_model(air_passengers_data, p=1, d=1, q=1)
```

#### Seasonal ARIMA (SARIMA) Models

**SARIMA(p,d,q)(P,D,Q,s) Model:**
- Adds seasonal components to ARIMA
- s = seasonal period (e.g., 12 for monthly data)

**Complete Formula:**
```
SARIMA: (1-φ1B-...-φpB^p)(1-Φ1B^s-...-ΦPB^{sP})(1-B)^d(1-B^s)^D y(t) =
         (1+θ1B+...+θqB^q)(1+Θ1B^s+...+ΘQB^{sQ}) ε(t)

Where:
- P, D, Q = seasonal orders
- s = seasonal period
- Other terms as ARIMA
```

**Implementation:**
```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

def fit_sarima_model(data, order=(1,1,1), seasonal_order=(1,1,1,12)):
    """Fit SARIMA model"""

    # Create SARIMA model
    model = SARIMAX(data,
                   order=order,
                   seasonal_order=seasonal_order,
                   enforce_stationarity=False,
                   enforce_invertibility=False)

    results = model.fit(disp=False)
    print(results.summary())

    return results

# Example: Monthly sales data with yearly seasonality
monthly_sales = load_monthly_sales_data()
sarima_results = fit_sarima_model(monthly_sales,
                                 order=(1, 1, 1),
                                 seasonal_order=(1, 1, 1, 12))
```

#### Model Parameter Selection

**ACF and PACF Analysis:**
```python
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt

def analyze_acf_pacf(data, lags=20):
    """Plot ACF and PACF to help determine ARIMA parameters"""

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # ACF plot
    plot_acf(data, lags=lags, ax=ax1)
    ax1.set_title('Autocorrelation Function (ACF)')

    # PACF plot
    plot_pacf(data, lags=lags, ax=ax2)
    ax2.set_title('Partial Autocorrelation Function (PACF)')

    plt.tight_layout()
    plt.show()

# Rules of thumb for parameter selection:
# - AR(p): PACF cuts off after lag p
# - MA(q): ACF cuts off after lag q
# - ARMA(p,q): Both tail off gradually
analyze_acf_pacf(stationary_data, lags=30)
```

**Automatic Parameter Selection:**
```python
import pmdarima as pm

def auto_arima(data, seasonal=True, m=12):
    """Automatically find best ARIMA parameters"""

    # Fit auto ARIMA
    auto_model = pm.auto_arima(data,
                              seasonal=seasonal,
                              m=m,  # Seasonal period
                              trace=True,  # Print search progress
                              error_action='ignore',
                              suppress_warnings=True,
                              stepwise=True)

    print(auto_model.summary())
    return auto_model

# Usage
best_model = auto_arima(time_series_data, seasonal=True, m=12)
forecast = best_model.predict(n_periods=12)
```

### 2.4 Model Evaluation and Diagnostics (45 minutes)

#### Forecasting Accuracy Metrics

**1. Scale-dependent metrics:**

**Mean Absolute Error (MAE):**
```python
def mean_absolute_error(actual, predicted):
    """Calculate Mean Absolute Error"""
    return np.mean(np.abs(actual - predicted))

mae = mean_absolute_error(test_actual, test_predicted)
print(f"MAE: {mae:.2f}")
```

**Mean Squared Error (MSE):**
```python
def mean_squared_error(actual, predicted):
    """Calculate Mean Squared Error"""
    return np.mean((actual - predicted) ** 2)

mse = mean_squared_error(test_actual, test_predicted)
print(f"MSE: {mse:.2f}")
```

**Root Mean Squared Error (RMSE):**
```python
def root_mean_squared_error(actual, predicted):
    """Calculate Root Mean Squared Error"""
    return np.sqrt(mean_squared_error(actual, predicted))

rmse = root_mean_squared_error(test_actual, test_predicted)
print(f"RMSE: {rmse:.2f}")
```

**2. Percentage-based metrics:**

**Mean Absolute Percentage Error (MAPE):**
```python
def mean_absolute_percentage_error(actual, predicted):
    """Calculate Mean Absolute Percentage Error"""
    return np.mean(np.abs((actual - predicted) / actual)) * 100

mape = mean_absolute_percentage_error(test_actual, test_predicted)
print(f"MAPE: {mape:.2f}%")
```

**Symmetric Mean Absolute Percentage Error (sMAPE):**
```python
def symmetric_mean_absolute_percentage_error(actual, predicted):
    """Calculate Symmetric MAPE (handles zero values better)"""
    denominator = (np.abs(actual) + np.abs(predicted)) / 2
    return np.mean(np.abs(actual - predicted) / denominator) * 100

smape = symmetric_mean_absolute_percentage_error(test_actual, test_predicted)
print(f"sMAPE: {smape:.2f}%")
```

#### Residual Analysis

**White Noise Test (Ljung-Box):**
```python
from statsmodels.stats.diagnostic import acorr_ljungbox

def test_residuals_white_noise(residuals, lags=10):
    """Test if residuals are white noise (no autocorrelation)"""

    # Ljung-Box test
    lb_test = acorr_ljungbox(residuals, lags=lags)

    print("Ljung-Box Test Results:")
    print("=" * 40)
    print(f"Test statistic: {lb_test['lb_stat'].iloc[-1]:.2f}")
    print(f"p-value: {lb_test['lb_pvalue'].iloc[-1]:.4f}")

    if lb_test['lb_pvalue'].iloc[-1] > 0.05:
        print("✅ Residuals appear to be white noise")
    else:
        print("❌ Residuals show autocorrelation")

    return lb_test

# Test model residuals
residuals_white = test_residuals_white_noise(model_results.resid)
```

**Normality Tests:**
```python
from statsmodels.stats.diagnostic import normal_ad
from scipy import stats

def check_residual_normality(residuals):
    """Check if residuals are normally distributed"""

    # Shapiro-Wilk test for normality
    shapiro_stat, shapiro_p = stats.shapiro(residuals.dropna())

    print("Residual Normality Tests:")
    print("=" * 40)
    print(f"Shapiro-Wilk p-value: {shapiro_p:.4f}")

    if shapiro_p > 0.05:
        print("✅ Residuals appear normally distributed")
    else:
        print("❌ Residuals are not normally distributed")

    # Q-Q plot
    plt.figure(figsize=(10, 6))
    stats.probplot(residuals.dropna(), dist="norm", plot=plt)
    plt.title("Q-Q Plot of Residuals")
    plt.show()

    return shapiro_p

normality_check = check_residual_normality(model_results.resid)
```

**Residual Autocorrelation Plot:**
```python
from statsmodels.graphics.tsaplots import plot_acf

def plot_residual_acf(residuals, lags=20):
    """Plot autocorrelation function of residuals"""

    plt.figure(figsize=(10, 6))
    plot_acf(residuals, lags=lags, alpha=0.05)
    plt.title("Residual Autocorrelation Function")
    plt.show()

plot_residual_acf(model_results.resid, lags=20)
```

#### Model Comparison and Selection

**Information Criteria:**
```python
def compare_arima_models(data, parameter_combinations):
    """Compare different ARIMA model specifications"""

    results = []
    best_aic = float('inf')
    best_model = None

    for params in parameter_combinations:
        try:
            p, d, q = params
            model = ARIMA(data, order=(p, d, q))
            fitted = model.fit()

            # Calculate metrics
            aic = fitted.aic
            bic = fitted.bic

            results.append({
                'p': p, 'd': d, 'q': q,
                'AIC': aic, 'BIC': bic,
                'log_like': fitted.llf
            })

            # Keep track of best model
            if aic < best_aic:
                best_aic = aic
                best_model = fitted

        except:
            print(f"Failed to fit ARIMA({p},{d},{q})")
            continue

    # Display results
    results_df = pd.DataFrame(results).sort_values('AIC')
    print("Model Comparison Results:")
    print("=" * 60)
    print(results_df)

    return results_df, best_model

# Example parameter grid
param_grid = [(p, d, q) for p in range(3) for d in range(2) for q in range(3)]
comparison_results, best_fit = compare_arima_models(time_series_data, param_grid)
```

**Cross-Validation for Time Series:**
```python
from sklearn.model_selection import TimeSeriesSplit

def time_series_cross_validation(data, model_func, n_splits=5):
    """Perform time series cross-validation"""

    tscv = TimeSeriesSplit(n_splits=n_splits)

    cv_scores = []

    for train_idx, test_idx in tscv.split(data):
        train_data = data.iloc[train_idx]
        test_data = data.iloc[test_idx]

        # Fit model on training data
        model = model_func(train_data)
        fitted = model.fit()

        # Forecast on test data
        forecast = fitted.forecast(steps=len(test_data))

        # Calculate error
        rmse_score = root_mean_squared_error(test_data, forecast)
        cv_scores.append(rmse_score)

    # Average CV score
    avg_cv_score = np.mean(cv_scores)
    std_cv_score = np.std(cv_scores)

    print(f"Cross-Validation RMSE: {avg_cv_score:.2f} (±{std_cv_score:.2f})")

    return cv_scores

# Usage
def arima_model_factory(data):
    return ARIMA(data, order=(1, 1, 1))

cv_scores = time_series_cross_validation(time_series_data, arima_model_factory)
```

---

## 🏆 Key Takeaways

1. **Smoothing Methods**: Simple techniques like exponential smoothing provide quick forecasting with tunable parameters
2. **ARIMA Models**: Powerful framework combining autoregression, differencing, and moving averages
3. **Seasonal Models**: SARIMA extends ARIMA to handle seasonal patterns
4. **Model Diagnostics**: Comprehensive evaluation using multiple metrics and residual analysis
5. **Parameter Selection**: ACF/PACF analysis and information criteria guide model specification

---

## 📝 Practice Exercises

### Exercise 2.1: Moving Average Methods
1. Implement SMA and WMA for stock price data
2. Compare forecast accuracy across different window sizes
3. Visualize lag effects and smoothing properties

### Exercise 2.2: Exponential Smoothing
1. Apply SES to sales data with different α values
2. Compare MAE and RMSE for different smoothing parameters
3. Implement Holt's method and evaluate improvement

### Exercise 2.3: ARIMA Model Development
1. Analyze ACF/PACF plots for parameter selection
2. Fit ARIMA models to airline passenger data
3. Compare fitted values with actual observations

### Exercise 2.4: Model Evaluation
1. Calculate multiple accuracy metrics for different models
2. Perform residual diagnostics and whiteness tests
3. Conduct time series cross-validation

---

## 🎯 Next Session Preview
**Session 3: Machine Learning for Forecasting**
- Regression-based approaches
- Ensemble methods and XGBoost
- Deep learning for time series
- ML vs statistical method comparisons

---

## 📚 Additional Resources
- [NIST Handbook of Statistical Methods](https://www.itl.nist.gov/div898/handbook/)
- [ARIMA Wikipedia](https://en.wikipedia.org/wiki/Autoregressive_integrated_moving_average)
- [Statsmodels ARIMA Examples](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_arima_inflation.html)

---

## ❓ Discussion Questions
1. When would you choose exponential smoothing over ARIMA models?
2. How do you determine the optimal smoothing parameter α?
3. What are the implications of overfitting an ARIMA model?
4. How does seasonality affect model parameter selection?
5. What are the limitations of using MAE for forecast evaluation?
