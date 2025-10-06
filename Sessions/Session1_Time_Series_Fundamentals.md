# Session 1: Time Series Fundamentals
## Duration: 2.5 hours
## Prerequisites: Basic Python programming

---

## 🎯 Learning Objectives
By the end of this session, participants will be able to:
- Define and recognize time series data characteristics
- Decompose time series into trend, seasonal, and residual components
- Test for stationarity using statistical methods
- Apply basic preprocessing techniques for temporal data

---

## 📚 Session Outline

### 1.1 What is Time Series Data? (30 minutes)

#### Definition and Characteristics
Time series data consists of observations collected sequentially over time, typically at regular intervals.

**Key Characteristics:**
- **Temporal Ordering**: Data points are ordered chronologically
- **Regular Intervals**: Measurements at consistent time intervals (hourly, daily, monthly)
- **Sequential Dependency**: Current values depend on previous values

#### Examples Across Industries

| Industry | Example Time Series | Frequency | Business Value |
|----------|-------------------|-----------|----------------|
| **Finance** | Stock prices, trading volumes | Intraday/Daily | Portfolio optimization, risk management |
| **Retail** | Sales revenue, customer traffic | Daily/Weekly | Inventory planning, demand forecasting |
| **Energy** | Electricity consumption, power generation | Hourly/Daily | Grid management, capacity planning |
| **Healthcare** | Patient vital signs, hospital admissions | Hourly/Daily | Resource allocation, outbreak prediction |
| **Manufacturing** | Equipment sensor readings, production output | Real-time/Minute | Predictive maintenance, quality control |
| **Transportation** | Traffic flow, ridership numbers | Hourly/Daily | Route optimization, capacity planning |

#### Types of Time Series Data

**1. Univariate vs Multivariate:**
- **Univariate**: Single variable (e.g., temperature readings)
- **Multivariate**: Multiple variables (e.g., weather station data with temp, humidity, wind)

**2. Discrete vs Continuous:**
- **Discrete**: Count data, events (e.g., number of customers per hour)
- **Continuous**: Measurements (e.g., temperature, pressure, voltage)

### 1.2 Time Series Components (45 minutes)

#### Four Main Components

Every time series can be decomposed into four fundamental components:

**1. Trend (T)**
- Long-term movement of the data
- Can be upward, downward, or horizontal
- Spans the entire time period

```python
# Simple trend detection
import pandas as pd
import numpy as np

# Generate time series with linear trend
dates = pd.date_range('2020-01-01', '2023-12-31', freq='M')
trend = np.linspace(100, 300, len(dates))
noise = np.random.normal(0, 20, len(dates))
ts_with_trend = trend + noise

df = pd.DataFrame({'date': dates, 'value': ts_with_trend})
```

**2. Seasonality (S)**
- Regular, repeating patterns
- Fixed time periods (daily, weekly, monthly, yearly)
- Same magnitude of variation

```python
# Seasonal pattern example
def seasonal_pattern(day_of_year):
    """Generate seasonal pattern based on day of year"""
    # Higher in summer, lower in winter
    base_seasonal = 50 * np.sin(2 * np.pi * day_of_year / 365)
    # Weekend vs weekday pattern
    day_of_week = day_of_year % 7
    weekly_effect = 20 if day_of_week >= 5 else 0  # Weekend boost
    return base_seasonal + weekly_effect
```

**3. Cyclic (C)**
- Long-term oscillations
- Not fixed frequency
- Usually 2+ years duration
- Associated with business/economic cycles

**4. Residual/Irregular (I)**
- Random variation ("noise")
- Unexplained component
- What forecasting models try to minimize

#### Decomposition Methods

**1. Additive Model:**
```
Y(t) = Trend(t) + Seasonal(t) + Cyclic(t) + Residual(t)
```
- Used when seasonal variation is constant
- Components add up to the total

**2. Multiplicative Model:**
```
Y(t) = Trend(t) × Seasonal(t) × Cyclic(t) × Residual(t)
```
- Used when seasonal variation changes with level
- Components multiply to give the total

**3. Mixed Models:**
```
Y(t) = [Trend(t) + Cyclic(t)] × Seasonal(t) × Residual(t)
```

### 1.3 Stationarity (45 minutes)

#### Why Stationarity Matters

Stationary time series have statistical properties that don't change over time:
- Constant mean
- Constant variance
- Constant autocorrelation structure

**Non-stationary series are problematic because:**
- Statistical tests assume stationarity
- Forecasting models work better with stationary data
- Makes long-run forecasting possible

#### Testing for Stationarity

**Visual Inspection:**
1. **Plot the time series**: Look for obvious trends/seasonality
2. **Rolling statistics**: Plot rolling mean and variance

```python
# Rolling statistics
def check_stationarity_visual(ts):
    # Calculate rolling statistics
    rolling_mean = ts.rolling(window=12).mean()
    rolling_std = ts.rolling(window=12).std()

    # Plot rolling statistics
    plt.figure(figsize=(12, 8))
    plt.plot(ts, color='blue', label='Original')
    plt.plot(rolling_mean, color='red', label='Rolling Mean')
    plt.plot(rolling_std, color='black', label='Rolling Std')
    plt.legend(loc='best')
    plt.title('Rolling Mean & Standard Deviation')
    plt.show()
```

**Statistical Tests:**

**1. Augmented Dickey-Fuller (ADF) Test**
```python
from statsmodels.tsa.stattools import adfuller

def adf_test(timeseries):
    # Perform Dickey-Fuller test
    result = adfuller(timeseries, autolag='AIC')

    print('ADF Statistic: %f' % result[0])
    print('p-value: %f' % result[1])
    print('Critical Values:')

    for key, value in result[4].items():
        print('\t%s: %.3f' % (key, value))

    if result[1] < 0.05:
        print("✅ Series is stationary")
    else:
        print("❌ Series is non-stationary")
```

**Decision Rules for ADF Test:**
- If p-value < 0.05: Reject null hypothesis (series is stationary)
- If p-value ≥ 0.05: Fail to reject null hypothesis (series is non-stationary)

**2. KPSS Test**
- Tests null hypothesis that series is stationary around a deterministic trend

**3. Phillips-Perron Test**
- Similar to ADF but more robust to serial correlation

#### Making Data Stationary

**1. Differencing**
```python
# First-order differencing
def difference(ts, interval=1):
    diff = ts.diff(interval)
    diff.dropna(inplace=True)
    return diff

# Second-order differencing
stationary_series = difference(difference(original_series))

# Seasonal differencing
seasonal_diff = difference(original_series, interval=12)
```

**2. Log Transformation**
```python
# For multiplicative seasonality or heteroskedasticity
log_transformed = np.log(original_series)
```

**3. Seasonal Differencing**
```python
# Remove seasonal effects
seasonal_diff = original_series.diff(12)  # For monthly data
```

**4. Detrending**
```python
from scipy import signal
# Remove linear trend
detrended = signal.detrend(original_series.values)
```

### 1.4 Data Preprocessing Techniques (30 minutes)

#### Handling Missing Values

**Types of Missing Data:**
- **MAR (Missing At Random)**: Missingness depends on observed data
- **MCAR (Missing Completely At Random)**: No relationship with data
- **MNAR (Missing Not At Random)**: Missingness related to unobserved data

**Common Imputation Methods:**

**1. Forward Fill / Backward Fill**
```python
# Forward fill (use last valid observation)
ts_ffill = ts.fillna(method='ffill')

# Backward fill (use next valid observation)
ts_bfill = ts.fillna(method='bfill')

# Combined forward/backward fill
ts_filled = ts.fillna(method='ffill').fillna(method='bfill')
```

**2. Interpolation**
```python
# Linear interpolation
ts_linear = ts.interpolate(method='linear')

# Polynomial interpolation
ts_polynomial = ts.interpolate(method='polynomial', order=2)

# Spline interpolation
ts_spline = ts.interpolate(method='spline', order=3)
```

**3. Time Series Specific Methods**
```python
from sklearn.impute import KNNImputer

# KNN imputation for time series context
def knn_impute_time_series(ts, n_neighbors=5):
    """Impute using K nearest neighbors considering temporal context"""

    # Create feature matrix with lagged values
    lagged_df = pd.concat([ts.shift(i) for i in range(n_neighbors)], axis=1)
    lagged_df.columns = [f'lag_{i}' for i in range(n_neighbors)]

    # Apply KNN imputation
    imputer = KNNImputer(n_neighbors=n_neighbors)
    imputed = imputer.fit_transform(lagged_df)

    # Extract imputed values for original missing positions
    imputed_ts = ts.copy()
    missing_mask = ts.isna()

    # Fill missing values with imputed values
    for i, is_missing in enumerate(missing_mask):
        if is_missing:
            imputed_ts.iloc[i] = imputed[:, 0][i]  # Use first column (no lag)

    return imputed_ts
```

#### Handling Outliers

**Statistical Methods:**
```python
def detect_outliers_iqr(ts, multiplier=1.5):
    """Detect outliers using IQR method"""
    Q1 = ts.quantile(0.25)
    Q3 = ts.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR

    outliers = (ts < lower_bound) | (ts > upper_bound)
    return outliers

def detect_outliers_zscore(ts, threshold=3):
    """Detect outliers using z-score method"""
    mean = ts.mean()
    std = ts.std()
    z_scores = np.abs((ts - mean) / std)
    outliers = z_scores > threshold
    return outliers
```

#### Resampling and Frequency Conversion

**Upsampling (increasing frequency):**
```python
# Convert daily to hourly (upsampling)
daily_ts = ts.resample('D').mean()  # Ensure daily frequency
hourly_ts = daily_ts.resample('H').interpolate(method='cubic')
```

**Downsampling (decreasing frequency):**
```python
# Convert hourly to daily (downsampling)
daily_ts = hourly_ts.resample('D').mean()
weekly_ts = hourly_ts.resample('W').sum()  # Weekly totals
monthly_ts = hourly_ts.resample('M').mean()  # Monthly averages
```

#### Data Normalization

**1. Min-Max Scaling**
```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
normalized_data = scaler.fit_transform(ts.values.reshape(-1, 1))
normalized_ts = pd.Series(normalized_data.flatten(), index=ts.index)
```

**2. Z-Score Normalization (Standardization)**
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
standardized_data = scaler.fit_transform(ts.values.reshape(-1, 1))
standardized_ts = pd.Series(standardized_data.flatten(), index=ts.index)
```

**3. Robust Scaling (median and IQR)**
```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
robust_data = scaler.fit_transform(ts.values.reshape(-1, 1))
robust_ts = pd.Series(robust_data.flatten(), index=ts.index)
```

---

## 🏆 Key Takeaways

1. **Time Series Components**: Every time series can be decomposed into trend, seasonal, cyclic, and residual components
2. **Stationarity**: Critical property for reliable forecasting - test using ADF and visual inspection
3. **Transformations**: Differencing, logging, and seasonal differencing can convert non-stationary to stationary data
4. **Preprocessing**: Handle missing values, outliers, and normalization before modeling
5. **Temporal Context**: Always preserve chronological order and temporal relationships in analyses

---

## 📝 Practice Exercises

### Exercise 1.1: Visual Exploration
1. Plot a time series dataset and identify visible components
2. Calculate and plot rolling mean and standard deviation
3. Discuss whether the series appears stationary

### Exercise 1.2: Stationarity Testing
1. Implement ADF test function
2. Apply to multiple datasets
3. Interpret p-values and critical values

### Exercise 1.3: Transformations
1. Apply differencing to make a series stationary
2. Compare before and after plots
3. Validate stationarity improvement

### Exercise 1.4: Missing Data Handling
1. Implement different imputation methods
2. Compare effectiveness using root mean square error
3. Discuss trade-offs between methods

---

## 🎯 Next Session Preview
**Session 2: Statistical Forecasting Methods**
- Moving averages and exponential smoothing
- ARIMA model fundamentals
- Model evaluation and diagnostics

---

## 📚 Additional Resources
- [Statsmodels Documentation](https://www.statsmodels.org/stable/tsa.html)
- [Hyndman & Athanasopoulos: "Forecasting: Principles and Practice"](https://otexts.com/fpp3/)
- [Pandas Time Series Documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html)

---

## ❓ Discussion Questions
1. Why is stationarity important for time series modeling?
2. How would you handle missing data in high-frequency trading data?
3. When would you choose additive vs multiplicative decomposition?
4. What are the limitations of visual stationarity tests?
5. How does seasonality differ from cyclic behavior in practice?
