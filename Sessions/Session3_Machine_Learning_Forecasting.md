# Session 3: Machine Learning for Time Series Forecasting
## Duration: 3 hours
## Prerequisites: Sessions 1-2, basic machine learning concepts

---

## 🎯 Learning Objectives
By the end of this session, participants will be able to:
- Apply regression-based approaches to time series forecasting
- Implement ensemble methods like Random Forest and XGBoost
- Compare ML approaches with traditional statistical methods
- Handle feature engineering for temporal data

---

## 📚 Session Outline

### 3.1 Regression-Based Forecasting (60 minutes)

#### Direct vs Recursive Forecasting Strategies

**1. Direct Multi-step Forecasting:**
- Train separate models for each forecast horizon
- No error accumulation but requires multiple models

**2. Recursive Single-step Forecasting:**
- Use model predictions as input for next steps
- Error accumulation but single model approach

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

def create_time_series_features(ts, lag_features=5, rolling_features=3):
    """Create features for time series regression"""

    # Lag features
    df = pd.DataFrame()
    for lag in range(1, lag_features + 1):
        df[f'lag_{lag}'] = ts.shift(lag)

    # Rolling statistics
    df['rolling_mean_3'] = ts.shift(1).rolling(window=rolling_features).mean()
    df['rolling_std_3'] = ts.shift(1).rolling(window=rolling_features).std()
    df['rolling_min_3'] = ts.shift(1).rolling(window=rolling_features).min()
    df['rolling_max_3'] = ts.shift(1).rolling(window=rolling_features).max()

    # Target variable (next value)
    df['target'] = ts

    return df.dropna()

def direct_multistep_forecast(ts, horizons=[1, 3, 7], test_size=0.2):
    """Direct multi-step forecasting"""

    models = {}
    predictions = {}

    for horizon in horizons:
        # Create shifted target for this horizon
        X = create_time_series_features(ts, lag_features=5)
        y = ts.shift(-horizon).dropna()

        # Align datasets
        common_index = X.index.intersection(y.index)
        X_aligned = X.loc[common_index]
        y_aligned = y.loc[common_index]

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_aligned, y_aligned, test_size=test_size, shuffle=False
        )

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predictions
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        models[horizon] = model
        predictions[horizon] = {
            'train_pred': train_pred,
            'test_pred': test_pred,
            'y_train': y_train,
            'y_test': y_test
        }

    return models, predictions

# Usage
horizons = [1, 3, 7]
models, predictions = direct_multistep_forecast(sales_data, horizons=horizons)
```

#### Feature Engineering for Time Series

**Date-Time Features:**
```python
def create_datetime_features(df, datetime_col='date'):
    """Extract useful features from datetime column"""

    df = df.copy()
    dt_col = pd.to_datetime(df[datetime_col])

    # Basic components
    df['year'] = dt_col.dt.year
    df['month'] = dt_col.dt.month
    df['day'] = dt_col.dt.day
    df['day_of_week'] = dt_col.dt.dayofweek
    df['day_of_year'] = dt_col.dt.dayofyear
    df['week_of_year'] = dt_col.dt.isocalendar().week
    df['quarter'] = dt_col.dt.quarter

    # Cyclic encoding (sine/cosine transformation)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)

    return df

# Example
sales_with_features = create_datetime_features(sales_df, datetime_col='date')
```

**Rolling and Exponential Features:**
```python
def create_rolling_features(ts, windows=[7, 14, 30]):
    """Create rolling statistics features"""

    df = pd.DataFrame(index=ts.index)

    for window in windows:
        # Basic rolling statistics
        df[f'rolling_mean_{window}'] = ts.rolling(window=window).mean()
        df[f'rolling_std_{window}'] = ts.rolling(window=window).std()
        df[f'rolling_min_{window}'] = ts.rolling(window=window).min()
        df[f'rolling_max_{window}'] = ts.rolling(window=window).max()

        # Rate of change features
        df[f'rolling_mean_pct_change_{window}'] = ts.rolling(window=window).mean().pct_change()
        df[f'rolling_std_pct_change_{window}'] = ts.rolling(window=window).std().pct_change()

    return df.dropna()

def create_exponential_features(ts, spans=[7, 14, 30]):
    """Create exponentially weighted features"""

    df = pd.DataFrame(index=ts.index)

    for span in spans:
        # Exponentially weighted statistics
        df[f'exp_mean_{span}'] = ts.ewm(span=span).mean()
        df[f'exp_std_{span}'] = ts.ewm(span=span).std()

        # Volatility measures
        df[f'exp_volatility_{span}'] = ts.ewm(span=span).std() / ts.ewm(span=span).mean()

    return df.dropna()
```

#### External Features Integration

**Weather Data Integration:**
```python
def create_weather_features(weather_data, target_dates):
    """Create weather-related features"""

    df = pd.DataFrame(index=target_dates)
    weather_aligned = weather_data.reindex(target_dates, method='ffill')

    # Temperature features
    df['temp_current'] = weather_aligned['temperature']
    df['temp_rolling_mean_3'] = weather_aligned['temperature'].rolling(3).mean()
    df['temp_rolling_mean_7'] = weather_aligned['temperature'].rolling(7).mean()

    # Precipitation features
    df['precip_current'] = weather_aligned['precipitation']
    df['precip_rolling_sum_3'] = weather_aligned['precipitation'].rolling(3).sum()
    df['precip_rolling_sum_7'] = weather_aligned['precipitation'].rolling(7).sum()

    # Humidity features
    df['humidity_current'] = weather_aligned['humidity']
    df['humidity_rolling_mean_3'] = weather_aligned['humidity'].rolling(3).mean()

    # Weather conditions (categorical encoding)
    weather_dummies = pd.get_dummies(weather_aligned['weather_condition'], prefix='weather')
    df = pd.concat([df, weather_dummies], axis=1)

    return df.dropna()

# Example usage
weather_features = create_weather_features(weather_df, sales_df.index)
sales_with_weather = pd.concat([sales_df, weather_features], axis=1)
```

### 3.2 Ensemble Methods (60 minutes)

#### Random Forest for Time Series

**Advantages:**
- Handles non-linear relationships
- Built-in feature importance
- Robust to outliers and overfitting
- No need for data stationarity

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

def train_random_forest_timeseries(X, y, param_grid=None, cv_splits=5):
    """Train Random Forest for time series forecasting"""

    # Default parameter grid
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }

    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=cv_splits)

    # Grid search with time series CV
    rf_model = RandomForestRegressor(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        rf_model, param_grid, cv=tscv,
        scoring='neg_mean_squared_error', n_jobs=-1
    )

    # Fit grid search
    grid_search.fit(X, y)

    # Best model
    best_rf = grid_search.best_estimator_

    print("Best RF Parameters:", grid_search.best_params_)
    print("Best CV Score:", -grid_search.best_score_)

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_rf.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10))

    return best_rf, feature_importance, grid_search.cv_results_

# Usage
rf_model, feature_imp, cv_results = train_random_forest_timeseries(X_train, y_train)
```

#### Gradient Boosting Machines (XGBoost)

**Benefits:**
- Excellent predictive performance
- Handles missing values automatically
- Built-in regularization
- Feature importance analysis

```python
import xgboost as xgb
from xgboost import XGBRegressor

def train_xgboost_timeseries(X_train, y_train, X_test=None, y_test=None):
    """Train XGBoost model for time series forecasting"""

    # Initialize model with time series-friendly parameters
    xgb_model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0,
        reg_alpha=0.1,  # L1 regularization
        reg_lambda=1,   # L2 regularization
        random_state=42,
        n_jobs=-1,

        # Time series specific early stopping
        early_stopping_rounds=50 if X_test is not None else None,
        eval_metric='rmse' if X_test is not None else None
    )

    # Train with or without validation
    if X_test is not None:
        eval_set = [(X_train, y_train), (X_test, y_test)]
        xgb_model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )

        # Early stopping based on test set
        print(f"Best iteration: {xgb_model.best_iteration}")
        print(f"Best score: {xgb_model.best_score}")

    else:
        xgb_model.fit(X_train, y_train)

    # Feature importance
    importance_data = pd.DataFrame({
        'feature': X_train.columns,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False)

    return xgb_model, importance_data

# Usage
xgb_model, xgb_importance = train_xgboost_timeseries(X_train, y_train, X_test, y_test)
```

#### LightGBM (Microsoft LightGBM)

**Advantages over XGBoost:**
- Faster training on large datasets
- Better accuracy in many cases
- Lower memory usage
- Built-in categorical feature support

```python
import lightgbm as lgb
from lightgbm import LGBMRegressor

def train_lightgbm_timeseries(X_train, y_train, X_test=None, y_test=None):
    """Train LightGBM model for time series forecasting"""

    # Initialize model
    lgb_model = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1,
        random_state=42,
        n_jobs=-1,

        # Time series specific parameters
        verbosity=-1  # Reduce output
    )

    # Train with or without validation
    if X_test is not None:
        eval_set = [(X_test, y_test)]
        lgb_model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=50,
            verbose=False
        )
    else:
        lgb_model.fit(X_train, y_train)

    # Feature importance
    importance_data = pd.DataFrame({
        'feature': X_train.columns,
        'importance': lgb_model.feature_importances_
    }).sort_values('importance', ascending=False)

    return lgb_model, importance_data

# Usage
lgb_model, lgb_importance = train_lightgbm_timeseries(X_train, y_train, X_test, y_test)
```

#### Ensemble Model Combination

**Simple Averaging:**
```python
def ensemble_average_predictions(models, X_data):
    """Simple averaging of multiple model predictions"""

    predictions = []
    for model in models:
        pred = model.predict(X_data)
        predictions.append(pred)

    # Average predictions
    ensemble_pred = np.mean(predictions, axis=0)

    return ensemble_pred

# Usage with multiple models
models = [rf_model, xgb_model, lgb_model]
ensemble_predictions = ensemble_average_predictions(models, X_test)
```

**Weighted Averaging Based on Performance:**
```python
def weighted_ensemble_predictions(models, X_data, weights=None):
    """Weighted average based on model performance"""

    if weights is None:
        # Equal weights by default
        weights = np.ones(len(models)) / len(models)

    predictions = []
    for model in models:
        pred = model.predict(X_data)
        predictions.append(pred)

    # Weighted average
    weighted_pred = np.average(predictions, axis=0, weights=weights)

    return weighted_pred

# Performance-based weights (inverse of RMSE)
# weights = [1/rmse_rf, 1/rmse_xgb, 1/rmse_lgb]
# weights = weights / np.sum(weights)  # Normalize
# ensemble_predictions = weighted_ensemble_predictions(models, X_test, weights)
```

### 3.3 Evaluation and Model Comparison (45 minutes)

#### ML-Specific Metrics

**Regression Metrics:**
```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def calculate_forecast_metrics(y_true, y_pred):
    """Calculate comprehensive forecasting metrics"""

    metrics = {}

    # Basic metrics
    metrics['MAE'] = mean_absolute_error(y_true, y_pred)
    metrics['MSE'] = mean_squared_error(y_true, y_pred)
    metrics['RMSE'] = np.sqrt(mean_squared_error(y_true, y_pred))
    metrics['R2_Score'] = r2_score(y_true, y_pred)

    # Percentage errors (handle zero values)
    epsilon = np.finfo(np.float64).eps
    y_true_safe = np.maximum(y_true, epsilon)

    metrics['MAPE'] = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100
    metrics['SMAPE'] = np.mean(2 * np.abs(y_true - y_pred) /
                              (np.abs(y_true) + np.abs(y_pred) + epsilon)) * 100

    # Additional metrics
    metrics['Median_Absolute_Error'] = np.median(np.abs(y_true - y_pred))

    # Forecast bias
    metrics['Mean_Error'] = np.mean(y_true - y_pred)  # Should be close to zero

    return metrics

# Usage
all_metrics = calculate_forecast_metrics(y_test, predictions)
for metric, value in all_metrics.items():
    print(f"{metric}: {value:.4f}")
```

#### Cross-Validation for Time Series

**Time Series Split:**
```python
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

def time_series_cross_validation(model, X, y, n_splits=5, metric='rmse'):
    """Time series cross-validation"""

    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv_scores = []

    fold = 1
    for train_idx, test_idx in tscv.split(X):
        # Split data
        X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
        y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]

        # Train model
        model_clone = model.__class__(**model.get_params())  # Clone model
        model_clone.fit(X_train_fold, y_train_fold)

        # Predict and score
        predictions = model_clone.predict(X_test_fold)

        if metric == 'rmse':
            score = np.sqrt(mean_squared_error(y_test_fold, predictions))
        elif metric == 'mae':
            score = mean_absolute_error(y_test_fold, predictions)
        else:
            score = mean_squared_error(y_test_fold, predictions)

        cv_scores.append(score)
        print(".2f")
        fold += 1

    # Return average and std
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)

    print(".2f"
    return cv_scores, cv_mean, cv_std

# Usage
rf_cv_scores, rf_mean, rf_std = time_series_cross_validation(rf_model, X, y, n_splits=5)
```

**Rolling Forecast Validation:**
```python
def rolling_forecast_validation(ts, model_func, window_size=100, step_size=1):
    """Rolling forecast validation"""

    predictions = []
    actuals = []

    for i in range(window_size, len(ts) - 1, step_size):
        # Define training window
        train_data = ts[:i]

        # Create features for training
        X_train = create_time_series_features(train_data)
        y_train = X_train['target']
        X_train = X_train.drop('target', axis=1)

        # Train model
        model = model_func()
        model.fit(X_train, y_train)

        # Make one-step-ahead prediction
        next_features = create_time_series_features(ts[i:i+1])
        next_features = next_features.drop('target', axis=1)

        if not next_features.empty:
            pred = model.predict(next_features)[0]
            actual = ts.iloc[i+1]  # Actual next value

            predictions.append(pred)
            actuals.append(actual)

    # Calculate metrics
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))

    return predictions, actuals, mae, rmse

# Usage
predictions, actuals, mae, rmse = rolling_forecast_validation(
    sales_series, lambda: RandomForestRegressor(n_estimators=100, random_state=42)
)
```

### 3.4 ML vs Statistical Methods Comparison (45 minutes)

#### When to Use Each Approach

**Statistical Methods (ARIMA, Exponential Smoothing):**
✅ *Advantages:*
- Interpretable parameters
- Well-established theory
- Computationally efficient
- Good for univariate series

❌ *Limitations:*
- Struggle with complex patterns
- Can't incorporate external variables easily
- Require stationarity assumptions
- Limited with non-linear relationships

**Machine Learning Methods:**
✅ *Advantages:*
- Handle complex non-linear patterns
- Incorporate multiple input variables
- Robust to varying distributions
- Extremely flexible feature engineering

❌ *Limitations:*
- Risk of overfitting
- Less interpretable
- Require more data
- More computationally intensive

#### Practical Comparison Framework

**Performance Comparison:**
```python
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestRegressor
import time

def compare_methods_comprehensive(ts, test_size=0.2):
    """Comprehensive comparison of forecasting methods"""

    # Split data
    train_size = int(len(ts) * (1 - test_size))
    train_data = ts[:train_size]
    test_data = ts[train_size:]

    results = {}

    # 1. ARIMA Method
    print("Training ARIMA...")
    start_time = time.time()

    try:
        arima_model = ARIMA(train_data, order=(1, 1, 1))
        arima_fit = arima_model.fit()

        # Forecast
        arima_forecast = arima_fit.forecast(steps=len(test_data))

        arima_time = time.time() - start_time
        arima_mae = mean_absolute_error(test_data, arima_forecast)
        arima_rmse = np.sqrt(mean_squared_error(test_data, arima_forecast))

        results['ARIMA'] = {
            'MAE': arima_mae,
            'RMSE': arima_rmse,
            'Time': arima_time,
            'Forecast': arima_forecast
        }

    except Exception as e:
        print(f"ARIMA failed: {e}")
        results['ARIMA'] = None

    # 2. Machine Learning Method
    print("Training ML Model...")
    start_time = time.time()

    # Create ML features
    ml_features_train = create_time_series_features(train_data)

    # Recurrent prediction for multi-step
    ml_predictions = []
    current_data = train_data.copy()

    for i in range(len(test_data)):
        # Create features for current window
        current_features = create_time_series_features(current_data)

        if not current_features.empty:
            # Train model on historical data
            X = current_features.drop('target', axis=1)
            y = current_features['target']

            if len(X) > 10:  # Minimum training data
                ml_model = RandomForestRegressor(n_estimators=50, random_state=42)
                ml_model.fit(X, y)

                # Predict next value
                next_pred = ml_model.predict(current_features.drop('target', axis=1).iloc[-1:])[0]
                ml_predictions.append(next_pred)

                # Update current data with prediction
                current_data = pd.concat([current_data, pd.Series([next_pred])])
            else:
                ml_predictions.append(train_data.iloc[-1])  # Use last known value

    ml_time = time.time() - start_time

    if len(ml_predictions) == len(test_data):
        ml_mae = mean_absolute_error(test_data, ml_predictions)
        ml_rmse = np.sqrt(mean_squared_error(test_data, ml_predictions))

        results['ML_RF'] = {
            'MAE': ml_mae,
            'RMSE': ml_rmse,
            'Time': ml_time,
            'Forecast': ml_predictions
        }

    # Compare results
    print("\nMethod Comparison Results:")
    print("=" * 50)

    for method, res in results.items():
        if res:
            print("{method}: MAE={res['MAE']:.2f}, RMSE={res['RMSE']:.2f}, Time={res['Time']:.2f}s")

    return results

# Usage
comparison_results = compare_methods_comprehensive(sales_data)
```

#### Choosing the Right Method

**Decision Framework:**
```python
def recommend_forecasting_method(data_characteristics):
    """Recommend appropriate forecasting method based on characteristics"""

    characteristics = data_characteristics.copy()

    recommendations = []

    # Statistical methods for well-behaved time series
    if characteristics.get('seasonal', False) and characteristics.get('stationary', True):
        recommendations.append({
            'method': 'SARIMA',
            'reason': 'Handles seasonal stationary data effectively',
            'confidence': 'High'
        })

    if not characteristics.get('external_factors', True):  # No external factors
        recommendations.append({
            'method': 'Exponential Smoothing',
            'reason': 'Simple and effective for univariate series',
            'confidence': 'Medium'
        })

    # ML methods for complex scenarios
    if characteristics.get('nonlinear', False) or characteristics.get('external_factors', False):
        recommendations.append({
            'method': 'Random Forest / XGBoost',
            'reason': 'Handles complex patterns and multiple factors',
            'confidence': 'High'
        })

    if characteristics.get('high_dimensional', False):
        recommendations.append({
            'method': 'Feature Engineering + Ensemble',
            'reason': 'Can handle many input variables effectively',
            'confidence': 'Medium'
        })

    return recommendations

# Example usage
data_chars = {
    'seasonal': True,
    'stationary': False,
    'external_factors': True,
    'nonlinear': True,
    'high_dimensional': False
}

recommendations = recommend_forecasting_method(data_chars)
```

---

## 🏆 Key Takeaways

1. **Feature Engineering**: Time series ML requires careful creation of lag, rolling, and temporal features
2. **Ensemble Methods**: Random Forest, XGBoost, and LightGBM provide powerful forecasting capabilities
3. **Model Comparison**: Comprehensive evaluation using multiple metrics and time series cross-validation
4. **Method Selection**: Choose based on data characteristics, complexity, and business requirements
5. **Performance Trade-offs**: Statistical methods prioritize interpretability, ML methods emphasize accuracy

---

## 📝 Practice Exercises

### Exercise 3.1: Feature Engineering
1. Create comprehensive feature sets for a time series dataset
2. Compare model performance with different feature combinations
3. Analyze feature importance using permutation importance

### Exercise 3.2: Ensemble Methods
1. Train Random Forest, XGBoost, and LightGBM models
2. Compare individual model performance
3. Create ensemble predictions using multiple approaches

### Exercise 3.3: Model Validation
1. Implement time series cross-validation
2. Perform rolling forecast validation
3. Compare in-sample vs out-of-sample performance

### Exercise 3.4: Method Comparison
1. Compare ARIMA vs ML methods on same datasets
2. Analyze trade-offs in accuracy vs computational cost
3. Recommend methods based on different business scenarios

---

## 🎯 Next Session Preview
**Session 4: Anomaly Detection in Time Series**
- Statistical anomaly detection methods
- Machine learning approaches
- Real-time anomaly monitoring systems

---

## 📚 Additional Resources
- [Scikit-learn Time Series Example](https://scikit-learn.org/stable/auto_examples/applications/plot_stock_market.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/latest/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/en/latest/)

---

## ❓ Discussion Questions
1. How does feature engineering differ between time series and general ML tasks?
2. What are the advantages of ensemble methods for forecasting?
3. How do you prevent data leakage in time series ML feature creation?
4. When should you prefer statistical methods over ML approaches?
5. How can you incorporate confidence intervals with ML forecasting models?
