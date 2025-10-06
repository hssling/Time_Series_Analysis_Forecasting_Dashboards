# Session 4: Anomaly Detection in Time Series
## Duration: 2.5 hours
## Prerequisites: Sessions 1-3 or basic time series knowledge

---

## 🎯 Learning Objectives
By the end of this session, participants will be able to:
- Identify different types of anomalies in time series data
- Implement statistical and machine learning anomaly detection methods
- Apply real-time anomaly monitoring systems
- Evaluate and tune anomaly detection algorithms

---

## 📚 Session Outline

### 4.1 Introduction to Anomaly Detection (45 minutes)

#### What are Anomalies?

Anomalies (also called outliers, novelties, or exceptions) are data points that deviate significantly from the normal behavior of a system. In time series, these manifest as:

**1. Point Anomalies:** Single data points that are abnormal
- Sudden spikes or drops in sensor readings
- Unusual transaction amounts
- Unexpected website traffic surges

**2. Contextual Anomalies:** Values abnormal in specific contexts
- Temperature reading that's normal in winter but abnormal in summer
- Weekend website traffic that would be normal on weekdays
- Seasonal sales patterns that deviate from historical norms

**3. Collective Anomalies:** Sequences of points that are abnormal
- Gradual system degradation over time
- Unusual patterns lasting multiple days
- Coordinated attacks in cybersecurity

#### Business Impact of Anomalies

| Industry | Anomaly Examples | Business Impact |
|----------|------------------|-----------------|
| **Finance** | Fraudulent transactions, market manipulation | Financial losses, regulatory fines |
| **Healthcare** | Vital sign abnormalities, equipment failures | Patient safety, equipment downtime |
| **Manufacturing** | Quality defects, machine breakdowns | Production losses, maintenance costs |
| **IT Operations** | Server crashes, traffic anomalies | Service downtime, user dissatisfaction |
| **Retail** | Inventory shrinkage, unusual sales patterns | Shrinkage losses, stock management issues |

#### Challenges in Time Series Anomaly Detection

**1. Concept Drift:** Normal behavior changes over time
**2. Seasonal Effects:** What appears anomalous might be seasonal
**3. Multi-dimensional Data:** Complex relationships between variables
**4. Real-time Requirements:** Need for immediate detection
**5. Imbalanced Data:** Anomalies are rare by definition

### 4.2 Statistical Anomaly Detection Methods (60 minutes)

#### 1. Z-Score Based Detection

**Standard Z-Score:**
```
z = (x - μ) / σ

Where:
- x = observed value
- μ = mean of the time series
- σ = standard deviation
```

**Problems:**
- Assumes normal distribution
- Affected by outliers in training data
- Not suitable for non-stationary series

```python
import numpy as np
import pandas as pd
from scipy import stats

def z_score_anomaly_detection(ts, threshold=3):
    """Simple z-score based anomaly detection"""

    # Calculate z-scores
    z_scores = np.abs(stats.zscore(ts.dropna()))

    # Find anomalies
    anomalies = z_scores > threshold

    return anomalies, z_scores

def rolling_z_score_anomaly_detection(ts, window=30, threshold=3):
    """Rolling z-score for local anomaly detection"""

    anomalies = pd.Series(index=ts.index, dtype=bool)

    for i in range(window, len(ts)):
        window_data = ts.iloc[i-window:i]
        current_value = ts.iloc[i]

        # Calculate rolling statistics
        rolling_mean = window_data.mean()
        rolling_std = window_data.std()

        if rolling_std > 0:  # Avoid division by zero
            z_score = abs(current_value - rolling_mean) / rolling_std
            anomalies.iloc[i] = z_score > threshold
        else:
            anomalies.iloc[i] = False

    return anomalies

# Example usage
sales_anomalies, sales_z_scores = rolling_z_score_anomaly_detection(sales_data, window=30)
```

#### 2. Modified Z-Score (Median-based)

**Formula:**
```
M = 0.6745 * (x - median) / MAD

Where:
- MAD = Median Absolute Deviation
- 0.6745 = scale factor for normal distribution
```

**Advantages:**
- Robust to outliers
- Doesn't assume specific distribution
- Better for skewed data

```python
def modified_z_score(ts, threshold=3.5):
    """Modified z-score using median and MAD"""

    median = ts.median()
    mad = np.median(np.abs(ts - median))

    if mad == 0:
        return pd.Series([False] * len(ts), index=ts.index)

    modified_z_scores = 0.6745 * (ts - median) / mad
    anomalies = np.abs(modified_z_scores) > threshold

    return anomalies, modified_z_scores

# Iglewicz-Hoeffler method for threshold selection
def iglewicz_hoeffler_critical_value(n):
    """Critical value for modified z-score"""
    if n <= 9:
        return 5.0
    else:
        return 4.0 + (1.4 * np.log10(n - 2))

# Usage
n_samples = len(sales_data)
critical_value = iglewicz_hoeffler_critical_value(n_samples)
sales_mad_anomalies, sales_mad_scores = modified_z_score(sales_data, threshold=critical_value)
```

#### 3. Interquartile Range (IQR) Method

**Algorithm:**
```
1. Calculate Q1 (25th percentile), Q3 (75th percentile)
2. Calculate IQR = Q3 - Q1
3. Determine bounds:
   - Lower bound = Q1 - multiplier × IQR
   - Upper bound = Q3 + multiplier × IQR
4. Flag anomalies outside bounds

Typical multipliers: 1.5 (outliers), 3.0 (extreme outliers)
```

```python
def iqr_anomaly_detection(ts, multiplier=1.5):
    """IQR-based anomaly detection"""

    Q1 = ts.quantile(0.25)
    Q3 = ts.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR

    anomalies = (ts < lower_bound) | (ts > upper_bound)

    return anomalies, lower_bound, upper_bound, IQR

# Example
iqr_anomalies, lower_bound, upper_bound, iqr_val = iqr_anomaly_detection(sales_data)

print(f"IQR: {iqr_val:.2f}")
print(f"Lower bound: {lower_bound:.2f}")
print(f"Upper bound: {upper_bound:.2f}")
print(f"Number of anomalies detected: {iqr_anomalies.sum()}")
```

#### 4. Seasonal Hybrid ESD (Extreme Studentized Deviate)

**Algorithm:**
```
1. Remove seasonal component (if present)
2. Calculate studentized residuals
3. Iteratively remove anomalies using ESD test
4. Apply critical values based on sample size
```

```python
def seasonal_hybrid_esd(ts, seasonal_period=7, max_anomalies=10):
    """
    Seasonal Hybrid ESD for time series anomaly detection
    Combining seasonal decomposition with ESD test
    """

    from statsmodels.tsa.seasonal import seasonal_decompose

    # Seasonal decomposition
    try:
        decomposition = seasonal_decompose(ts, model='additive', period=seasonal_period)

        # Calculate residuals (removing trend and seasonality)
        residuals = decomposition.resid.dropna()

        # ESD test on residuals
        anomalies, outlier_indices = esd_test(residuals, max_anomalies=max_anomalies)

        # Map back to original indices
        residual_indices = residuals.index
        original_anomalies = pd.Series(False, index=ts.index)

        for idx in outlier_indices:
            if idx < len(residual_indices):
                original_anomalies.loc[residual_indices[idx]] = True

        return original_anomalies, residuals

    except Exception as e:
        print(f"Seasonal decomposition failed: {e}")
        # Fallback to regular ESD
        return esd_test(ts, max_anomalies=max_anomalies)

def esd_test(ts, max_anomalies=10):
    """Extreme Studentized Deviate test"""

    n = len(ts)
    anomalies = []
    outlier_indices = []

    ts_copy = ts.copy()

    for i in range(min(max_anomalies, n//2)):
        if len(ts_copy) <= 2:
            break

        # Calculate statistics for current series
        mean_val = ts_copy.mean()
        std_val = ts_copy.std()

        if std_val == 0:
            break

        # Calculate ESD statistics
        esd_scores = np.abs(ts_copy - mean_val) / std_val

        # Find maximum ESD score
        max_esd_idx = esd_scores.idxmax()
        max_esd_score = esd_scores[max_esd_idx]

        # Critical value for ESD test
        p = 1 - 0.05/(n - i)  # Adjusted significance level
        critical_value = stats.t.ppf(p, n - i - 1)

        if max_esd_score > critical_value:
            anomalies.append(max_esd_score)
            outlier_indices.append(max_esd_idx)

            # Remove outlier
            ts_copy = ts_copy.drop(max_esd_idx)
        else:
            break

    # Create boolean series for anomalies
    anomaly_series = pd.Series(False, index=ts.index)
    for idx in outlier_indices:
        anomaly_series.loc[idx] = True

    return anomaly_series, outlier_indices

# Usage
esd_anomalies, residuals = seasonal_hybrid_esd(sales_data, seasonal_period=7)
```

### 4.3 Machine Learning Approaches (60 minutes)

#### 1. Isolation Forest

**Algorithm Overview:**
- Builds ensemble of isolation trees
- Anomalies are isolated in shorter paths
- Based on decision tree partitioning

```python
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def isolation_forest_anomaly_detection(ts, window=30, contamination=0.1):
    """
    Rolling window isolation forest for local anomalies
    """

    anomalies = pd.Series(index=ts.index, dtype=bool)

    for i in range(window, len(ts)):
        # Define training window
        window_data = ts.iloc[i-window:i].values.reshape(-1, 1)

        # Scale data
        scaler = StandardScaler()
        window_scaled = scaler.fit_transform(window_data)

        # Train isolation forest
        iso_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )

        iso_forest.fit(window_scaled)

        # Predict on current point
        current_scaled = scaler.transform(ts.iloc[i:i+1].values.reshape(-1, 1))
        prediction = iso_forest.predict(current_scaled)

        # -1 indicates anomaly
        anomalies.iloc[i] = prediction[0] == -1

    return anomalies

def multivariate_isolation_forest(X, contamination=0.1):
    """
    Isolation forest for multivariate time series
    """

    # Handle NaN values
    X_clean = X.dropna()

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    # Fit isolation forest
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=200
    )

    predictions = iso_forest.fit_predict(X_scaled)

    # Convert to boolean (True for anomaly)
    anomalies = predictions == -1

    return pd.Series(anomalies, index=X_clean.index)

# Usage
# For univariate with rolling window
sales_if_anomalies = isolation_forest_anomaly_detection(sales_data, window=50)

# For multivariate (assuming you have multiple features)
# sensor_features = pd.DataFrame({'temp': temp_data, 'pressure': pressure_data})
# multi_anomalies = multivariate_isolation_forest(sensor_features)
```

#### 2. One-Class SVM

**Concept:**
- Learns decision boundary around training data
- Points outside the boundary are anomalies
- Effective in high-dimensional spaces

```python
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

def one_class_svm_anomaly_detection(ts, window=50, nu=0.1):
    """
    One-class SVM with rolling window
    nu: upper bound on fraction of training errors
    """

    anomalies = pd.Series(index=ts.index, dtype=bool)

    for i in range(window, len(ts)):
        # Training window
        window_data = ts.iloc[i-window:i].values.reshape(-1, 1)

        # Scale data
        scaler = StandardScaler()
        window_scaled = scaler.fit_transform(window_data)

        # Train one-class SVM
        ocsvm = OneClassSVM(kernel='rbf', nu=nu)
        ocsvm.fit(window_scaled)

        # Predict on current point
        current_scaled = scaler.transform(ts.iloc[i:i+1].values.reshape(-1, 1))
        prediction = ocsvm.predict(current_scaled)

        # -1 indicates anomaly
        anomalies.iloc[i] = prediction[0] == -1

    return anomalies

# Usage
sales_ocsvm_anomalies = one_class_svm_anomaly_detection(sales_data, nu=0.05)
```

#### 3. Autoencoders for Anomaly Detection

**Architecture:**
- Encoder: Compress input to latent space
- Decoder: Reconstruct from latent representation
- Anomalies: High reconstruction errors

```python
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler
import numpy as np

def build_autoencoder(input_dim, latent_dim=10):
    """Build simple autoencoder for anomaly detection"""

    # Encoder
    encoder_input = layers.Input(shape=(input_dim,))
    encoded = layers.Dense(latent_dim, activation='relu')(encoder_input)
    encoded = layers.Dense(latent_dim//2, activation='relu')(encoded)

    # Decoder
    decoded = layers.Dense(latent_dim, activation='relu')(encoded)
    decoded = layers.Dense(input_dim, activation='linear')(decoded)

    # Autoencoder model
    autoencoder = models.Model(encoder_input, decoded)

    # Encoder model (for latent space)
    encoder = models.Model(encoder_input, encoded)

    return autoencoder, encoder

def train_autoencoder_anomaly_detector(ts, window_size=50, threshold_percentile=95):
    """
    Train autoencoder for anomaly detection
    """

    # Prepare training data (sliding windows)
    X = []
    for i in range(len(ts) - window_size):
        X.append(ts.iloc[i:i+window_size].values)

    X_train = np.array(X)

    # Scale data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train.reshape(-1, window_size)).reshape(X_train.shape)

    # Build model
    autoencoder, encoder = build_autoencoder(window_size)

    # Compile
    autoencoder.compile(optimizer='adam', loss='mse')

    # Train
    history = autoencoder.fit(
        X_scaled, X_scaled,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        verbose=0
    )

    # Calculate reconstruction errors
    reconstructions = autoencoder.predict(X_scaled)
    mse_errors = np.mean(np.square(X_scaled - reconstructions), axis=1)

    # Define threshold
    threshold = np.percentile(mse_errors, threshold_percentile)

    print(f"Reconstruction error threshold: {threshold:.4f}")

    # Detect anomalies on full series
    anomalies = pd.Series(index=ts.index, dtype=bool)

    for i in range(window_size, len(ts)):
        # Current window
        current_window = ts.iloc[i-window_size:i].values.reshape(1, -1)
        current_scaled = scaler.transform(current_window)

        # Reconstruct
        reconstruction = autoencoder.predict(current_scaled, verbose=0)
        error = np.mean(np.square(current_scaled - reconstruction))

        anomalies.iloc[i] = error > threshold

    return anomalies, autoencoder, threshold, history

# Usage
ae_anomalies, trained_ae, thresh, training_history = train_autoencoder_anomaly_detector(
    sales_data, window_size=20, threshold_percentile=90
)

# Plot training loss
plt.plot(training_history.history['loss'], label='Training Loss')
plt.plot(training_history.history['val_loss'], label='Validation Loss')
plt.title('Autoencoder Training History')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
```

#### 4. Local Outlier Factor (LOF)

**Algorithm:**
- Measures local deviation of density
- Compares local density with neighbors' densities
- Score > 1 indicates anomaly

```python
from sklearn.neighbors import LocalOutlierFactor

def lof_anomaly_detection(ts, window=50, n_neighbors=20):
    """
    Local Outlier Factor with rolling window
    """

    anomalies = pd.Series(index=ts.index, dtype=bool)

    for i in range(window, len(ts)):
        # Training window
        window_data = ts.iloc[i-window:i].values.reshape(-1, 1)

        # Apply LOF
        lof = LocalOutlierFactor(n_neighbors=min(n_neighbors, len(window_data)), contamination='auto')
        outlier_labels = lof.fit_predict(window_data)

        # Check current point (last point in window)
        current_prediction = outlier_labels[-1]

        # -1 indicates anomaly
        anomalies.iloc[i] = current_prediction == -1

    return anomalies

# Usage
sales_lof_anomalies = lof_anomaly_detection(sales_data, window=30, n_neighbors=15)
```

### 4.4 Real-Time Anomaly Detection Systems (45 minutes)

#### Streaming Data Processing

**Key Components:**
1. **Data Ingestion:** Continuous stream of time series data
2. **Window Management:** Maintain time-based or count-based windows
3. **Model Updates:** Incremental learning and adaptation
4. **Alert Generation:** Trigger notifications for anomalies
5. **Performance Monitoring:** Track detection accuracy and latency

```python
class RealTimeAnomalyDetector:
    """Real-time anomaly detection system"""

    def __init__(self, window_size=100, threshold_update_freq=50):
        self.window_size = window_size
        self.threshold_update_freq = threshold_update_freq
        self.data_window = []
        self.threshold = None
        self.alert_history = []
        self.performance_stats = {
            'processed_points': 0,
            'anomalies_detected': 0,
            'false_positives': 0,
            'false_negatives': 0
        }

    def update_threshold(self):
        """Update anomaly threshold based on current window"""
        if len(self.data_window) < 10:
            return

        window_data = np.array(self.data_window)
        self.threshold = np.mean(window_data) + 3 * np.std(window_data)

    def process_point(self, new_point, true_anomaly=None):
        """Process a new data point and detect anomalies"""

        self.data_window.append(new_point)
        self.performance_stats['processed_points'] += 1

        # Maintain window size
        if len(self.data_window) > self.window_size:
            self.data_window.pop(0)

        # Update threshold periodically
        if self.performance_stats['processed_points'] % self.threshold_update_freq == 0:
            self.update_threshold()

        # Skip detection if window too small or no threshold
        if len(self.data_window) < 10 or self.threshold is None:
            return False

        # Detect anomaly (simple threshold-based)
        is_anomaly = abs(new_point - np.mean(self.data_window)) > 3 * np.std(self.data_window)

        if is_anomaly:
            self.performance_stats['anomalies_detected'] += 1
            self.alert_history.append({
                'timestamp': pd.Timestamp.now(),
                'value': new_point,
                'threshold': self.threshold
            })

        # Update performance stats if ground truth available
        if true_anomaly is not None:
            if is_anomaly and not true_anomaly:
                self.performance_stats['false_positives'] += 1
            elif not is_anomaly and true_anomaly:
                self.performance_stats['false_negatives'] += 1

        return is_anomaly

    def get_recent_alerts(self, hours=24):
        """Get alerts from the last N hours"""
        cutoff_time = pd.Timestamp.now() - pd.Timedelta(hours=hours)
        recent_alerts = [alert for alert in self.alert_history
                        if alert['timestamp'] > cutoff_time]
        return recent_alerts

    def get_performance_report(self):
        """Generate performance report"""
        return {
            **self.performance_stats,
            'precision': self.performance_stats['anomalies_detected'] / (
                self.performance_stats['anomalies_detected'] +
                self.performance_stats['false_positives']
            ) if self.performance_stats['anomalies_detected'] > 0 else 0,
            'recall': self.performance_stats['anomalies_detected'] / (
                self.performance_stats['anomalies_detected'] +
                self.performance_stats['false_negatives']
            ) if self.performance_stats['anomalies_detected'] > 0 else 0
        }

# Usage example
detector = RealTimeAnomalyDetector(window_size=50)

# Simulate streaming data
streaming_data = sales_data[-200:].values  # Last 200 points

for point in streaming_data:
    is_anomaly = detector.process_point(point)
    if is_anomaly:
        print(f"Anomaly detected: {point:.2f}")

# Performance report
performance = detector.get_performance_report()
print("\\nPerformance Report:")
for metric, value in performance.items():
    print(f"{metric}: {value:.4f}")

# Recent alerts
recent_alerts = detector.get_recent_alerts(hours=1)
print(f"\\nRecent alerts: {len(recent_alerts)}")
```

#### Adaptive Threshold Mechanisms

**Concepts:**
- **Forgetting factor:** Gradually give less weight to old data
- **Online learning:** Continuously update model parameters
- **Change point detection:** Detect when underlying process changes

```python
def adaptive_threshold_anomaly_detection(ts, initial_window=30,
                                       forgetting_factor=0.95, sensitivity=3):
    """
    Adaptive threshold using exponential forgetting
    """

    anomalies = []
    threshold_history = []
    mean_history = []
    std_history = []

    # Initialize with first window
    current_mean = np.mean(ts[:initial_window])
    current_std = np.std(ts[:initial_window])
    current_threshold = sensitivity * current_std

    for i, value in enumerate(ts):

        if i >= initial_window:
            # Update statistics with forgetting factor
            old_weight = forgetting_factor
            new_weight = 1 - forgetting_factor

            current_mean = old_weight * current_mean + new_weight * value
            # Estimate std adaptively
            current_std = old_weight * current_std + new_weight * abs(value - current_mean)
            current_threshold = sensitivity * current_std

        # Check for anomaly
        is_anomaly = abs(value - current_mean) > current_threshold
        anomalies.append(is_anomaly)

        # Store history
        mean_history.append(current_mean)
        std_history.append(current_std)
        threshold_history.append(current_threshold)

    return (pd.Series(anomalies, index=ts.index),
            pd.Series(threshold_history, index=ts.index),
            pd.Series(mean_history, index=ts.index))

# Usage
adaptive_anomalies, thresholds, means = adaptive_threshold_anomaly_detection(
    sales_data, initial_window=20, forgetting_factor=0.98
)
```

#### Alert Management and Notification Systems

**Best Practices:**
1. **Alert fatigue reduction:** Filter repeated or correlated alerts
2. **Severity scoring:** Rate anomalies by impact and confidence
3. **Context information:** Include historical context and trends
4. **Automated responses:** Trigger mitigation actions
5. **Human-in-loop:** Escalation to human operators for critical issues

---

## 🏆 Key Takeaways

1. **Types of Anomalies**: Point, contextual, and collective anomalies require different detection approaches
2. **Statistical Methods**: Z-score, modified Z-score, and IQR methods provide simple yet effective detection
3. **Machine Learning**: Isolation Forest, One-Class SVM, and autoencoders handle complex pattern recognition
4. **Real-time Systems**: Streaming processing requires online learning and adaptive thresholds
5. **Performance Evaluation**: Consider precision, recall, and business impact when evaluating detectors

---

## 📝 Practice Exercises

### Exercise 4.1: Statistical Anomaly Detection
1. Implement and compare Z-score, modified Z-score, and IQR methods
2. Evaluate each method's performance on different types of anomalies
3. Analyze how window size affects detection accuracy

### Exercise 4.2: Machine Learning Approaches
1. Train Isolation Forest and One-Class SVM models on time series data
2. Compare performance with statistical methods
3. Implement rolling window evaluation

### Exercise 4.3: Real-Time System Design
1. Build a streaming anomaly detection system
2. Implement adaptive threshold mechanisms
3. Create alert management and notification logic

---

## 🎯 Next Session Preview
**Session 5: Real-Time Dashboards**
- Dashboard design principles and user experience
- Interactive visualization techniques
- Real-time data streaming and updates
- Performance optimization and deployment

---

## 📚 Additional Resources
- [Anomaly Detection Survey Paper](https://arxiv.org/abs/2010.02518)
- [scikit-learn Anomaly Detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
- [Numenta's HTM Theory](https://numenta.com/machine-intelligence-technology/htm/)

---

## ❓ Discussion Questions
1. How do you choose between statistical and ML methods for anomaly detection?
2. What are the challenges of anomaly detection in high-dimensional time series?
3. How can you handle concept drift in real-time anomaly detection?
4. What are the trade-offs between sensitivity and false positive rates?
5. How would you explain anomaly detection results to non-technical stakeholders?
