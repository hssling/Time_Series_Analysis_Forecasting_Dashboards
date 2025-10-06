# Session 5: Real-Time Dashboards
## Duration: 3 hours
## Prerequisites: Sessions 1-4 (data analysis, forecasting, anomaly detection)

---

## 🎯 Learning Objectives
By the end of this session, participants will be able to:
- Design effective dashboard layouts for time series monitoring
- Implement real-time data streaming and updates
- Create interactive visualizations for business decision-making
- Optimize dashboard performance for large-scale deployments
- Integrate forecasting models with real-time data flows

---

## 📚 Session Outline

### 5.1 Dashboard Design Principles (45 minutes)

#### Information Hierarchy and Layout

**Key Design Principles:**

**1. Purpose-Driven Design:**
- **Business Context**: What decisions will users make with this dashboard?
- **User Personas**: Who will use the dashboard (executives, analysts, operators)?
- **Frequency of Use**: Daily monitoring vs. occasional review?

**2. Information Architecture:**
```
┌─────────────────────────────────────────────────┐
│                   HEADER                        │
│  Key Metrics • Alerts • Time Range Selector     │
├─────────────────────────────────────────────────┤
│  PRIMARY METRICS     │ SECONDARY METRICS        │
│  (Largest real estate)│ (Supporting context)     │
├─────────────────────────────────────────────────┤
│                                               │
│               TREND ANALYSIS                   |
│                                               │
├─────────────────────────────────────────────────┤
│ FORECASTS           │  ANOMALIES & ALERTS      │
└─────────────────────────────────────────────────┘
```

**3. Visual Hierarchy:**
- **Size**: More important metrics get larger display space
- **Position**: Critical information in top-left (reading pattern)
- **Color**: Use color strategically (red for alerts, green for good performance)
- **Grouping**: Related metrics should be visually grouped

#### Data-ink Ratio Optimization

**Edward Tufte's Principles:**
- Maximize data-to-ink ratio (remove non-essential visual elements)
- Use smallest effective differences in visual properties
- Use redundant encodings sparingly but purposefully

```python
# Good: High data-ink ratio
def efficient_time_series_plot(ts_data, figsize=(12, 6)):
    fig, ax = plt.subplots(figsize=figsize)

    # Remove unnecessary chart elements
    ax.grid(False)  # Remove gridlines if they distract
    ax.set_frame_on(False)  # Remove frame

    # Focus on the data
    ax.plot(ts_data.index, ts_data.values, linewidth=1.5, color='#2E86AB')

    # Minimal labeling
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_title('')

    # Remove ticks if not needed
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    plt.show()

# Bad: Low data-ink ratio (chart junk)
# Multiple colors, unnecessary grid, decorative elements
# 3D effects, logos, gradients that don't serve data
```

### 5.2 Interactive Visualization Techniques (75 minutes)

#### Modern Dashboard Tools Comparison

| Tool | Strengths | Use Cases | Limitations |
|------|-----------|-----------|-------------|
| **Streamlit** | Rapid prototyping, Python integration | Proof-of-concepts, analytical tools | Single-page applications |
| **Dash/Plotly** | Highly interactive, enterprise-ready | Complex dashboards, real-time data | Python-centric, steeper learning curve |
| **Tableau** | Business user-friendly, drag-and-drop | Business intelligence, self-service | Expensive licensing, less customizable |
| **Power BI** | Microsoft ecosystem, strong SQL integration | Corporate dashboards, data modeling | Learning curve, cloud dependency |
| **Grafana** | Time series optimization, alerting | Infrastructure monitoring, DevOps | Limited general-purpose charts |

#### Real-Time Data Updates Implementation

**1. Polling vs. WebSockets:**

**Polling (HTTP Requests):**
```python
import time
import streamlit as st
import pandas as pd

def polling_dashboard():
    """Dashboard with periodic data updates via polling"""

    # Auto-refresh container
    placeholder = st.empty()
    status_text = st.empty()

    while True:
        with placeholder.container():
            # Fetch latest data
            data = fetch_latest_data()

            # Update dashboard
            display_metrics(data)
            display_charts(data)

            status_text.text(f"Last updated: {pd.Timestamp.now()}")

        # Wait before next update
        time.sleep(30)  # 30 second intervals

# Button-triggered refresh (more control)
if st.button("🔄 Refresh Data"):
    with st.spinner("Fetching latest data..."):
        new_data = update_data_source()
        st.success("Data updated successfully!")
```

**WebSocket Streaming:**
```python
# For real-time streaming (more advanced)
import websocket
import json
import threading

class RealTimeDashboard:
    def __init__(self):
        self.data_buffer = []
        self.is_connected = False

    def on_message(self, ws, message):
        """Handle incoming WebSocket messages"""
        try:
            data = json.loads(message)
            self.data_buffer.append(data)

            # Keep only recent data (sliding window)
            if len(self.data_buffer) > 1000:
                self.data_buffer = self.data_buffer[-1000:]

        except Exception as e:
            print(f"Message processing error: {e}")

    def connect_websocket(self, url):
        """Establish WebSocket connection"""
        def run_ws():
            ws = websocket.WebSocketApp(url,
                                      on_message=self.on_message,
                                      on_close=lambda ws: print("WebSocket closed"))

            ws.run_forever()

        thread = threading.Thread(target=run_ws, daemon=True)
        thread.start()
        self.is_connected = True

    def get_recent_data(self, minutes=5):
        """Get data from the last N minutes"""
        cutoff_time = pd.Timestamp.now() - pd.Timedelta(minutes=minutes)

        recent_data = [d for d in self.data_buffer
                      if pd.to_datetime(d['timestamp']) > cutoff_time]

        return pd.DataFrame(recent_data)
```

#### Creating Interactive Time Series Visualizations

**1. Zoom and Pan Controls:**
```python
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def interactive_time_series_dashboard(data):
    """Create interactive time series dashboard with Plotly"""

    # Create subplots
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=['Trend Analysis', 'Seasonal Patterns',
                       'Forecast Comparison', 'Anomaly Detection',
                       'Performance Metrics', 'Data Quality'],
        specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
               [{'type': 'scatter'}, {'type': 'scatter'}],
               [{'type': 'indicator'}, {'type': 'table'}]]
    )

    # Main time series (interactive zoom/pan)
    fig.add_trace(
        go.Scatter(x=data.index, y=data['value'],
                  name='Time Series', mode='lines+markers',
                  hovertemplate='%{x}<br>%{y:.2f}<extra></extra>'),
        row=1, col=1
    )

    # Seasonal decomposition
    fig.add_trace(
        go.Scatter(x=data.index, y=data['seasonal'],
                  name='Seasonal Component', line=dict(color='orange')),
        row=1, col=2
    )

    # Forecast visualization
    fig.add_trace(
        go.Scatter(x=forecast.index, y=forecast['predicted'],
                  name='Forecast', line=dict(color='red', dash='dash')),
        row=2, col=1
    )

    # Confidence intervals
    fig.add_trace(
        go.Scatter(x=forecast.index, y=forecast['upper_bound'],
                  name='Upper 95% CI', fill=None, mode='lines',
                  line=dict(color='lightblue', width=0)),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=forecast.index, y=forecast['lower_bound'],
                  name='Lower 95% CI', fill='tonexty', mode='lines',
                  line=dict(color='lightblue', width=0)),
        row=2, col=1
    )

    # Anomaly highlighting
    anomalies = data[data['is_anomaly'] == True]
    fig.add_trace(
        go.Scatter(x=anomalies.index, y=anomalies['value'],
                  name='Anomalies', mode='markers',
                  marker=dict(color='red', size=8, symbol='x'),
                  hovertemplate='Anomaly detected<br>%{x}<br>Value: %{y:.2f}<extra></extra>'),
        row=2, col=2
    )

    # KPI indicators
    fig.add_trace(
        go.Indicator(
            mode="number+delta",
            value=data['value'].iloc[-1],
            delta={'reference': data['value'].iloc[-30], 'relative': True},
            title={'text': "Current Value"},
            domain={'row': 2, 'column': 1}
        ),
        row=3, col=1
    )

    # Data quality metrics table
    quality_metrics = pd.DataFrame({
        'Metric': ['Completeness', 'Timeliness', 'Accuracy', 'Consistency'],
        'Value': ['98.5%', '< 5 min', '99.2%', '97.8%'],
        'Status': ['Good', 'Good', 'Excellent', 'Good']
    })

    fig.add_trace(
        go.Table(
            columnwidth=[100, 80, 80],
            header=dict(values=['Metric', 'Value', 'Status'],
                       fill_color='lightblue', align='left'),
            cells=dict(values=[quality_metrics.Metric,
                             quality_metrics.Value,
                             quality_metrics.Status],
                      fill_color='lightgray', align='left')
        ),
        row=3, col=2
    )

    # Layout customization
    fig.update_layout(
        height=1000,
        showlegend=True,
        title_text="Real-Time Time Series Dashboard",

        # Interactive controls
        xaxis=dict(
            rangemode='tozero',
            autorange=True,
            rangeslider=dict(visible=True),
            type='date'
        ),

        # Responsive design
        autosize=True,

        # Theme
        template="plotly_white"
    )

    return fig

# Create dashboard
dashboard = interactive_time_series_dashboard(processed_data)
dashboard.show()
```

### 5.3 Real-Time Data Streaming (60 minutes)

#### Data Pipeline Architecture

**1. Data Ingestion Layer:**
```
Raw Data Sources → Ingestion Pipeline → Processing → Storage
                                           ↓
                                    Real-Time Dashboard
```

**2. Processing Strategies:**

**Micro-batch Processing:**
```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import window, count

def micro_batch_spark_pipeline():
    """Real-time data processing with Spark Structured Streaming"""

    spark = SparkSession.builder.appName("TimeSeriesDashboard").getOrCreate()

    # Read from Kafka stream
    df = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", "localhost:9092") \
        .option("subscribe", "time_series_data") \
        .load()

    # Parse JSON data
    parsed_df = df.select(
        from_json(col("value").cast("string"), schema).alias("data")
    ).select("data.*")

    # Time window aggregations
    windowed_counts = parsed_df \
        .groupBy(window("timestamp", "10 minutes")) \
        .agg(count("*").alias("event_count"),
             avg("value").alias("avg_value"),
             stddev("value").alias("std_value"))

    # Write to dashboard-friendly format
    query = windowed_counts.writeStream \
        .outputMode("update") \
        .format("memory") \
        .queryName("dashboard_metrics") \
        .start()

    return query
```

**Lambda Architecture:**
```python
class LambdaDashboardProcessor:
    """Lambda architecture for real-time dashboards"""

    def __init__(self):
        # Speed layer (real-time)
        self.speed_layer = RedisStream()
        self.speed_processor = RealTimeProcessor()

        # Batch layer (historical accuracy)
        self.batch_layer = CassandraStore()
        self.batch_processor = BatchProcessor()

        # Serving layer (unified view)
        self.serving_layer = DruidCluster()

    def process_real_time(self, data_point):
        """Speed layer: Fast, approximate results"""
        # Quick aggregations
        rt_result = self.speed_processor.aggregate(data_point)

        # Store for dashboard
        self.speed_layer.store(rt_result)

        # Trigger dashboard update if needed
        self.notify_dashboard_update()

        return rt_result

    def process_batch(self, time_window):
        """Batch layer: Accurate, comprehensive processing"""

        # Get raw data for time window
        raw_data = self.batch_layer.get_window_data(time_window)

        # Compute accurate metrics
        batch_results = self.batch_processor.compute_accurate_metrics(raw_data)

        # Update serving layer
        self.serving_layer.update_batch_results(batch_results)

        return batch_results

    def get_dashboard_data(self, time_range):
        """Serving layer: Unified real-time + batch view"""

        # Get real-time data (latest)
        rt_data = self.speed_layer.get_recent_data(time_range)

        # Get batch-corrected historical data
        historical_data = self.serving_layer.get_historical_data(time_range)

        # Merge and return dashboard-ready data
        return self.merge_realtime_historical(rt_data, historical_data)
```

#### Streaming Data Sources and Integration

**1. IoT Sensor Integration:**
```python
import paho.mqtt.client as mqtt
import json

class IoTSensorDashboard:
    """Dashboard integration with MQTT-based IoT sensors"""

    def __init__(self, broker_url="mqtt.eclipse.org", port=1883):
        self.broker_url = broker_url
        self.port = port
        self.client = mqtt.Client()
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.dashboard_data = []

    def on_connect(self, client, userdata, flags, rc):
        """MQTT connection callback"""
        self.client.subscribe("sensors/temperature/#")
        self.client.subscribe("sensors/humidity/#")
        self.client.subscribe("sensors/pressure/#")

    def on_message(self, client, userdata, msg):
        """Process incoming sensor messages"""
        try:
            payload = json.loads(msg.payload.decode())

            # Enrich with metadata
            sensor_data = {
                'sensor_id': msg.topic.split('/')[-1],
                'timestamp': pd.Timestamp.now(),
                'value': payload['value'],
                'unit': payload['unit'],
                'quality': payload['quality_score']
            }

            self.dashboard_data.append(sensor_data)

            # Keep sliding window of recent data
            cutoff_time = pd.Timestamp.now() - pd.Timedelta(hours=24)
            self.dashboard_data = [
                d for d in self.dashboard_data
                if pd.to_datetime(d['timestamp']) > cutoff_time
            ]

        except Exception as e:
            print(f"Message processing error: {e}")

    def get_dashboard_metrics(self):
        """Compute real-time dashboard metrics from sensor data"""

        if not self.dashboard_data:
            return {}

        df = pd.DataFrame(self.dashboard_data)

        # Group by sensor and time window
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['minute'] = df['timestamp'].dt.floor('Min')

        # Real-time aggregations
        metrics = {}

        # Overall health score
        avg_quality = df['quality'].mean()
        metrics['system_health'] = f"{avg_quality:.1f}%"

        # Temperature trends (last 10 minutes)
        recent_temp = df[df['sensor_id'].str.contains('temperature')].tail(30)
        if not recent_temp.empty:
            metrics['temp_trend'] = '↗️ Rising' if recent_temp['value'].is_monotonic_increasing else '↘️ Falling'
            metrics['current_temp'] = f"{recent_temp['value'].iloc[-1]:.1f}°C"

        # Alert conditions
        high_temp = df[
            (df['sensor_id'].str.contains('temperature')) &
            (df['value'] > 35) &
            (df['timestamp'] > pd.Timestamp.now() - pd.Timedelta(minutes=5))
        ]

        metrics['active_alerts'] = len(high_temp)

        return metrics

    def start_dashboard_stream(self):
        """Start MQTT connection and streaming"""
        self.client.connect(self.broker_url, self.port, 60)
        self.client.loop_start()
```

### 5.4 Performance Optimization (45 minutes)

#### Dashboard Performance Best Practices

**1. Data Storage and Retrieval:**

**Time Series Database Optimization:**
```python
from influxdb import InfluxDBClient
import pandas as pd

class TimeSeriesDatabase:
    """Optimized time series database interface"""

    def __init__(self, host='localhost', port=8086, database='dashboard_metrics'):
        self.client = InfluxDBClient(host, port, database=database)
        self.database = database

    def write_batch(self, points):
        """Optimized batch write to InfluxDB"""
        json_body = []

        for point in points:
            json_body.append({
                "measurement": point['metric'],
                "tags": point['tags'],
                "time": point['timestamp'],
                "fields": point['values']
            })

        # Write batch to database
        self.client.write_points(json_body, batch_size=1000)

    def query_optimized(self, query_template, time_start, time_end,
                       bucket_size='1m', limit_points=1000):
        """Optimized query with automatic downsampling"""

        # Automatic downsampling for performance
        time_range = pd.to_datetime(time_end) - pd.to_datetime(time_start)
        total_hours = time_range.total_seconds() / 3600

        # Adjust bucket size based on time range
        if total_hours > 168:  # Week+
            bucket_size = '1h'
            estimated_points = total_hours
        elif total_hours > 24:  # Day+
            bucket_size = '15m'
            estimated_points = total_hours * 4
        else:  # Less than day
            bucket_size = '5m'
            estimated_points = total_hours * 12

        # Limit points for performance
        if estimated_points > limit_points:
            bucket_size = f"{int(estimated_points/limit_points)}m"

        # Execute optimized query
        query = f"""
        SELECT mean(value) as value
        FROM {measurement}
        WHERE time >= '{time_start}' AND time <= '{time_end}'
        GROUP BY time({bucket_size})
        LIMIT {limit_points}
        """

        result = self.client.query(query)
        return result
```

**2. Caching Strategies:**

```python
from functools import lru_cache
import redis
import pickle

class DashboardCache:
    """Multi-level caching for dashboard performance"""

    def __init__(self):
        self.memory_cache = {}  # In-memory cache
        self.redis_cache = redis.Redis(host='localhost', port=6379)
        self.cache_timeout = 300  # 5 minutes

    @lru_cache(maxsize=1000)
    def get_memory_cache(self, cache_key):
        """Fast in-memory cache for frequently accessed data"""
        return self.memory_cache.get(cache_key)

    def get_redis_cache(self, cache_key):
        """Persistent Redis cache for shared dashboard state"""
        try:
            cached_data = self.redis_cache.get(cache_key)
            if cached_data:
                return pickle.loads(cached_data)
        except Exception as e:
            print(f"Redis cache error: {e}")

        return None

    def set_cache(self, cache_key, data, use_redis=True):
        """Set multi-level cache"""

        # Memory cache (short-term)
        self.memory_cache[cache_key] = data

        # Redis cache (persistent)
        if use_redis:
            try:
                serialized_data = pickle.dumps(data)
                self.redis_cache.setex(cache_key, self.cache_timeout, serialized_data)
            except Exception as e:
                print(f"Redis set error: {e}")

    def get_dashboard_data(self, dashboard_id, time_range):
        """Get optimized dashboard data with caching"""

        cache_key = f"dashboard:{dashboard_id}:{time_range}"

        # Try memory cache first (fastest)
        data = self.get_memory_cache(cache_key)
        if data is not None:
            return data

        # Try Redis cache (persistent)
        data = self.get_redis_cache(cache_key)
        if data is not None:
            # Populate memory cache
            self.memory_cache[cache_key] = data
            return data

        # Cache miss - compute data
        data = self.compute_dashboard_data(dashboard_id, time_range)

        # Cache computed result
        self.set_cache(cache_key, data)

        return data

    def compute_dashboard_data(self, dashboard_id, time_range):
        """Heavy computation function (cached)"""
        # This would involve complex queries, aggregations, etc.
        # For demo, just return mock data
        return {
            'kpis': {'revenue': 125000, 'growth': 8.5},
            'charts': {'sales': [100, 120, 115, 135]},
            'alerts': [{'level': 'warning', 'message': 'Sales below target'}]
        }
```

#### Frontend Optimization Techniques

**1. Lazy Loading:**
```python
# Streamlit lazy loading example
import streamlit as st

@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_expensive_data():
    """Expensive computation cached for performance"""
    # Heavy data processing here
    return expensive_result

def create_lazy_dashboard():
    """Dashboard with lazy loading components"""

    # Fast loading KPIs (always visible)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Revenue", "$125K", "8.5%")
    with col2:
        st.metric("Users", "12.5K", "12.3%")
    with col3:
        st.metric("Conversion", "3.2%", "-0.2%")

    # Lazy loading for heavy components
    if st.checkbox("Show Detailed Analytics"):
        with st.spinner("Loading detailed analytics..."):
            detailed_data = load_expensive_data()
            st.line_chart(detailed_data['revenue_trend'])
            st.bar_chart(detailed_data['category_performance'])

    # Conditional heavy computations
    advanced_analysis = st.selectbox("Analysis Level",
                                   ["Basic", "Intermediate", "Advanced"])

    if advanced_analysis == "Advanced":
        with st.spinner("Computing advanced analytics..."):
            # Only compute when needed
            advanced_results = compute_advanced_metrics()
            st.dataframe(advanced_results)

    else:
        st.info("Select 'Advanced' to view detailed statistical analysis")
```

### 5.5 Integration with Forecasting Models (45 minutes)

#### End-to-End Forecasting Dashboard

**1. Model Deployment Pipeline:**
```python
from prefect import flow, task
import joblib

class ForecastingDashboard:
    """Complete forecasting system integrated with dashboard"""

    def __init__(self):
        self.models = {}
        self.model_metadata = {}
        self.performance_history = []

    @task
    def train_forecasting_model(self, model_type='auto_arima',
                              training_data=None, model_params=None):
        """Train and deploy forecasting model"""

        if model_type == 'auto_arima':
            from pmdarima import auto_arima

            model = auto_arima(training_data,
                             seasonal=True,
                             m=12,  # Monthly seasonality
                             trace=False)

        elif model_type == 'prophet':
            from prophet import Prophet

            # Prepare data for Prophet
            df = training_data.reset_index()
            df.columns = ['ds', 'y']

            model = Prophet(**model_params)
            model.fit(df)

        elif model_type == 'xgboost':
            # Custom XGBoost implementation for time series
            model = self.train_xgboost_forecasting(training_data)

        # Store model and metadata
        model_id = f"{model_type}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"

        self.models[model_id] = model
        self.model_metadata[model_id] = {
            'type': model_type,
            'trained_on': pd.Timestamp.now(),
            'training_samples': len(training_data),
            'params': model_params
        }

        # Save model to disk
        joblib.dump(model, f"models/{model_id}.pkl")

        return model_id

    def generate_forecast(self, model_id, forecast_horizon=30):
        """Generate forecasts using deployed model"""

        if model_id not in self.models:
            # Load from disk if not in memory
            self.models[model_id] = joblib.load(f"models/{model_id}.pkl")

        model = self.models[model_id]
        model_type = self.model_metadata[model_id]['type']

        if model_type == 'auto_arima':
            forecast, conf_int = model.predict(n_periods=forecast_horizon,
                                             return_conf_int=True)

            return {
                'forecast': forecast,
                'lower_bound': conf_int[:, 0],
                'upper_bound': conf_int[:, 1]
            }

        elif model_type == 'prophet':
            future_dates = model.make_future_dataframe(periods=forecast_horizon)
            forecast = model.predict(future_dates)

            return {
                'forecast': forecast['yhat'],
                'lower_bound': forecast['yhat_lower'],
                'upper_bound': forecast['yhat_upper']
            }

    def dashboard_integration(self):
        """Integrate forecasting with real-time dashboard"""

        # Get latest real-time data
        realtime_data = self.get_realtime_data()

        # Check if retraining needed (concept drift detection)
        if self.detect_concept_drift(realtime_data):
            print("Concept drift detected - retraining model...")
            self.retrain_model(realtime_data)

        # Generate predictions for dashboard
        latest_forecast = self.generate_forecast(self.active_model_id,
                                               forecast_horizon=24)

        # Update dashboard KPIs
        dashboard_metrics = self.compute_dashboard_metrics(
            realtime_data, latest_forecast
        )

        return dashboard_metrics

    def detect_concept_drift(self, new_data):
        """Detect if model needs retraining"""

        # Simple drift detection based on prediction accuracy
        predictions = self.generate_forecast(
            self.active_model_id,
            forecast_horizon=len(new_data)
        )['forecast']

        # Compare with actuals (if available)
        if hasattr(self, 'validation_data'):
            mse = ((self.validation_data - predictions) ** 2).mean()

            # Retrain if error > threshold
            return mse > self.drift_threshold

        return False
```

#### Automated Model Refresh and Monitoring

**1. Continuous Learning Pipeline:**
```python
@flow
def automated_forecasting_pipeline():
    """Automated forecasting with continuous learning"""

    # Step 1: Data ingestion
    raw_data = extract_latest_data()

    # Step 2: Data validation and preprocessing
    cleaned_data = preprocess_data(raw_data)

    # Step 3: Concept drift detection
    drift_detected = detect_drift(cleaned_data)

    # Step 4: Model retraining (if needed)
    if drift_detected:
        new_model_id = retrain_model(cleaned_data)

        # Step 5: Model validation
        validation_results = validate_new_model(new_model_id, cleaned_data)

        if validation_results['accuracy_improved']:
            # Step 6: Model deployment
            deploy_new_model(new_model_id)
            update_dashboard_config(new_model_id)

            # Step 7: Performance monitoring
            log_deployment_event(new_model_id, validation_results)
        else:
            # Keep old model, log why retraining failed
            log_failed_retraining(validation_results)

    # Step 8: Generate and display forecasts
    forecast_data = generate_dashboard_forecasts()
    update_live_dashboard(forecast_data)

# Schedule pipeline to run periodically
if __name__ == "__main__":
    automated_forecasting_pipeline.serve(
        name="forecasting-dashboard-pipeline",
        interval=3600,  # Run every hour
        tags=["dashboard", "forecasting", "automation"]
    )
```

---

## 🏆 Key Takeaways

1. **Dashboard Design**: Focus on user needs, information hierarchy, and visual clarity
2. **Real-Time Updates**: Choose appropriate streaming technology based on requirements
3. **Interactive Visualizations**: Use modern tools like Plotly for rich, interactive experiences
4. **Performance Optimization**: Implement caching, lazy loading, and efficient data storage
5. **Model Integration**: Seamlessly combine forecasting models with dashboard workflows

---

## 📝 Practice Exercises

### Exercise 5.1: Dashboard Design
1. Design a dashboard layout for monitoring e-commerce performance
2. Create wireframes showing KPI placement and visual hierarchy
3. Apply Tufte's data-ink ratio principles to optimize visualizations

### Exercise 5.2: Interactive Visualizations
1. Build an interactive time series plot with zoom and filtering
2. Implement drill-down capabilities for hierarchical data
3. Add real-time data streaming to a dashboard component

### Exercise 5.3: Performance Optimization
1. Implement caching strategies for dashboard data
2. Optimize time series queries for large datasets
3. Create lazy loading components for complex visualizations

### Exercise 5.4: End-to-End Integration
1. Integrate a trained forecasting model with a real-time dashboard
2. Implement automated model refresh based on concept drift detection
3. Create monitoring and alerting for forecast accuracy

---

## 🎯 Next Session Preview
**Session 6: End-to-End Implementation and Case Studies**
- Complete forecasting pipeline development
- Industry case studies and real-world applications
- Best practices and deployment considerations
- Future directions in time series analytics

---

## 📚 Additional Resources
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Python](https://plotly.com/python/)
- [Real-Time Analytics Best Practices](https://www.oreilly.com/library/view/streaming-systems/9781491983867/)
- [Time Series Database Comparison](https://db-engines.com/en/ranking/time+series+dbms)

---

## ❓ Discussion Questions
1. How do you determine the appropriate refresh rate for a real-time dashboard?
2. What are the trade-offs between different dashboard technologies (Streamlit vs Tableau vs custom)?
3. How can you ensure dashboard performance as data volume grows?
4. What are the best practices for handling multiple concurrent users?
5. How do you balance real-time accuracy with computational efficiency?
