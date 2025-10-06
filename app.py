import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis Workshop",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .sidebar-content {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Generate sample time series data
@st.cache_data
def generate_sample_data():
    np.random.seed(42)
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')

    # Sales data with trend, seasonality, and noise
    n_points = len(dates)
    trend = np.linspace(100, 200, n_points)
    seasonal = 20 * np.sin(2 * np.pi * np.arange(n_points) / 365.25) + \
               10 * np.sin(2 * np.pi * np.arange(n_points) / 7)
    noise = np.random.normal(0, 5, n_points)
    sales = trend + seasonal + noise

    # Temperature data
    temp_trend = np.linspace(20, 25, n_points)
    temp_seasonal = 10 * np.sin(2 * np.pi * np.arange(n_points) / 365.25) + \
                    5 * np.sin(2 * np.pi * np.arange(n_points) / 7)
    temp_noise = np.random.normal(0, 2, n_points)
    temperature = temp_trend + temp_seasonal + temp_noise

    # Stock price data
    stock_returns = np.random.normal(0.0005, 0.02, n_points)
    stock_price = 100 * np.exp(np.cumsum(stock_returns))

    df = pd.DataFrame({
        'date': dates,
        'sales': sales,
        'temperature': temperature,
        'stock_price': stock_price
    })

    return df

# Main application
def main():
    # Sidebar
    st.sidebar.title("📊 Time Series Workshop")
    st.sidebar.markdown("---")

    # Navigation
    pages = {
        "🏠 Home": "home",
        "📈 Time Series Fundamentals": "fundamentals",
        "🔍 Data Exploration": "exploration",
        "📊 Statistical Forecasting": "statistical",
        "🤖 Machine Learning": "ml",
        "🚨 Anomaly Detection": "anomaly",
        "📱 Real-Time Dashboards": "dashboard",
        "🛠️ Interactive Tools": "tools",
        "📚 Resources": "resources"
    }

    choice = st.sidebar.radio("Navigate to:", list(pages.keys()))

    # Load data
    df = generate_sample_data()

    # Page content
    page_function = pages[choice]
    if page_function == "home":
        show_home_page(df)
    elif page_function == "fundamentals":
        show_fundamentals_page(df)
    elif page_function == "exploration":
        show_exploration_page(df)
    elif page_function == "statistical":
        show_statistical_page(df)
    elif page_function == "ml":
        show_ml_page(df)
    elif page_function == "anomaly":
        show_anomaly_page(df)
    elif page_function == "dashboard":
        show_dashboard_page(df)
    elif page_function == "tools":
        show_tools_page(df)
    elif page_function == "resources":
        show_resources_page()

def show_home_page(df):
    st.markdown('<h1 class="main-header">🎯 Time Series Analysis Workshop</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>Welcome to the Interactive Time Series Workshop!</h3>
        <p>This application provides hands-on experience with time series analysis, forecasting,
        and real-time dashboard development. Explore different techniques, visualize data, and
        build forecasting models.</p>
    </div>
    """, unsafe_allow_html=True)

    # Quick overview metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Data Points", f"{len(df):,}", "4 years of daily data")

    with col2:
        st.metric("Latest Sales", f"${df['sales'].iloc[-1]:.0f}",
                 f"{df['sales'].pct_change().iloc[-1]:.1%}")

    with col3:
        st.metric("Temperature", f"{df['temperature'].iloc[-1]:.1f}°C",
                 f"{df['temperature'].pct_change().iloc[-1]:.1%}")

    with col4:
        st.metric("Stock Price", f"${df['stock_price'].iloc[-1]:.2f}",
                 f"{df['stock_price'].pct_change().iloc[-1]:.1%}")

    # Overview chart
    st.markdown('<h2 class="section-header">📊 Data Overview</h2>', unsafe_allow_html=True)

    fig = px.line(df, x='date', y=['sales', 'temperature', 'stock_price'],
                  title='Time Series Overview',
                  labels={'date': 'Date', 'value': 'Value', 'variable': 'Series'})
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Workshop structure
    st.markdown('<h2 class="section-header">📚 Workshop Structure</h2>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### Session 1-2: Fundamentals
        - Time Series Components
        - Stationarity Analysis
        - Data Preprocessing
        - Basic Visualization
        """)

        st.markdown("""
        ### Session 3-4: Statistical Methods
        - Moving Averages
        - Exponential Smoothing
        - ARIMA Models
        - Model Evaluation
        """)

    with col2:
        st.markdown("""
        ### Session 5-6: Machine Learning
        - Regression Approaches
        - Ensemble Methods
        - Neural Networks
        - Advanced Algorithms
        """)

        st.markdown("""
        ### Session 7-8: Applications
        - Anomaly Detection
        - Real-Time Dashboards
        - Production Deployment
        - Case Studies
        """)

def show_fundamentals_page(df):
    st.markdown('<h1 class="main-header">📈 Time Series Fundamentals</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>Understanding Time Series Components</h3>
        <p>Every time series can be decomposed into four main components: Trend, Seasonality,
        Cyclic patterns, and Residual (noise). Understanding these components is crucial for
        effective forecasting.</p>
    </div>
    """, unsafe_allow_html=True)

    # Component decomposition demo
    col1, col2 = st.columns([2, 1])

    with col1:
        # Interactive decomposition
        series_choice = st.selectbox("Select time series:",
                                    ["sales", "temperature", "stock_price"])

        # Simple decomposition
        series = df[series_choice].values
        n = len(series)

        # Trend (moving average)
        window = 30
        trend = pd.Series(series).rolling(window=window, center=True).mean().values

        # Seasonality (approximate)
        detrended = series - trend
        seasonality = np.zeros(n)
        for i in range(365):  # Daily seasonality approximation
            indices = np.arange(i, n, 365)
            if len(indices) > 0:
                seasonality[i::365] = np.mean(detrended[indices])

        # Residual
        residual = detrended - seasonality

        # Visualization
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['date'], y=series, name='Original', mode='lines'))
        fig.add_trace(go.Scatter(x=df['date'], y=trend, name='Trend', mode='lines', line=dict(dash='dash')))
        fig.add_trace(go.Scatter(x=df['date'], y=seasonality, name='Seasonality', mode='lines', line=dict(dash='dot')))
        fig.add_trace(go.Scatter(x=df['date'], y=residual, name='Residual', mode='lines', opacity=0.7))

        fig.update_layout(title=f'Time Series Decomposition - {series_choice.title()}',
                         height=500)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("""
        ### Components Explained:

        **📈 Trend**: Long-term direction
        - Increasing/decreasing pattern
        - Spans the entire period

        **🔄 Seasonality**: Regular patterns
        - Repeats at fixed intervals
        - Daily, weekly, monthly cycles

        **🔁 Cyclic**: Irregular patterns
        - Longer-term oscillations
        - Not fixed frequency

        **🎲 Residual**: Random noise
        - Unexplained variation
        - What models try to minimize
        """)

def show_exploration_page(df):
    st.markdown('<h1 class="main-header">🔍 Data Exploration</h1>', unsafe_allow_html=True)

    # Interactive exploration tools
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="sidebar-content">', unsafe_allow_html=True)
        st.subheader("📊 Data Properties")

        series = st.selectbox("Analyze series:", ["sales", "temperature", "stock_price"])
        data = df[series]

        # Basic statistics
        st.metric("Mean", f"{data.mean():.2f}")
        st.metric("Std Dev", f"{data.std():.2f}")
        st.metric("Min", f"{data.min():.2f}")
        st.metric("Max", f"{data.max():.2f}")

        # Stationarity tests
        from statsmodels.tsa.stattools import adfuller

        result = adfuller(data.dropna())
        p_value = result[1]

        st.metric("ADF p-value", f"{p_value:.3f}")

        if p_value < 0.05:
            st.success("✅ Stationary")
        else:
            st.warning("⚠️ Non-stationary")

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        # Interactive plots
        st.subheader("Interactive Visualization")

        chart_type = st.selectbox("Chart type:", ["Line Plot", "Histogram", "Box Plot", "ACF/PACF"])

        if chart_type == "Line Plot":
            fig = px.line(df, x='date', y=series, title=f'{series.title()} Time Series')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Histogram":
            fig = px.histogram(df, x=series, title=f'{series.title()} Distribution')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Box Plot":
            # Create box plot by year
            df['year'] = df['date'].dt.year
            fig = px.box(df, x='year', y=series, title=f'{series.title()} by Year')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "ACF/PACF":
            # Placeholder for ACF/PACF plots
            st.info("ACF/PACF plots would be implemented with statsmodels")

def show_statistical_page(df):
    st.markdown('<h1 class="main-header">📊 Statistical Forecasting</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>Traditional Forecasting Methods</h3>
        <p>Statistical forecasting relies on mathematical models that capture patterns
        in historical data. These methods are interpretable and often very effective
        for many business applications.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        method = st.selectbox("Select method:", ["Simple Moving Average", "Exponential Smoothing", "ARIMA"])

        window = st.slider("Window/Period:", 3, 50, 7)

        if method == "ARIMA":
            p = st.slider("AR order (p):", 0, 5, 1)
            d = st.slider("Differencing (d):", 0, 2, 1)
            q = st.slider("MA order (q):", 0, 5, 1)

    with col2:
        series = st.selectbox("Forecast series:", ["sales", "temperature"], key="stat_series")

        # Simple forecasting demo
        data = df[series].values[-200:]  # Last 200 points

        if method == "Simple Moving Average":
            forecast = pd.Series(data).rolling(window=window).mean()
            forecast_values = [data[-1]] * (len(data) // 4)  # Extend forecast

        elif method == "Exponential Smoothing":
            alpha = 2 / (window + 1)  # Simple approximation
            forecast = pd.Series(data).ewm(alpha=alpha).mean()
            forecast_values = [forecast.iloc[-1]] * (len(data) // 4)

        else:  # ARIMA placeholder
            from statsmodels.tsa.arima.model import ARIMA
            try:
                model = ARIMA(data, order=(p, d, q))
                model_fit = model.fit()
                forecast = model_fit.fittedvalues
                forecast_values = model_fit.forecast(steps=len(data)//4)
            except:
                st.error("ARIMA fitting failed - check parameters")
                forecast = pd.Series(data)
                forecast_values = [data[-1]] * (len(data) // 4)

        # Visualization
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=data, name='Actual', mode='lines'))
        if method != "ARIMA" or 'forecast' in locals():
            fig.add_trace(go.Scatter(y=forecast, name='Fitted', mode='lines', line=dict(dash='dash')))

            # Add forecast extension
            extended_x = list(range(len(data), len(data) + len(forecast_values)))
            fig.add_trace(go.Scatter(x=extended_x, y=forecast_values, name='Forecast',
                                   mode='lines', line=dict(color='red', dash='dot')))

        fig.update_layout(title=f'{method} Forecasting - {series.title()}', height=400)
        st.plotly_chart(fig, use_container_width=True)

def show_ml_page(df):
    st.markdown('<h1 class="main-header">🤖 Machine Learning for Forecasting</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>ML Approaches to Time Series</h3>
        <p>Machine learning methods can capture complex patterns that traditional
        statistical approaches might miss. These methods treat forecasting as a
        supervised learning problem.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        ml_method = st.selectbox("ML Method:", ["Linear Regression", "Random Forest", "Gradient Boosting"])

        # Model parameters
        forecast_horizon = st.slider("Forecast horizon:", 1, 30, 7)
        test_split = st.slider("Test set %:", 10, 50, 20)

    with col2:
        series = st.selectbox("Series:", ["sales", "temperature"], key="ml_series")
        data = df[series].values

        # Create features (simple lag features for demo)
        def create_features(data, lag_steps=5):
            X, y = [], []
            for i in range(lag_steps, len(data)):
                X.append(data[i-lag_steps:i])
                y.append(data[i])
            return np.array(X), np.array(y)

        X, y = create_features(data)

        # Split data
        split_idx = int(len(X) * (1 - test_split/100))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Simple model training (placeholder)
        if ml_method == "Linear Regression":
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
        elif ml_method == "Random Forest":
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=50, random_state=42)
        else:  # Gradient Boosting
            from sklearn.ensemble import GradientBoostingRegressor
            model = GradientBoostingRegressor(n_estimators=50, random_state=42)

        # Train model
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        # Calculate error
        from sklearn.metrics import mean_squared_error, r2_score
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        # Visualization
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=y_test, name='Actual', mode='lines'))
        fig.add_trace(go.Scatter(y=predictions, name='Predicted', mode='lines', line=dict(dash='dash')))

        fig.update_layout(title=f'{ml_method} Predictions - {series.title()}',
                         height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Metrics
        st.metric("MSE", f"{mse:.2f}")
        st.metric("R² Score", f"{r2:.3f}")

def show_anomaly_page(df):
    st.markdown('<h1 class="main-header">🚨 Anomaly Detection</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>Identifying Unusual Patterns</h3>
        <p>Anomaly detection helps identify data points or patterns that deviate
        significantly from the norm. This is crucial for fraud detection,
        system monitoring, and quality control.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        method = st.selectbox("Detection method:", ["Z-Score", "IQR", "Moving Average"])

        threshold = st.slider("Threshold:", 1.0, 5.0, 3.0)

    with col2:
        series = st.selectbox("Analyze series:", ["sales", "temperature"], key="anomaly_series")
        data = df[series].values[-500:]  # Last 500 points for clearer visualization

        # Simple anomaly detection
        if method == "Z-Score":
            mean_val = np.mean(data)
            std_val = np.std(data)
            z_scores = (data - mean_val) / std_val
            anomalies = np.abs(z_scores) > threshold

        elif method == "IQR":
            Q1 = np.percentile(data, 25)
            Q3 = np.percentile(data, 75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            anomalies = (data < lower_bound) | (data > upper_bound)

        else:  # Moving Average
            ma = pd.Series(data).rolling(window=20).mean()
            residuals = np.abs(data - ma)
            threshold_value = threshold * np.std(residuals.dropna())
            anomalies = residuals > threshold_value

        # Visualization
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=data, name='Data', mode='lines'))

        # Highlight anomalies
        anomaly_indices = np.where(anomalies)[0]
        if len(anomaly_indices) > 0:
            fig.add_trace(go.Scatter(x=anomaly_indices, y=data[anomaly_indices],
                                   name='Anomalies', mode='markers',
                                   marker=dict(color='red', size=8)))

        fig.update_layout(title=f'Anomaly Detection - {series.title()} ({method})',
                         height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.metric("Anomalies Detected", f"{np.sum(anomalies)}")

def show_dashboard_page(df):
    st.markdown('<h1 class="main-header">📱 Real-Time Dashboard</h1>', unsafe_allow_html=True)

    # Simulate real-time updates
    if st.button("🔄 Simulate Real-Time Update"):
        st.rerun()

    # Dashboard layout
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Current Sales", f"${df['sales'].iloc[-1]:.0f}",
                 f"{df['sales'].pct_change().iloc[-1]:.1%}")
        fig = px.line(df.tail(30), x='date', y='sales', title='Recent Sales Trend')
        fig.update_layout(height=250, margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.metric("Temperature", f"{df['temperature'].iloc[-1]:.1f}°C",
                 f"{df['temperature'].pct_change().iloc[-1]:.1%}")
        fig = px.line(df.tail(30), x='date', y='temperature', title='Temperature Trend')
        fig.update_layout(height=250, margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        st.metric("Stock Price", f"${df['stock_price'].iloc[-1]:.2f}",
                 f"{df['stock_price'].pct_change().iloc[-1]:.1%}")
        fig = px.line(df.tail(30), x='date', y='stock_price', title='Stock Price Trend')
        fig.update_layout(height=250, margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig, use_container_width=True)

    # Interactive dashboard
    st.markdown('<h2 class="section-header">🎛️ Interactive Analytics</h2>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        date_range = st.date_input("Date Range",
                                  [df['date'].min().date(), df['date'].max().date()],
                                  min_value=df['date'].min().date(),
                                  max_value=df['date'].max().date())

        selected_metrics = st.multiselect("Select metrics:",
                                         ['sales', 'temperature', 'stock_price'],
                                         ['sales'])

    with col2:
        if selected_metrics:
            filtered_df = df[(df['date'].dt.date >= date_range[0]) &
                           (df['date'].dt.date <= date_range[1])]

            fig = px.line(filtered_df, x='date', y=selected_metrics,
                         title='Selected Metrics Over Time')
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

def show_tools_page(df):
    st.markdown('<h1 class="main-header">🛠️ Interactive Tools</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>Data Upload and Analysis Tools</h3>
        <p>Experiment with your own time series data or use the provided tools
        to analyze patterns and build forecasts.</p>
    </div>
    """, unsafe_allow_html=True)

    # File upload
    uploaded_file = st.file_uploader("Upload your time series data (CSV)",
                                    type=['csv'])

    if uploaded_file is not None:
        user_df = pd.read_csv(uploaded_file)
        st.dataframe(user_df.head())

        # Basic analysis
        if len(user_df.columns) > 1:
            date_col = st.selectbox("Select date column:", user_df.columns)
            value_col = st.selectbox("Select value column:", user_df.columns)

            # Convert to datetime if needed
            try:
                user_df[date_col] = pd.to_datetime(user_df[date_col])
                user_df = user_df.sort_values(date_col)

                fig = px.line(user_df, x=date_col, y=value_col,
                             title='Your Time Series Data')
                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Error processing data: {e}")

    st.markdown("---")

    # Forecasting tool
    st.subheader("🚀 Quick Forecasting Tool")

    col1, col2 = st.columns(2)

    with col1:
        forecast_series = st.selectbox("Select series to forecast:", ["sales", "temperature"])
        forecast_periods = st.slider("Forecast periods ahead:", 1, 30, 7)

    with col2:
        if st.button("Generate Forecast"):
            # Simple naive forecast for demo
            last_value = df[forecast_series].iloc[-1]
            forecast_values = [last_value] * forecast_periods

            # Add some random variation
            forecast_values = [val + np.random.normal(0, df[forecast_series].std()*0.1)
                             for val in forecast_values]

            st.success("✅ Forecast generated!")

            fig = go.Figure()
            fig.add_trace(go.Scatter(y=df[forecast_series].tail(50), name='Historical', mode='lines'))
            fig.add_trace(go.Scatter(y=forecast_values, name='Forecast',
                                   mode='lines', line=dict(dash='dash', color='red')))
            st.plotly_chart(fig, use_container_width=True)

def show_resources_page():
    st.markdown('<h1 class="main-header">📚 Resources & Learning</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <h3>Workshop Resources</h3>
        <p>Continue your learning journey with these additional resources,
        tutorials, and best practices for time series analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 📖 Recommended Books
        - "Forecasting: Principles and Practice" by Hyndman & Athanasopoulos
        - "Time Series Analysis and Its Applications" by Shumway & Stoffer
        - "Practical Time Series Analysis" by Aileen Nielsen

        ### 🌐 Online Courses
        - Coursera: Time Series Analysis by Penn State
        - Udacity: Introduction to Time Series
        - DataCamp: Time Series with Python

        ### 🛠️ Tools & Libraries
        - statsmodels (Python)
        - forecast (R)
        - prophet (Facebook)
        - darts (Unified ML framework)
        """)

    with col2:
        st.markdown("""
        ### 📊 Key Concepts
        - **Stationarity**: Constant mean, variance, autocovariance
        - **Autocorrelation**: Correlation with lagged versions
        - **Decomposition**: Trend + Seasonality + Residual
        - **Model Selection**: AIC, BIC, cross-validation

        ### 🎯 Best Practices
        - Always check for stationarity
        - Validate models with holdout sets
        - Consider multiple forecasting approaches
        - Monitor model performance over time

        ### 🤝 Community
        - Stack Overflow (time-series tag)
        - Cross Validated
        - Kaggle kernel discussions
        - LinkedIn Time Series groups
        """)

    # Links to external resources
    st.markdown("---")
    st.subheader("🔗 External Links")

    resources = {
        "📈 pandas documentation": "https://pandas.pydata.org/docs/",
        "🧮 statsmodels": "https://www.statsmodels.org/stable/index.html",
        "📊 plotly": "https://plotly.com/python/",
        "🎨 matplotlib": "https://matplotlib.org/",
        "🌟 streamlit": "https://docs.streamlit.io/",
        "⚡ scikit-learn": "https://scikit-learn.org/stable/",
        "📚 Time Series Learning": "https://otexts.com/fpp3/"
    }

    for name, url in resources.items():
        st.markdown(f"- [{name}]({url})")

def show_session_content_page():
    st.markdown('<h1 class="main-header">📋 Session Content</h1>', unsafe_allow_html=True)
    st.info("Detailed session content will be implemented in the Sessions/ directory")

if __name__ == "__main__":
    main()
