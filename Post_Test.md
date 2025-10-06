# Post-Workshop Assessment
## Time Series Analysis, Forecasting and Real-Time Dashboards

### Instructions
This post-workshop assessment evaluates the knowledge and skills you have gained during the workshop. Please apply the concepts, techniques, and tools you learned to answer these questions.

**Time limit: 60 minutes**
**Total questions: 35**
**Format: Multiple choice, short answer, and practical exercises**

---

## Section 1: Theoretical Knowledge (Questions 1-15)

### Multiple Choice Questions

1. **Which of the following tests can be used to determine stationarity in time series data?**
   - A) Dickey-Fuller test
   - B) Shapiro-Wilk test
   - C) Chi-square test
   - D) F-test

2. **What are the parameters p, d, q in an ARIMA(p,d,q) model?**
   - A) p=periodicity, d=differencing, q=quantile
   - B) p=partial autocorrelation, d=differencing, q=q-test
   - C) p=autoregressive order, d=differencing, q=moving average order
   - D) p=period, d=density, q=quality

3. **Which method is most appropriate for short-term forecasting with seasonal patterns?**
   - A) Simple Linear Regression
   - B) TBATS (Trigonometric seasonality, Box-Cox transformation, ARMA errors, Trend, Seasonal components)
   - C) K-means clustering
   - D) Principal Component Analysis

4. **What is the main advantage of Facebook Prophet over traditional ARIMA models?**
   - A) Better for non-seasonal data only
   - B) Automatic detection of holidays and special events
   - C) Requires manual parameter tuning
   - D) Cannot handle missing data

5. **Which of these metrics is MOST important for evaluating forecasting models with percentage errors?**
   - A) Mean Absolute Error (MAE)
   - B) Mean Absolute Percentage Error (MAPE)
   - C) Root Mean Square Error (RMSE)
   - D) Mean Squared Error (MSE)

---

## Section 2: Practical Application (Questions 16-25)

### Scenario-Based Questions

16. **You have monthly sales data for a retail store showing increasing trend and yearly seasonality. Which forecasting approach would you recommend?**
    - A) Simple Moving Average
    - B) Seasonal ARIMA (SARIMA)
    - C) Linear Regression on time index only
    - D) Naïve forecast

17. **For a real-time anomaly detection system monitoring server CPU usage, which approach would be most appropriate?**
    - A) Z-score method with fixed threshold
    - B) Adaptive threshold using rolling statistics
    - C) ARIMA forecasting with residuals analysis
    - D) All of the above could work depending on requirements

18. **When building a dashboard for executive reporting, which visualization type is LEAST appropriate for time series data?**
    - A) Line chart with trend lines
    - B) Heat map
    - C) Area chart
    - D) Candlestick chart

---

### Code Analysis Questions

19. **Which of these code snippets correctly implements seasonal decomposition using statsmodels?**
    ```python
    # Option A
    from statsmodels.tsa.seasonal import seasonal_decompose
    decomposition = seasonal_decompose(data, model='additive', period=12)

    # Option B
    from statsmodels.tsa.api import seasonal_decompose
    decomposition = seasonal_decompose(data, freq=12)

    # Option C
    from statsmodels.tsa.arima.model import seasonal_decompose
    decomposition = seasonal_decompose(data, seasonal=True)
    ```
    - A) Option A
    - B) Option B
    - C) Option C

20. **What is the correct way to handle missing values in time series data before forecasting?**
    - A) Always delete missing observations
    - B) Use forward fill (ffill) or backward fill (bfill)
    - C) Use linear interpolation
    - D) All of the above, depending on context

---

### Short Answer Questions

21. **Explain the concept of "differencing" in ARIMA models and why it is necessary.**

22. **Describe how you would evaluate and compare two different forecasting models.**

23. **What are the key considerations when implementing real-time dashboards for business users?**

24. **Explain the concept of "rolling forecast" and its advantages over single-point forecasting.**

25. **Describe the components and workflow of a complete time series forecasting pipeline.**

---

## Section 3: Practical Exercises (Questions 26-35)

### Scenario 1: Retail Sales Forecasting

26. **You have been given daily sales data for a coffee shop chain with multiple stores. The data shows:
   - Strong daily seasonality (higher sales during morning hours)
   - Weekly seasonality (lower sales on weekends)
   - Increasing trend over months
   - Occasional outliers due to promotions

   Develop a forecasting strategy:
   a) Which preprocessing steps would you take?
   b) Which modeling approach would you recommend?
   c) How would you validate your model?
   d) What metrics would you use to evaluate performance?**

---

### Scenario 2: Anomaly Detection in IoT Sensors

27. **You are building an anomaly detection system for industrial sensors measuring temperature in a manufacturing plant. Key requirements:
   - Real-time detection within 10 seconds
   - Low false positive rate (< 1%)
   - Adapt to gradual changes in normal operating ranges

   Design the anomaly detection approach:
   a) Which algorithm(s) would you consider?
   b) How would you set up the alerting mechanism?
   c) How would you adapt to concept drift?
   d) What validation approach would you use?**

---

### Scenario 3: Dashboard Implementation

28. **You need to create a real-time dashboard for a logistics company showing:
   - Delivery status over time
   - Route efficiency metrics
   - Customer satisfaction trends
   - Equipment utilization

   Answer the following:
   a) What data sources would you need?
   b) Which visualization types would be most effective?
   c) How would you handle data refresh rates?
   d) What security considerations should you address?
   e) How would you optimize dashboard performance?**

---

### Code Completion Exercises

29. **Complete this ARIMA model fitting code:**
   ```python
   import pandas as pd
   from statsmodels.tsa.arima.model import ARIMA

   # Load data
   data = pd.read_csv('sales_data.csv', index_col='date', parse_dates=True)

   # Fit ARIMA model (complete the code)
   model = ARIMA(___, order=(___, ___, ___))
   results = model.fit()

   # Make predictions
   predictions = results.predict(start=___, end=___)
   ```

30. **Write the code to create an interactive Streamlit plot:**
   ```python
   # Streamlit app structure for time series visualization
   import streamlit as st
   import plotly.express as px

   # Complete the code below
   st.title("Time Series Dashboard")

   # Data loading
   # [Complete this section]

   # Time series plot
   # [Complete this section]

   # Add interactive elements
   # [Complete this section]
   ```

---

### Troubleshooting Exercises

31. **Your ARIMA model is showing non-stationary residuals. What steps would you take to diagnose and fix this issue?**

32. **Your real-time dashboard is experiencing performance issues with high data volumes. How would you optimize it?**

33. **Your forecasting model performs well on historical data but poorly on recent unseen data. What could be causing this and how would you address it?**

---

### Advanced Concepts

34. **Explain the differences between univariate and multivariate time series forecasting. When would you use each approach?**

35. **Describe advanced techniques for handling seasonality in time series data, including Fourier transforms and seasonal ARIMA extensions.**

---

## Assessment Rubric

### Mastery Levels:
- **Foundation (0-17 correct)**: Basic understanding achieved
- **Proficient (18-27 correct)**: Good practical application
- **Expert (28-35 correct)**: Advanced implementation skills

### Scoring Guidelines:
- Multiple choice: +1 point per correct answer
- Scenario analysis: +2-5 points based on completeness and accuracy
- Short answer: +1-3 points for comprehensive responses
- Code exercises: +1-2 points for correct solutions
- Problem-solving: +1-3 points for practical approaches

**Expected completion time: 50-60 minutes**

**This assessment may include practical coding elements that require workshop-acquired skills**

---

## Certification Criteria

To receive your Time Series Analysis Certificate, you must achieve:
- **Minimum score: 60% (21/35 correct)**
- **Successful completion of practical exercises**
- **Demonstrated understanding of core concepts**

### Certificate Levels:
- **Participation**: Completion of post-assessment (any score)
- **Completion**: Minimum 60% score
- **Excellence**: 80% or higher score with outstanding practical work

**Note: This assessment evaluates application of workshop learnings. Performance directly reflects the quality of instruction received and skills acquired during the program.**
