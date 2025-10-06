# Session 1 Quiz: Time Series Fundamentals
## Assessment - 20 Questions
## Time Limit: 30 minutes

---

## **Part 1: Multiple Choice (2 points each)**

**1.** Which of the following is NOT a characteristic of time series data?
- A) Observations are collected in chronological order
- B) Data points must be equally spaced in time
- C) The same variable is measured repeatedly over time
- D) Observations can be at irregular intervals

**2.** In time series decomposition, what does the "residual" component represent?
- A) The underlying trend in the data
- B) Regular seasonal fluctuations
- C) Unexplained variation or noise
- D) Long-term directional movement

**3.** A stationary time series has which of the following properties?
- A) Constant mean, variance, and autocorrelation structure
- B) Mean that varies with time
- C) Autocorrelation that changes with lag
- D) Variance that increases exponentially

**4.** Which statistical test is commonly used to test for stationarity?
- A) T-test
- B) Augmented Dickey-Fuller (ADF) test
- C) Chi-square test
- D) ANOVA

**5.** What is the primary purpose of differencing in time series analysis?
- A) To smooth the data
- B) To achieve stationarity by removing trends
- C) To normalize the data distribution
- D) To handle missing values

**6.** Which method handles missing values by using the last valid observation?
- A) Forward fill
- C) Linear interpolation
- B) Backward fill
- D) Polynomial interpolation

---

## **Part 2: True/False (1 point each)**

**7.** Time series data must always be collected at regular intervals to be analyzed.

**8.** Seasonality can only occur at fixed intervals like daily, weekly, or monthly.

**9.** All non-stationary series can be made stationary through differencing.

**10.** ACF plots show the correlation between a time series and its lagged values.

---

## **Part 3: Short Answer (3 points each)**

**11.** Name and briefly describe the four main components of time series decomposition.

**12.** Explain why stationarity is important for forecasting models.

**13.** Describe three different methods for handling missing values in time series data.

**14.** What is the difference between trend and cyclic components in time series analysis?

---

## **Part 4: Practical Application (5 points each)**

**15.** You have daily sales data for a retail store. The data shows:
- Overall increasing trend over 2 years
- Strong weekly seasonality (higher sales on weekends)
- Some missing values due to store closures

   Describe your preprocessing approach, including how you would handle the components and missing values.

**16.** Explain how you would assess whether a time series is suitable for ARIMA modeling. Include specific statistical tests and visual checks you would perform.

---

## **Answer Key**

### Part 1: Multiple Choice
1. B (Data points don't need to be equally spaced)
2. C (Residual represents unexplained variation/noise)
3. A (Stationary series have constant statistical properties)
4. B (ADF test specifically tests for stationarity)
5. B (Differencing removes trends to achieve stationarity)
6. A (Forward fill uses last valid observation)

### Part 2: True/False
7. **False** (Irregularly spaced data can also be analyzed using suitable methods)
8. **False** (Seasonality can occur at any regular interval)
9. **False** (Some series may require other transformations)
10. **True** (ACF measures correlation with lagged values)

### Part 3: Short Answer
11. **Trend**: Long-term directional movement
    **Seasonality**: Regular, repeating patterns at fixed intervals
    **Cyclic**: Long-term oscillations not of fixed frequency
    **Residual**: Random noise or unexplained variation

12. Stationarity ensures that statistical properties of the data don't change over time, which allows forecasting models to make reliable predictions. Non-stationary data can lead to spurious regression results and unreliable forecasts.

13. **Forward Fill**: Use last valid observation to fill gaps (good for slowly changing data)
    **Backward Fill**: Use next valid observation (useful at beginning of series)
    **Linear Interpolation**: Fill gaps with linear interpolation between known points
    **Mean/Median Imputation**: Replace with series mean or median (simple but may distort patterns)

14. **Trend**: Long-term directional movement that persists over the entire dataset (e.g., increasing sales over decades)
    **Cyclic**: Long-term oscillations that are not of fixed frequency and often related to business/market cycles (can last 2+ years, unlike seasonality which has fixed periods)

### Part 4: Practical Application
15. **Preprocessing Approach:**
    - **Visual Inspection**: Plot the data to confirm trend and seasonality
    - **Handle Missing Values**: Forward fill for weekends/holidays when stores are closed, as sales should be similar to previous periods
    - **Stationarity Testing**: Likely needs first differencing to remove trend, seasonal differencing if weekly patterns are strong
    - **Feature Creation**: Add date features (day of week, month) for modeling
    - **Resampling**: Ensure daily frequency, handle any irregular spacing

16. **Assessing ARIMA Suitability:**
    - **Visual Checks**: Time series plot for trends/seasonality, rolling mean/variance for stationarity
    - **Statistical Tests**: ADF/KPSS tests for stationarity, determine differencing order (d)
    - **ACF/PACF Analysis**: Plot autocorrelation/partial autocorrelation to identify AR(p) and MA(q) orders
    - **Model Selection**: Compare AIC/BIC across different parameter combinations
    - **Residual Diagnostics**: Check if residuals are white noise (no autocorrelation, normally distributed)

---

**Grading Rubric:**
- Part 1: 12 points (6 questions × 2 points)
- Part 2: 4 points (4 questions × 1 point)
- Part 3: 12 points (4 questions × 3 points)
- Part 4: 10 points (2 questions × 5 points)
- **Total: 38 points**

**Passing Score: 70% (27/38 points)**

**Time Spent: ________ minutes**

*Note: This quiz assesses understanding of Session 1 concepts. Review materials if score is below passing threshold.*
