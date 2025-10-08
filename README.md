# Time Series Analysis and Forecasting (w/ an Example)

_By the end of this chapter, you’ll have a solid foundation in **time series analysis**. We’ll work through a specific, practical problem to see how the concepts come together — but before we dive into that, we’ll first build the necessary intuition and technical understanding required to tackle it effectively._

---

## 1. Title & Research Question

**Title**  
_Forecasting the Solar Horizon: Leveraging Cyclic Feature Engineering with SARIMAX Models for Renewable Energy Load Management_

**Research Question**  
How can a **Seasonal AutoRegressive Integrated Moving Average with Exogenous variables (SARIMAX)** model, enhanced through **time-based cyclical feature engineering**, effectively forecast highly seasonal and volatile **solar power generation** patterns?

**Relevance**  
As global energy systems shift toward renewables, **solar energy forecasting** has become a cornerstone of smart grid management. Unlike fossil fuel plants, solar power output depends on **deterministic but variable external factors** such as sunlight hours, cloud cover, and seasonal cycles. The inherent **non-linearity** and **periodicity** in solar generation pose a challenge for traditional forecasting methods that assume linear trends.

Accurate solar generation forecasts are crucial for:

- **Grid stability:** Maintaining supply-demand balance and preventing outages.
- **Energy market optimization:** Enabling efficient electricity trading and pricing.
- **Resource management:** Scheduling of backup generation and storage resources.

By integrating **cyclical feature engineering** into SARIMAX, this study bridges statistical modeling with domain knowledge, achieving more accurate forecasts and operational insights.

---

## 2. Theory and Background

### 2.1 Understanding Time Series Data

A **time series** is an ordered sequence of observations recorded over time intervals — examples include hourly temperature, daily stock prices, or hourly solar power generation. Unlike standard datasets, time series data exhibit **temporal dependence**, meaning that past values influence future ones.

For instance, if solar generation was high at 1 PM, it’s likely to be high at 2 PM too — illustrating **autocorrelation**. This dependency structure is what time series models attempt to capture.

---

### 2.2 Components of Time Series

A time series can often be decomposed as:

$$
Y_t = T_t + S_t + C_t + \varepsilon_t
$$

| Component       | Description                            | Example in Solar Data                           |
| --------------- | -------------------------------------- | ----------------------------------------------- |
| **Trend**       | Long-term increase or decrease in data | Gradual increase in installed capacity          |
| **Seasonality** | Repeating patterns at fixed intervals  | Daily or yearly cycles due to daylight duration |
| **Cyclic**      | Longer, irregular oscillations         | Multi-year economic or policy cycles            |
| **Residual**    | Random noise or unexplained variation  | Sudden cloud cover or sensor errors             |

**Example:**  
A solar farm’s output peaks every day around noon (daily seasonality), dips on cloudy days (residuals), and shows higher peaks in summer than in winter (yearly seasonality).

---

### 2.3 Stationarity and Its Importance

A **stationary series** is one whose statistical properties (mean, variance, autocorrelation) remain constant over time. This is critical because ARIMA-based models assume that **the relationship between past and future remains stable**.

**Formal Definition:**

$$
E[Y_t] = \mu, \quad Var(Y_t) = \sigma^2, \quad Cov(Y_t, Y_{t-k}) = \gamma_k
$$

for all \( t \).

**Why it matters:**  
If the mean or variance shifts over time, using past behavior to predict the future becomes unreliable — leading to spurious results.

**Techniques to Achieve Stationarity:**

1. **Differencing:** \( \Delta Y*t = Y_t - Y*{t-1} \)
2. **Transformation:** Applying log or Box–Cox transformations to stabilize variance.
3. **Seasonal differencing:** Subtracting the value from one seasonal period earlier (e.g., \( Y*t - Y*{t-24} \) for hourly data).

**Example:**  
Hourly solar output increases from sunrise to noon and drops after sunset — making the mean non-constant. Differencing removes this recurring drift, enabling effective model fitting.

---

### 2.4 The Augmented Dickey–Fuller (ADF) Test

The **ADF test** formally checks for **stationarity** by testing whether a **unit root** exists in the series.

**Mathematical Formulation:**

$$
\Delta Y_t = \alpha + \beta t + \gamma Y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta Y_{t-i} + \varepsilon_t
$$

Where:

- \( \gamma \) tests whether a unit root is present (if \( \gamma = 0 \), non-stationary).
- \( p \) is the lag length to control for serial correlation.
- \( \Delta Y_t \) is the differenced series.

**Hypotheses:**

- \( H_0: \gamma = 0 \) → Unit root exists → Non-stationary.
- \( H_1: \gamma < 0 \) → No unit root → Stationary.

**Interpretation:**
If the **p-value < 0.05**, reject \( H_0 \) → series is **stationary**.  
If **p-value > 0.05**, fail to reject \( H_0 \) → series is **non-stationary**.

**Intuition:**  
The ADF test checks whether shocks to the system dissipate over time. If they persist indefinitely, the process has a unit root (non-stationary).

---

### 2.5 Autocorrelation and Partial Autocorrelation

**Autocorrelation** measures how correlated a time series is with its past values.  
Mathematically, the **autocorrelation function (ACF)** for lag \( k \) is:

$$
\rho_k = \frac{Cov(Y_t, Y_{t-k})}{Var(Y_t)}
$$

- High autocorrelation at small lags → strong short-term dependence.
- Rapid decay → stable and predictable process.
- Slow decay → non-stationary process.

The **Partial Autocorrelation Function (PACF)** isolates the direct effect of lag \( k \) on \( Y_t \), removing effects from intermediate lags.

**Interpretation of Plots:**

| Plot     | Meaning                                   | Model Identification         |
| -------- | ----------------------------------------- | ---------------------------- |
| **ACF**  | Shows correlation with all prior lags     | Used to identify MA(q) terms |
| **PACF** | Shows direct correlation with lag \( k \) | Used to identify AR(p) terms |

**Example Interpretation:**

- ACF cuts off after lag 2 → MA(2) model candidate.
- PACF cuts off after lag 2 → AR(2) model candidate.
- Both tail off → ARMA model.

---

## 3. Time Series Modeling Framework

### 3.1 ARIMA Model

![ACF Plot](src/ARIMA.png)

The **ARIMA** model combines three components: **AutoRegressive (AR)**, **Integrated (I)**, and **Moving Average (MA)**.

**Equation:**

$$
Y_t = c + \sum_{i=1}^{p}\phi_i Y_{t-i} + \sum_{j=1}^{q}\theta_j \varepsilon_{t-j} + \varepsilon_t
$$

Where:

- \( p \): order of AR part (number of lagged observations)
- \( d \): degree of differencing (to achieve stationarity)
- \( q \): order of MA part (number of lagged forecast errors)

**Intuition:**

- AR captures **persistence** — how past values influence the present.
- I ensures the series has a **stable mean**.
- MA smooths **shock effects** using past residuals.

---

Got it! Here’s a **clearer and more detailed rewrite** of that section:

---

### 3.2 Selecting ARIMA Parameters Using ACF & PACF

To effectively configure an **ARIMA model**, we need to choose the appropriate orders for the **AR (p)** and **MA (q)** components. The **Autocorrelation Function (ACF)** and **Partial Autocorrelation Function (PACF)** are key tools for this.

#### **Step 1: Examine the ACF Plot**

![ACF Plot](src/ACF.png)

- The **ACF** shows how the series correlates with its past values across different lags.
- **Interpretation for MA(q) selection:**

  - If the ACF **cuts off sharply** after lag ( q ), it indicates that the series’ current value depends mostly on the last ( q ) residuals → suggests **MA(q) model**.
  - If the ACF **tails off gradually**, the series may require an AR component.

#### **Step 2: Examine the PACF Plot**

![PACF plot](src/PACF.png)

- The **PACF** measures the direct correlation between the series and its lagged values, removing the influence of intermediate lags.
- **Interpretation for AR(p) selection:**

  - If the PACF **cuts off sharply** after lag ( p ), it suggests the current value depends primarily on the last ( p ) observations → use **AR(p) model**.
  - If the PACF **tails off gradually**, consider including an MA component.

#### **Step 3: Combine Insights for ARMA/ARIMA**

| Pattern in Plots                               | Recommended Model         |
| ---------------------------------------------- | ------------------------- |
| PACF cuts off after lag p, ACF tails gradually | AR(p) only                |
| ACF cuts off after lag q, PACF tails gradually | MA(q) only                |
| Both ACF & PACF tail off gradually             | ARMA(p, q) (both AR & MA) |

> **Tip:** For seasonal data, examine **seasonal lags** in the ACF/PACF to select SARIMA seasonal orders (P, D, Q).

**Intuition:**

- **AR (p)** captures persistence from past observations.
- **MA (q)** captures the impact of past shocks/residuals.
- By analyzing **cut-offs** and **gradual decays** in these plots, we can choose model orders that balance fit and generalization before fitting the ARIMA model.

---

### 3.3 SARIMA and SARIMAX Models

![ACF Plot](src/SARIMAX.png)
To handle **seasonality**, ARIMA extends to **SARIMA**:

$$
SARIMA(p,d,q)(P,D,Q)_m
$$

Where:

- \( P, D, Q \) represent seasonal AR, I, MA components.
- \( m \) = seasonal period (e.g., 24 for hourly data).

**SARIMAX** introduces **exogenous variables (X)** — predictors external to the target variable.

$$
SARIMAX(p,d,q)(P,D,Q)_m + X_t
$$

**Example Exogenous Variables:**

- Hour of day (cyclically encoded)
- Cloud cover, temperature
- Day of week, month

---

## 4. Problem Statement

We aim to forecast hourly **solar power generation** using a **SARIMAX(2,0,2)** model with engineered cyclic and lag features.

| Feature                          | Type      | Description              |
| -------------------------------- | --------- | ------------------------ |
| `utc_timestamp`                  | Index     | Time of observation      |
| `IT_solar_generation`            | Target    | Solar generation (MW)    |
| `hour_sin`, `hour_cos`           | Exogenous | Hour of day encoding     |
| `dayofweek_sin`, `dayofweek_cos` | Exogenous | Weekly cyclicity         |
| `month_sin`, `month_cos`         | Exogenous | Annual cyclicity         |
| `lag_1`–`lag_24`                 | Exogenous | Previous 24-hour outputs |

**Objective:**  
Minimize RMSE and MAE while maintaining interpretability.

---

## 5. Model Implementation and Feature Engineering

### 5.1 Cyclic Feature Engineering

To capture cyclical nature (e.g., 23:00 ≈ 00:00), encode using sine and cosine transforms:

$$
f_{\sin} = \sin\left(2\pi \frac{t}{P}\right), \quad f_{\cos} = \cos\left(2\pi \frac{t}{P}\right)
$$

Where \( P \) is the period (24 for hours, 7 for days, 12 for months).

### 5.2 Lag Features

Lag features help capture short-term dependencies:

$$
lag_k = Y_{t-k}
$$

For example, \( lag*1 \) (previous hour) and \( lag*{24} \) (same hour previous day) help the model learn temporal continuity.

### 5.3 Pseudocode

```pseudocode
LOAD dataset
CREATE features: sin/cos(hour), sin/cos(dayofweek), sin/cos(month)
CREATE lag_1 … lag_24 of target variable
SPLIT data into train/test
FIT SARIMAX(2,0,2) with exog = cyclic + lag features
EVALUATE using RMSE and MAE
```

---

## 6. Results and Evaluation

| Metric   | Train     | Test      |
| -------- | --------- | --------- |
| **MAE**  | 169.06 MW | 323.22 MW |
| **RMSE** | 291.31 MW | 415.86 MW |
| **R²**   | 0.9904    | 0.9713    |

**Interpretation:**

- Explains **97%** of variance on unseen data.
- Low RMSE indicates consistent accuracy.
- MAE is a robust error measure unaffected by zero generation periods.

**Visual Insight:**  
Predicted and actual curves align across daily cycles — peaks and troughs match solar patterns effectively.

---

## 7. Discussion

1. **Comparison to Neural Networks:**  
   While LSTMs may outperform SARIMAX, interpretability and robustness make SARIMAX valuable for grid-level decisions.

2. **Scalability:**  
   The approach generalizes to **wind**, **energy demand**, and **EV charging** forecasting.

3. **Improvements:**
   - Integrate weather forecasts.
   - Use hybrid models (SARIMAX + XGBoost).
   - Incorporate multi-seasonality (daily + yearly).

---

## 8. References

1. Box, G. E., & Jenkins, G. M. (1970). _Time Series Analysis: Forecasting and Control._ Holden-Day.
2. Dickey, D. A., & Fuller, W. A. (1979). _Distribution of the estimators for autoregressive time series with a unit root._ _JASA_, 74(366a), 427–431.
3. Hyndman, R. J., & Athanasopoulos, G. (2021). _Forecasting: Principles and Practice (3rd ed.)_. OTexts.
4. Hamilton, J. D. (1994). _Time Series Analysis._ Princeton University Press.
5. [github.com/kiranss777](https://github.com/kiranss777/Data-Science-Projects/tree/main/Time%20Series%20Forecasting%20using%20ARIMA%20and%20SARIMAX)
