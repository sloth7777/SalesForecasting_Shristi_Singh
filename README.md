# 📈 Intelligent Sales Forecasting and Demand Analysis Dashboard

## 📌 Project Overview

This project develops an end-to-end intelligent sales forecasting system using the Superstore Sales dataset. It combines exploratory data analysis, time series forecasting, anomaly detection, product demand segmentation, and an interactive Streamlit dashboard to support inventory planning and business decision-making.

---

## 🎯 Objectives

- Analyze historical sales trends and seasonality
- Forecast future sales using multiple forecasting models
- Detect unusual sales spikes and drops
- Segment products based on demand characteristics
- Build an interactive dashboard for business users

---

## 📂 Dataset

- **Dataset:** Superstore Sales Dataset
- **Duration:** 4 Years of Sales Data
- **Key Features:**
  - Order Date
  - Ship Date
  - Region
  - Category
  - Sub-Category
  - Sales
  - Customer Information

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Statsmodels
- XGBoost
- Prophet
- Streamlit

---

## 📊 Project Workflow

### 1. Data Exploration
- Data cleaning and preprocessing
- Datetime feature extraction
- Missing value analysis
- Weekly and monthly sales aggregation
- Business insights generation

### 2. Time Series Analysis
- Monthly sales trend visualization
- Seasonal decomposition
- Stationarity testing using the Augmented Dickey-Fuller (ADF) Test
- Differencing for non-stationary data

### 3. Sales Forecasting

Three forecasting approaches were compared:

- SARIMA
- Facebook Prophet
- XGBoost

Models were evaluated using:

- MAE
- RMSE
- MAPE

**Best Performing Model:** XGBoost

---

### 4. Product & Region Forecasting

Forecasts were generated separately for:

- Furniture
- Technology
- Office Supplies
- East Region
- West Region

---

### 5. Anomaly Detection

Two anomaly detection methods were implemented:

- Isolation Forest
- Rolling Z-Score

Detected anomalies were visualized and analyzed to identify unusual sales behavior.

---

### 6. Product Demand Segmentation

K-Means clustering was used to segment product sub-categories based on:

- Total Sales
- Sales Growth Rate
- Sales Volatility
- Average Order Value

Clusters were visualized using PCA.

---

### 7. Interactive Dashboard

The project includes a Streamlit dashboard with four pages:

### 📊 Sales Overview
- Total sales by year
- Monthly sales trends
- Region and category filters

### 📈 Forecast Explorer
- Forecast by category or region
- Forecast horizon selection
- Model performance metrics

### 🚨 Anomaly Report
- Weekly anomaly visualization
- Detected anomaly table

### 📦 Product Demand Segments
- Cluster visualization
- Sub-category cluster membership

---

## 📈 Key Business Insights

- Technology generated the highest overall revenue.
- West region showed the most consistent sales performance.
- Sales exhibited clear seasonal peaks during year-end months.
- XGBoost achieved the best forecasting performance among the evaluated models.

---

## 🚀 How to Run

Clone the repository:

```bash
git clone <repository-url>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
Sales_Forecasting_Dashboard/
│
├── app.py
├── analysis.ipynb
├── train.csv
├── requirements.txt
├── README.md
└── summary.pdf
```

---

## 👤 Author

Shristi Singh

B.Tech Computer Science Engineering

Data Science & Machine Learning Enthusiast

### Live app:
https://sloth7777-salesforecasting-shristi-singh-app-c357md.streamlit.app/
