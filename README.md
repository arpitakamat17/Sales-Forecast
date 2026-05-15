# 📈 Sales Forecasting System — Time Series Analysis

A production-ready sales/volume forecasting system that compares **ARIMA**, **Linear Regression**, and **LSTM** models using real-time market data from the **yfinance** public API.

---

## 🏗️ Project Structure

```
Sales_Forecasting_System/
│
├── app.py                    # Flask web application (dashboard)
├── train_model.py            # Trains all 3 models, saves artifacts & plots
├── predict.py                # CLI inference script (standalone)
│
├── data_engine.py            # Live data ingestion via yfinance API
├── preprocess.py             # ADF test, feature engineering, scaling
├── trainer.py                # ARIMA, Linear Regression, LSTM trainers
├── evaluate.py               # MAE, RMSE, MAPE metrics & report generation
│
├── models/                   # Saved model artifacts (.pkl)
├── data/                     # Generated reports
├── static/plots/             # Generated analysis charts
├── templates/
│   └── index.html            # Web dashboard (dark-themed UI)
│
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
```bash
python train_model.py
```
This will:
- Fetch 2 years of Walmart (WMT) daily volume data from yfinance
- Run ADF stationarity test and engineer lag/rolling/temporal features
- Train ARIMA, Linear Regression, and LSTM models
- Evaluate with MAE, RMSE, MAPE and save comparison report
- Generate analysis plots
- Save all model artifacts to `models/`

### 3. Launch Web App
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

### 4. CLI Predictions (Alternative)
```bash
python predict.py
```

---

## 🔬 Models

| Model | Type | Library |
|---|---|---|
| **ARIMA(5,1,0)** | Classical univariate time series | `statsmodels` |
| **Linear Regression** | Feature-based supervised learning | `scikit-learn` |
| **LSTM** | Deep sequence learning (RNN) | `PyTorch` |

---

## 📊 Features Engineered

- **Lag features**: t-1 through t-7
- **Rolling statistics**: 7-day and 14-day moving averages & standard deviations
- **Temporal features**: DayOfWeek, Month
- **Stationarity**: ADF test with automatic differencing
- **Scaling**: MinMaxScaler (fit on train only — no data leakage)

---

## 🌐 Web Dashboard

The Flask web app provides:
- **Live forecast generation** for multiple tickers (WMT, AMZN, TGT, COST, HD)
- **Interactive Chart.js** visualization of historical + forecasted volume
- **Model performance comparison** cards with MAE, RMSE, MAPE
- **EDA & analysis plots** generated during training

---

## 📦 Tech Stack

- Python 3.13+
- Flask (Web framework)
- PyTorch (LSTM)
- statsmodels (ARIMA)
- scikit-learn (Linear Regression, metrics, TimeSeriesSplit)
- yfinance (Real-time data API)
- Chart.js (Frontend charting)
- Matplotlib (Static analysis plots)
