"""
train_model.py — Sales Forecasting System
==========================================
Trains all three models (ARIMA, Linear Regression, LSTM), evaluates them,
generates comparison plots, and saves trained artifacts to the `models/` directory.

Run this ONCE before launching the Flask app.
Usage: py train_model.py
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import logging
import warnings
import datetime

warnings.filterwarnings("ignore")

from data_engine import DataIngester
from preprocess import TimeSeriesPreprocessor
from trainer import ARIMATrainer, LinearRegressionTrainer, LSTMTrainer
from evaluate import Evaluator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ──────────────────────────── Styling Constants ────────────────────────────
PLOT_BG = '#111827'
PLOT_FACE = '#111827'
PLOT_TEXT = '#e2e8f0'
PLOT_GRID = '#1e293b'
PLOT_ACCENT = '#63b3ed'
PLOT_GREEN = '#68d391'
PLOT_RED = '#fc8181'
PLOT_ORANGE = '#f6ad55'


def style_axis(ax):
    """Apply consistent dark theme styling to a matplotlib axis."""
    ax.set_facecolor(PLOT_FACE)
    ax.tick_params(colors=PLOT_TEXT, labelsize=8)
    ax.xaxis.label.set_color(PLOT_TEXT)
    ax.yaxis.label.set_color(PLOT_TEXT)
    ax.title.set_color(PLOT_TEXT)
    for spine in ax.spines.values():
        spine.set_color(PLOT_GRID)
    ax.grid(True, color=PLOT_GRID, alpha=0.5, linewidth=0.5)


def main():
    # ──────────────────── Directory Setup ────────────────────
    os.makedirs('models', exist_ok=True)
    os.makedirs('static/plots', exist_ok=True)

    TICKER = "WMT"

    # ──────────────────── 1. Data Ingestion ────────────────────
    logging.info("=" * 60)
    logging.info("STEP 1: Ingesting live data from yfinance API")
    logging.info("=" * 60)

    ingester = DataIngester(ticker=TICKER)
    raw_df = ingester.fetch_historical_data(period="2y")

    if raw_df is None or raw_df.empty:
        logging.error("Failed to fetch data. Exiting.")
        return

    # Save raw data snapshot
    joblib.dump(raw_df, 'models/raw_data.pkl')
    logging.info(f"Raw data shape: {raw_df.shape}, Date range: {raw_df.index.min()} → {raw_df.index.max()}")

    # ──────────────────── 2. Preprocessing ────────────────────
    logging.info("=" * 60)
    logging.info("STEP 2: Preprocessing & Feature Engineering")
    logging.info("=" * 60)

    preprocessor = TimeSeriesPreprocessor(target_col='Volume')

    split_idx = int(len(raw_df) * 0.8)
    train_raw = raw_df.iloc[:split_idx]
    test_raw = raw_df.iloc[split_idx:]

    train_processed = preprocessor.process(train_raw, train=True)

    # For test data, prepend history so rolling/lag features are available
    test_context = pd.concat([train_raw.iloc[-20:], test_raw])
    test_processed_full = preprocessor.process(test_context, train=False)
    test_start_date = test_raw.index.min()
    test_processed = test_processed_full[test_processed_full.index >= test_start_date]

    target = preprocessor.target_col
    feature_cols = preprocessor.feature_cols

    X_train, y_train = train_processed[feature_cols], train_processed[target]
    X_test, y_test = test_processed[feature_cols], test_processed[target]

    last_train_actual = train_raw[target].values
    y_test_actual = preprocessor.inverse_transform_target(y_test.values, last_actuals=last_train_actual)

    # Save preprocessor for inference
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    joblib.dump(feature_cols, 'models/feature_cols.pkl')

    # ──────────────────── 3. Model Training ────────────────────
    logging.info("=" * 60)
    logging.info("STEP 3: Training all three models")
    logging.info("=" * 60)

    results = {}
    all_preds = {}

    # --- ARIMA ---
    arima_trainer = ARIMATrainer(order=(5, 1, 0))
    arima_trainer.fit(y_train.values)
    arima_preds_scaled = arima_trainer.predict(steps=len(y_test))
    arima_preds = preprocessor.inverse_transform_target(arima_preds_scaled, last_actuals=last_train_actual)
    results['ARIMA'] = Evaluator.evaluate(y_test_actual, arima_preds)
    all_preds['ARIMA'] = arima_preds
    joblib.dump(arima_trainer, 'models/arima_model.pkl')

    # --- Linear Regression ---
    lr_trainer = LinearRegressionTrainer()
    lr_trainer.fit(X_train, y_train)
    lr_preds_scaled = lr_trainer.predict(X_test)
    lr_preds = preprocessor.inverse_transform_target(lr_preds_scaled, last_actuals=last_train_actual)
    results['Linear Regression'] = Evaluator.evaluate(y_test_actual, lr_preds)
    all_preds['Linear Regression'] = lr_preds
    joblib.dump(lr_trainer, 'models/lr_model.pkl')

    # --- LSTM ---
    lstm_trainer = LSTMTrainer(input_size=len(feature_cols), epochs=50)
    lstm_trainer.fit(X_train, y_train)
    lstm_preds_scaled = lstm_trainer.predict(X_test)
    lstm_preds = preprocessor.inverse_transform_target(lstm_preds_scaled, last_actuals=last_train_actual)
    results['LSTM'] = Evaluator.evaluate(y_test_actual, lstm_preds)
    all_preds['LSTM'] = lstm_preds
    joblib.dump(lstm_trainer, 'models/lstm_model.pkl')

    # Save evaluation results & the report text file
    joblib.dump(results, 'models/evaluation_results.pkl')
    Evaluator.generate_report(results, filepath='data/model_comparison_report.txt')

    # Determine best model
    best_model_name = min(results, key=lambda k: results[k]['MAE'])
    joblib.dump(best_model_name, 'models/best_model_name.pkl')
    logging.info(f"Best model by MAE: {best_model_name}")

    # ──────────────────── 4. Generate Plots ────────────────────
    logging.info("=" * 60)
    logging.info("STEP 4: Generating analysis plots")
    logging.info("=" * 60)

    # --- Plot 1: Raw Volume Time Series (EDA) ---
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), facecolor=PLOT_BG)
    fig.subplots_adjust(hspace=0.35)

    ax1 = axes[0]
    style_axis(ax1)
    ax1.plot(raw_df.index, raw_df['Volume'], color=PLOT_ACCENT, linewidth=0.8, alpha=0.9)
    ax1.fill_between(raw_df.index, raw_df['Volume'], alpha=0.15, color=PLOT_ACCENT)
    ax1.set_title(f'{TICKER} Daily Trading Volume (2-Year History)', fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel('Volume', fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

    ax2 = axes[1]
    style_axis(ax2)
    rolling_30 = raw_df['Volume'].rolling(30).mean()
    rolling_7 = raw_df['Volume'].rolling(7).mean()
    ax2.plot(raw_df.index, rolling_7, color=PLOT_GREEN, linewidth=1, label='7-Day MA', alpha=0.9)
    ax2.plot(raw_df.index, rolling_30, color=PLOT_ORANGE, linewidth=1.2, label='30-Day MA', alpha=0.9)
    ax2.set_title('Moving Averages — Trend Analysis', fontsize=12, fontweight='bold', pad=10)
    ax2.set_ylabel('Volume', fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax2.legend(fontsize=8, loc='upper right', facecolor=PLOT_FACE, edgecolor=PLOT_GRID, labelcolor=PLOT_TEXT)

    fig.savefig('static/plots/eda_analysis.png', dpi=150, bbox_inches='tight', facecolor=PLOT_BG)
    plt.close(fig)
    logging.info("Saved: static/plots/eda_analysis.png")

    # --- Plot 2: Model Comparison Bar Chart ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor=PLOT_BG)
    fig.subplots_adjust(wspace=0.35)

    model_names = list(results.keys())
    colors = [PLOT_ACCENT, PLOT_GREEN, PLOT_ORANGE]

    for idx, metric in enumerate(['MAE', 'RMSE', 'MAPE']):
        ax = axes[idx]
        style_axis(ax)
        values = [results[m][metric] for m in model_names]
        bars = ax.bar(model_names, values, color=colors, width=0.5, edgecolor='none', alpha=0.85)
        ax.set_title(metric, fontsize=13, fontweight='bold', pad=10)
        ax.set_ylabel(metric, fontsize=9)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            if metric == 'MAPE':
                label = f'{val:.1f}%'
            else:
                label = f'{val/1e6:.1f}M'
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                    label, ha='center', va='bottom', color=PLOT_TEXT, fontsize=8, fontweight='bold')

    fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold', color='#ffffff', y=1.02)
    fig.savefig('static/plots/model_comparison.png', dpi=150, bbox_inches='tight', facecolor=PLOT_BG)
    plt.close(fig)
    logging.info("Saved: static/plots/model_comparison.png")

    # --- Plot 3: Actual vs Predicted (Test Set) ---
    fig, ax = plt.subplots(figsize=(14, 5), facecolor=PLOT_BG)
    style_axis(ax)

    test_dates = test_processed.index[:len(y_test_actual)]
    ax.plot(test_dates, y_test_actual, color='#ffffff', linewidth=1.2, label='Actual', alpha=0.9)

    pred_colors = {'ARIMA': PLOT_ACCENT, 'Linear Regression': PLOT_GREEN, 'LSTM': PLOT_ORANGE}
    for name, preds in all_preds.items():
        ax.plot(test_dates, preds[:len(test_dates)], linewidth=0.9, alpha=0.75,
                color=pred_colors.get(name, '#888'), label=name, linestyle='--')

    ax.set_title('Actual vs Predicted Volume (Test Set)', fontsize=13, fontweight='bold', pad=10)
    ax.set_ylabel('Volume', fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.legend(fontsize=8, loc='upper right', facecolor=PLOT_FACE, edgecolor=PLOT_GRID, labelcolor=PLOT_TEXT)

    fig.savefig('static/plots/actual_vs_predicted.png', dpi=150, bbox_inches='tight', facecolor=PLOT_BG)
    plt.close(fig)
    logging.info("Saved: static/plots/actual_vs_predicted.png")

    # ──────────────────── 5. Final Model (full data) ────────────────────
    logging.info("=" * 60)
    logging.info("STEP 5: Training final model on ALL data for production inference")
    logging.info("=" * 60)

    final_preprocessor = TimeSeriesPreprocessor(target_col='Volume')
    full_processed = final_preprocessor.process(raw_df, train=True)

    X_full, y_full = full_processed[feature_cols], full_processed[target]

    final_lr = LinearRegressionTrainer()
    final_lr.fit(X_full, y_full)

    joblib.dump(final_lr, 'models/final_lr_model.pkl')
    joblib.dump(final_preprocessor, 'models/final_preprocessor.pkl')

    logging.info("=" * 60)
    logging.info("ALL MODELS TRAINED & SAVED SUCCESSFULLY")
    logging.info("=" * 60)
    logging.info("You can now launch the web app with: py app.py")


if __name__ == "__main__":
    main()
