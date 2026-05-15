
from flask import Flask, request, jsonify, render_template, send_from_directory
import joblib
import numpy as np
import pandas as pd
import os
import datetime
import logging
import warnings

warnings.filterwarnings("ignore")

from data_engine import DataIngester
from preprocess import TimeSeriesPreprocessor
from trainer import LinearRegressionTrainer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)

# ──────────────────── Load Trained Artifacts ────────────────────
final_lr = joblib.load('models/final_lr_model.pkl')
final_preprocessor = joblib.load('models/final_preprocessor.pkl')
feature_cols = joblib.load('models/feature_cols.pkl')
evaluation_results = joblib.load('models/evaluation_results.pkl')
best_model_name = joblib.load('models/best_model_name.pkl')
raw_data = joblib.load('models/raw_data.pkl')


@app.route('/')
def index():
    """Serve the main dashboard page."""
    return render_template(
        'index.html',
        best_model=best_model_name,
        ticker="WMT",
        data_points=len(raw_data),
        date_range_start=raw_data.index.min().strftime('%b %d, %Y'),
        date_range_end=raw_data.index.max().strftime('%b %d, %Y'),
    )


@app.route('/report')
def report():
    """Serve the static project report HTML."""
    return send_from_directory('.', 'project_report.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Fetch latest data from yfinance and forecast the next N days.
    Accepts JSON body with optional 'days' (default 7) and 'ticker'.
    """
    data = request.get_json() or {}
    days = int(data.get('days', 7))
    ticker = data.get('ticker', 'WMT')

    try:
        # Dynamic Training vs Pre-trained Model
        ingester = DataIngester(ticker=ticker)
        
        if ticker.upper() == "WMT":
            latest_df = ingester.fetch_historical_data(period="3mo")
            model = final_lr
            preproc = final_preprocessor
            features = feature_cols
        else:
            latest_df = ingester.fetch_historical_data(period="2y")
            if latest_df is None or latest_df.empty:
                return jsonify({'error': f'Failed to fetch data for {ticker}.'}), 500
            
            # Dynamically train a new Linear Regression model for the requested ticker
            preproc = TimeSeriesPreprocessor(target_col='Volume')
            train_processed = preproc.process(latest_df, train=True)
            features = preproc.feature_cols
            model = LinearRegressionTrainer()
            model.fit(train_processed[features], train_processed['Volume'])

        if latest_df is None or latest_df.empty:
            return jsonify({'error': 'Failed to fetch latest data from API.'}), 500

        # Use the last 20 days as rolling context for feature engineering
        current_context = latest_df.iloc[-20:].copy()
        target = preproc.target_col

        future_dates = []
        future_predictions = []
        last_date = current_context.index[-1]

        for i in range(days):
            context_processed = preproc.process(current_context, train=False)
            last_row = context_processed.iloc[[-1]]

            pred_scaled = model.predict(last_row[features])[0]
            last_actual = current_context[target].iloc[-1]

            if preproc.is_differenced:
                diff = preproc.target_scaler.inverse_transform([[pred_scaled]])[0][0]
                pred_actual = last_actual + diff
            else:
                pred_actual = preproc.target_scaler.inverse_transform([[pred_scaled]])[0][0]

            # Ensure non-negative volume
            pred_actual = max(0, pred_actual)
            future_predictions.append(float(pred_actual))

            next_date = current_context.index[-1] + datetime.timedelta(days=1)
            future_dates.append(next_date.strftime('%Y-%m-%d'))

            new_row = pd.DataFrame({target: [pred_actual]}, index=[next_date])
            current_context = pd.concat([current_context, new_row])

        # Get recent history for the chart
        recent_history = latest_df.iloc[-30:]
        history_dates = [d.strftime('%Y-%m-%d') for d in recent_history.index]
        history_values = [float(v) for v in recent_history['Volume'].values]

        return jsonify({
            'ticker': ticker,
            'forecast_dates': future_dates,
            'forecast_values': future_predictions,
            'history_dates': history_dates,
            'history_values': history_values,
            'last_actual_date': last_date.strftime('%Y-%m-%d'),
            'last_actual_value': float(latest_df['Volume'].iloc[-1]),
        })

    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/model-info')
def model_info():
    """Return model evaluation metrics for the dashboard."""
    serializable_results = {}
    for model_name, metrics in evaluation_results.items():
        serializable_results[model_name] = {
            k: round(float(v), 4) for k, v in metrics.items()
        }

    return jsonify({
        'best_model': best_model_name,
        'results': serializable_results,
        'num_features': len(feature_cols),
        'features': feature_cols,
        'data_points': len(raw_data),
    })


@app.route('/static/plots/<filename>')
def serve_plot(filename):
    return send_from_directory('static/plots', filename)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
