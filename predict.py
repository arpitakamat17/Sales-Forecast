import pandas as pd
import numpy as np
import logging
import datetime
import warnings
warnings.filterwarnings("ignore")

from data_engine import DataIngester
from preprocess import TimeSeriesPreprocessor
from trainer import ARIMATrainer, LinearRegressionTrainer, LSTMTrainer
from evaluate import Evaluator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    logging.info("Starting Sales Forecasting System Pipeline...")
    
    # 1. Ingest Data
    ingester = DataIngester(ticker="WMT")
    raw_df = ingester.fetch_historical_data(period="2y")
    
    if raw_df is None or raw_df.empty:
        logging.error("Failed to fetch data. Exiting pipeline.")
        return

    # 2. Preprocess Data for Evaluation
    logging.info("Preparing data for model evaluation (80/20 train/test split)...")
    preprocessor = TimeSeriesPreprocessor(target_col='Volume')
    
    split_idx = int(len(raw_df) * 0.8)
    train_raw = raw_df.iloc[:split_idx]
    test_raw = raw_df.iloc[split_idx:]
    
    train_processed = preprocessor.process(train_raw, train=True)
    
    # For test data, prepend history for rolling features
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

    # 3. Train and Evaluate Models
    results = {}
    
    # --- ARIMA ---
    arima_trainer = ARIMATrainer(order=(5, 1, 0))
    arima_trainer.fit(y_train.values)
    arima_preds_scaled = arima_trainer.predict(steps=len(y_test))
    arima_preds = preprocessor.inverse_transform_target(arima_preds_scaled, last_actuals=last_train_actual)
    results['ARIMA'] = Evaluator.evaluate(y_test_actual, arima_preds)
    
    # --- Linear Regression ---
    lr_trainer = LinearRegressionTrainer()
    lr_trainer.fit(X_train, y_train)
    lr_preds_scaled = lr_trainer.predict(X_test)
    lr_preds = preprocessor.inverse_transform_target(lr_preds_scaled, last_actuals=last_train_actual)
    results['Linear Regression'] = Evaluator.evaluate(y_test_actual, lr_preds)
    
    # --- LSTM ---
    lstm_trainer = LSTMTrainer(input_size=len(feature_cols), epochs=50)
    lstm_trainer.fit(X_train, y_train)
    lstm_preds_scaled = lstm_trainer.predict(X_test)
    lstm_preds = preprocessor.inverse_transform_target(lstm_preds_scaled, last_actuals=last_train_actual)
    results['LSTM'] = Evaluator.evaluate(y_test_actual, lstm_preds)
    
    # 4. Generate Report
    Evaluator.generate_report(results, filepath='model_comparison_report.txt')
    
    # 5. Future Prediction (Next 7 Days)
    logging.info("Training Linear Regression on ALL data for final 7-day forecast...")
    
    # Re-initialize preprocessor to fit on all data
    final_preprocessor = TimeSeriesPreprocessor(target_col='Volume')
    full_processed = final_preprocessor.process(raw_df, train=True)
    
    X_full, y_full = full_processed[feature_cols], full_processed[target]
    
    final_lr = LinearRegressionTrainer()
    final_lr.fit(X_full, y_full)
    
    logging.info("Predicting the next 7 days sequentially...")
    current_context = raw_df.iloc[-14:].copy()
    future_dates = [current_context.index[-1] + datetime.timedelta(days=i) for i in range(1, 8)]
    future_predictions = []
    
    for _ in range(7):
        context_processed = final_preprocessor.process(current_context, train=False)
        last_row = context_processed.iloc[[-1]]
        
        pred_scaled = final_lr.predict(last_row[feature_cols])[0]
        last_actual = current_context[target].iloc[-1]
        
        if final_preprocessor.is_differenced:
            diff = final_preprocessor.target_scaler.inverse_transform([[pred_scaled]])[0][0]
            pred_actual = last_actual + diff
        else:
            pred_actual = final_preprocessor.target_scaler.inverse_transform([[pred_scaled]])[0][0]
            
        future_predictions.append(pred_actual)
        
        next_date = current_context.index[-1] + datetime.timedelta(days=1)
        new_row = pd.DataFrame({target: [pred_actual]}, index=[next_date])
        current_context = pd.concat([current_context, new_row])

    print("\n" + "="*50)
    print("        7-DAY VOLUME FORECAST (WMT)        ")
    print("="*50)
    for date, pred in zip(future_dates, future_predictions):
        print(f"{date.strftime('%Y-%m-%d')}: {pred:,.0f} shares")
    print("="*50)
    
if __name__ == "__main__":
    main()
