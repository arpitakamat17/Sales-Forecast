import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class Evaluator:
    """
    Computes standard forecasting metrics (MAE, RMSE, MAPE) and generates a report.
    """
    
    @staticmethod
    def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculates Mean Absolute Percentage Error (MAPE) safely, avoiding division by zero.
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        non_zero_idx = y_true != 0
        if not np.any(non_zero_idx):
            return np.nan
        return np.mean(np.abs((y_true[non_zero_idx] - y_pred[non_zero_idx]) / y_true[non_zero_idx])) * 100

    @classmethod
    def evaluate(cls, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        Calculates all relevant metrics.
        
        Returns:
            dict: Dictionary containing MAE, RMSE, and MAPE.
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = cls.mean_absolute_percentage_error(y_true, y_pred)
        
        return {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape
        }
        
    @classmethod
    def generate_report(cls, results: dict, filepath: str = 'model_comparison_report.txt'):
        """
        Generates a formatted text report comparing model performances.
        
        Args:
            results (dict): Dictionary where keys are model names and values are metric dicts.
            filepath (str): Path to save the report.
        """
        report_lines = []
        report_lines.append("=" * 50)
        report_lines.append("        SALES FORECASTING MODEL COMPARISON        ")
        report_lines.append("=" * 50)
        report_lines.append("\nMetrics Explained:")
        report_lines.append("- MAE:  Mean Absolute Error (lower is better)")
        report_lines.append("- RMSE: Root Mean Squared Error (lower is better, heavily penalizes large errors)")
        report_lines.append("- MAPE: Mean Absolute Percentage Error (lower is better)\n")
        
        for model_name, metrics in results.items():
            report_lines.append(f"Model: {model_name}")
            report_lines.append("-" * 25)
            for metric, value in metrics.items():
                if np.isnan(value):
                    report_lines.append(f"  {metric}: N/A (division by zero)")
                else:
                    report_lines.append(f"  {metric}: {value:,.4f}")
            report_lines.append("\n")
            
        report_text = "\n".join(report_lines)
        
        # Output to console
        print(report_text)
        
        # Save to file
        with open(filepath, 'w') as f:
            f.write(report_text)
            
        logging.info(f"Report saved successfully to {filepath}")
