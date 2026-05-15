import numpy as np
import pandas as pd
import logging
import warnings
from typing import List

# Scikit-learn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

# Statsmodels
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)

# PyTorch
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ARIMATrainer:
    """
    Trains and predicts using the ARIMA model from statsmodels.
    ARIMA models univariate time series. We will use the target variable directly.
    """
    def __init__(self, order=(5, 1, 0)):
        self.order = order
        self.model_fit = None

    def fit(self, y_train: np.ndarray):
        logging.info(f"Training ARIMA with order {self.order}...")
        model = ARIMA(y_train, order=self.order)
        self.model_fit = model.fit()

    def predict(self, steps: int) -> np.ndarray:
        """Forecasts 'steps' into the future."""
        if self.model_fit is None:
            raise ValueError("ARIMA Model not fitted yet.")
        return self.model_fit.forecast(steps=steps)

class LinearRegressionTrainer:
    """
    Trains and predicts using scikit-learn Linear Regression.
    Utilizes engineered features (lags, rolling stats, time features).
    """
    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        logging.info("Training Linear Regression model...")
        self.model.fit(X_train, y_train)

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X_test)

class LSTMModel(nn.Module):
    """
    PyTorch LSTM Architecture.
    Deep sequence learning model for regression.
    """
    def __init__(self, input_size: int, hidden_layer_size: int = 50, output_size: int = 1):
        super(LSTMModel, self).__init__()
        self.hidden_layer_size = hidden_layer_size
        self.lstm = nn.LSTM(input_size, hidden_layer_size, batch_first=True)
        self.linear = nn.Linear(hidden_layer_size, output_size)

    def forward(self, input_seq):
        lstm_out, _ = self.lstm(input_seq)
        predictions = self.linear(lstm_out[:, -1, :])
        return predictions

class LSTMTrainer:
    """
    Handles PyTorch LSTM training and prediction loop.
    """
    def __init__(self, input_size: int, hidden_size: int = 64, epochs: int = 50, batch_size: int = 32, lr: float = 0.001):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        # Automatically use GPU if available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = LSTMModel(input_size=input_size, hidden_layer_size=hidden_size).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def _create_dataset(self, X: pd.DataFrame, y: pd.Series) -> DataLoader:
        """
        Prepares PyTorch DataLoader.
        We treat the engineered features as sequence elements (sequence_length = 1).
        Because we manually created lag features, the temporal relationship is captured in the features.
        """
        X_tensor = torch.tensor(X.values, dtype=torch.float32).unsqueeze(1)
        y_tensor = torch.tensor(y.values, dtype=torch.float32).unsqueeze(1)
        dataset = TensorDataset(X_tensor, y_tensor)
        # shuffle=False is critical for time series data integrity within batches (though less important since lags are features, still good practice)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        logging.info(f"Training LSTM on device: {self.device}...")
        dataloader = self._create_dataset(X_train, y_train)
        self.model.train()
        
        for epoch in range(self.epochs):
            epoch_loss = 0
            for seq, labels in dataloader:
                seq, labels = seq.to(self.device), labels.to(self.device)
                
                self.optimizer.zero_grad()
                y_pred = self.model(seq)
                
                loss = self.criterion(y_pred, labels)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                
            if (epoch + 1) % 10 == 0:
                logging.info(f"LSTM Epoch {epoch+1}/{self.epochs} Loss: {epoch_loss/len(dataloader):.4f}")

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        X_tensor = torch.tensor(X_test.values, dtype=torch.float32).unsqueeze(1).to(self.device)
        with torch.no_grad():
            predictions = self.model(X_tensor)
        return predictions.cpu().numpy().flatten()
