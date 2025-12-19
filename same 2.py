import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
import os
import time
import random
from datetime import datetime


# ================== 1. DATA DOWNLOAD (WITH CACHING & RATE LIMIT PROTECTION) ==================
def get_stock_data(ticker, start_date, end_date, max_retries=3, cache_hours=12):
    cache_file = f"{ticker}_cache.csv"

    # Check for fresh cached data first
    if os.path.exists(cache_file):
        cache_time = datetime.fromtimestamp(os.path.getmtime(cache_file))
        if (datetime.now() - cache_time).seconds < cache_hours * 3600:
            print("✅ Using cached data (to avoid rate limits)")
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)

    # Download with retry logic
    for attempt in range(max_retries):
        try:
            # Random delay to prevent rate limiting
            delay = random.uniform(1, 3)
            print(f"⏳ Attempt {attempt + 1}: Waiting {delay:.1f}s before download...")
            time.sleep(delay)

            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                progress=False,
                timeout=10,
                threads=False  # Disable parallel downloads (reduces rate limits)
            )

            if not data.empty:
                data[['Close']].to_csv(cache_file)
                print(f"📊 Downloaded {len(data)} records successfully!")
                return data[['Close']]
            else:
                print("❌ Empty data - retrying...")

        except Exception as e:
            print(f"⚠️ Attempt {attempt + 1} failed: {str(e)}")
            if "Too Many Requests" in str(e):
                wait_time = min(30 * (attempt + 1), 300)  # Max 5 min wait
                print(f"⏳ Rate limited - waiting {wait_time}s...")
                time.sleep(wait_time)

    # Fallback to stale cache if download fails
    if os.path.exists(cache_file):
        print("⚠️ Using stale cached data (download failed)")
        return pd.read_csv(cache_file, index_col=0, parse_dates=True)

    raise ConnectionError("❌ Failed after multiple attempts. Try again later.")


# ================== 2. DATA PREPROCESSING ==================
def preprocess_data(data):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
    return scaled_data, scaler


# ================== 3. CREATE TIME-SERIES DATASET ==================
def create_dataset(data, time_steps=60):
    X, y = [], []
    for i in range(len(data) - time_steps - 1):
        X.append(data[i:(i + time_steps), 0])
        y.append(data[i + time_steps, 0])
    return np.array(X), np.array(y)


# ================== 4. BUILD LSTM MODEL ==================
def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


# ================== 5. MAIN EXECUTION ==================
def main():
    try:
        # Config
        TICKER = "AAPL"  # Try MSFT, GOOG, TSLA, etc.
        START_DATE = "2022-01-01"
        END_DATE = "2023-01-01"
        TIME_STEPS = 60  # Lookback window
        EPOCHS = 30
        BATCH_SIZE = 32

        print("\n" + "=" * 50)
        print(f"📈 STOCK PRICE PREDICTION: {TICKER}")
        print("=" * 50 + "\n")

        # 1. Get Data
        stock_data = get_stock_data(TICKER, START_DATE, END_DATE)
        print("\nFirst 5 records:")
        print(stock_data.head())

        # 2. Preprocess
        scaled_data, scaler = preprocess_data(stock_data)

        # 3. Create Dataset
        X, y = create_dataset(scaled_data, TIME_STEPS)

        # 4. Train-Test Split
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]

        # Reshape for LSTM [samples, timesteps, features]
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        # 5. Train Model
        print("\n🛠️ Building LSTM Model...")
        model = build_lstm_model((X_train.shape[1], 1))

        print("\n⚙️ Training Model (This may take a few minutes)...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=1
        )

        # 6. Predictions
        predictions = model.predict(X_test)
        predictions = scaler.inverse_transform(predictions)
        actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

        # 7. Plot Results
        plt.figure(figsize=(14, 6))
        plot_dates = stock_data.index[train_size + TIME_STEPS + 1:]

        plt.plot(plot_dates, actual_prices, 'b-', label='Actual Price', linewidth=2)
        plt.plot(plot_dates, predictions, 'r--', label='Predicted Price', linewidth=2)
        plt.title(f'{TICKER} Stock Price Prediction (LSTM)', fontsize=16)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price ($)', fontsize=12)
        plt.legend()
        plt.grid(True)
        plt.show()

        # Training Progress
        plt.figure(figsize=(10, 5))
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Training Progress', fontsize=14)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.show()

        print("\n✅ Prediction Completed Successfully!")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\n🔧 Troubleshooting Tips:")
        print("- Wait 1 hour before retrying if rate limited")
        print("- Try a different ticker (e.g., 'MSFT', 'GOOG')")
        print("- Check your internet connection")


if __name__ == "__main__":
    main()