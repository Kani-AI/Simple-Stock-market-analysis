# Simple-Stock-market-analysis
This project implements a Long Short-Term Memory (LSTM)–based deep learning model to predict stock closing prices using historical market data.
It uses time-series analysis, data normalization, and sequence learning to model price trends and evaluate prediction performance.

The system is designed with rate-limit protection, caching, and robust error handling, making it reliable for real-world data fetching.

🎯 Objectives

Download historical stock price data programmatically

Preprocess and normalize time-series data

Train an LSTM neural network for price prediction

Compare predicted prices with actual market prices

Visualize prediction results and training performance

🧠 Methodology

Data Collection

Stock data fetched using yfinance

Local caching implemented to avoid API rate limits

Retry and fallback logic for download failures

Data Preprocessing

Use closing prices only

Normalize values using MinMaxScaler

Convert time-series into supervised learning sequences

Model Architecture

Two stacked LSTM layers

Dropout layers for overfitting prevention

Dense output layer for regression

Model Training & Evaluation

Train-test split (80/20)

Mean Squared Error (MSE) loss

Visualization of predictions and loss curves

🛠️ Tech Stack

Language: Python

Libraries & Frameworks:

NumPy

Pandas

Matplotlib

yfinance

Scikit-learn

TensorFlow / Keras

Domain: Data Science, Deep Learning, Time-Series Forecasting

🏗️ Model Architecture
Input → LSTM (64 units) → Dropout
      → LSTM (64 units) → Dropout
      → Dense (1)

🚀 How to Run

Clone the repository

git clone https://github.com/your-username/stock-price-prediction-lstm.git


Install dependencies

pip install -r requirements.txt


Run the project

python main.py

📊 Results

Predicts future stock prices based on past trends

Generates clear visual comparison between:

Actual prices

Predicted prices

Displays training and validation loss for performance analysis

⚠️ Limitations

Predictions are based only on historical closing prices

Does not account for market news, volume, or external factors

Stock market volatility can reduce accuracy

🔮 Future Enhancements

Multi-feature input (Open, High, Low, Volume)

Sentiment analysis using financial news

Multi-day forecasting

Web dashboard using Streamlit

Java backend integration for deployment
