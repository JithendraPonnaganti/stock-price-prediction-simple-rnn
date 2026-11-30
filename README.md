# Stock RNN Prediction

Next-day AAPL closing-price prediction with a SimpleRNN, trained on data from **2023 to today**, and deployed through an interactive **Streamlit** dashboard that reuses the saved model weights.

**Tech stack:** Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, yfinance, Streamlit

## Model

```
Input(look_back = 45) -> SimpleRNN(units) -> Dense(1)
```

- Optimiser: Adam. Loss: MSE.
- Data: daily AAPL closing prices from Yahoo Finance (2023-01-01 onwards), scaled with MinMaxScaler.
- Chronological train/test split (no shuffling). A small grid search picks the best configuration; 100-epoch final training.
- Metrics are reported in USD after inverse scaling.

## Results (held-out test set)

| Metric | Train | Test |
|--------|-------|------|
| RMSE   | 3.37  | 5.13 |
| MAE    | 2.33  | 3.81 |
| MSE    | 11.33 | 26.32 |

Actual vs predicted close prices on the test set are in `actual_vs_predicted.png`.

> **Note:** like most price-only models, the SimpleRNN tracks the previous day's price closely, so its predictions lag turning points slightly. This project is a demonstration of RNN time-series modelling, not a trading tool.

## Repository contents

| File | Purpose |
|------|---------|
| `train_model.py` | Downloads data, runs a small grid search, trains the best SimpleRNN, saves model/scaler/metrics. |
| `app.py` | Streamlit dashboard with user input panel; loads saved weights and predicts next-day close. |
| `stock_rnn_prediction.py` | Original standalone training script (2015–2024 baseline). |
| `simple_rnn_model.keras` | Best trained model weights. |
| `scaler.save` | Fitted `MinMaxScaler`. |
| `metrics.json` | Final evaluation metrics and configuration. |
| `training_results.json` | Full grid-search results. |
| `actual_vs_predicted.png` | Actual vs predicted close prices on the held-out test set. |
| `PROJECT_REPORT.md` | Five-page project report. |
| `requirements.txt` | Python dependencies. |

## Quick start

```bash
git clone https://github.com/JithendraPonnaganti/stock-price-prediction-simple-rnn.git
cd stock-price-prediction-simple-rnn
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`, choose a reference date in the sidebar, and click **Predict Next Day**.
## Retrain

```bash
python train_model.py
```

This overwrites `simple_rnn_model.keras`, `scaler.save`, `metrics.json`, `training_results.json` and `actual_vs_predicted.png`.

