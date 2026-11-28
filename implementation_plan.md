# Implementation Plan - AI-Powered Stock Market Analysis System (MVP)

Build a complete, end-to-end MVP stock market analysis system. The user inputs any stock ticker (e.g., `AAPL`, `TSLA`, `INFY.NS`), and the backend dynamically fetches historical price data and recent headlines via `yfinance`, computes technical indicators, runs a trained XGBoost price prediction model alongside Hugging Face `FinBERT` news sentiment analysis, and outputs a unified **Buy / Sell / Hold** recommendation with confidence score on a modern web dashboard.

## User Review Required

> [!IMPORTANT]
> - **Price Model Selection**: We select **XGBoost Classifier** over LSTM because it trains significantly faster, achieves high accuracy on tabular technical indicators without overfitting small time-series windows, avoids long training times during notebook runs, and requires a minimal memory footprint for FastAPI inference.
> - **Sentiment Analysis**: We use `ProsusAI/finbert` via Hugging Face `transformers` to analyze news headlines returned dynamically by `yfinance`.
> - **Financial Disclaimer**: All UI components and API responses explicitly mark outputs as **model-generated signals for educational/demonstration purposes only** and NOT investment advice.

## Proposed Components & Directory Structure

```
project/ (workspace root)
├── notebooks/
│   └── train_model.ipynb        # Data download, EDA, feature engineering, XGBoost training, evaluation, FinBERT test, artifact export
├── backend/
│   ├── app.py                   # FastAPI app serving GET /analyze?ticker=XXXX
│   ├── model_utils.py           # Loads model artifacts, computes indicators, runs inference & sentiment pipeline
│   └── requirements.txt         # Project dependencies
├── frontend/
│   ├── index.html               # Plain HTML structure for ticker input, recommendation badge, confidence UI, price chart
│   ├── style.css                # Custom modern dark-theme CSS with sleek typography and glassmorphism styling
│   └── script.js                # Vanilla JS for API fetch, chart rendering (Chart.js), and state management
├── models/                      # Trained model artifacts (.pkl / .joblib)
└── README.md                    # Setup, execution guide, architecture notes, and MVP limitations
```

---

### [Component 1] Notebook (`notebooks/train_model.ipynb`)

#### [NEW] [train_model.ipynb](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/notebooks/train_model.ipynb)
Contains clear markdown sections and code cells executed in strict top-to-bottom order:
1. **Data Collection**: Fetch historical OHLCV data using `yfinance` for `AAPL` (configurable variable `TICKER`).
2. **Exploratory Data Analysis (EDA)**: Plot closing prices, volume distributions, and check for missing values.
3. **Feature Engineering**: Compute technical indicators (`RSI`, `MACD`, `MACD Signal`, `EMA 20/50`, `Bollinger Bands`) using `ta`. Define target: `Target_Direction` (1 if next day's Close > current Close, else 0).
4. **Train/Test Split**: Chronological 80/20 train-test split (no random shuffling to avoid data leakage in time series).
5. **Model Training**: Train an `XGBClassifier` model with hyperparameter tuning / baseline setup.
6. **Evaluation**: Compute Accuracy, F1-Score, Confusion Matrix, and plot Actual vs Predicted direction / price overlay.
7. **Sentiment Component**: Load `ProsusAI/finbert` via Hugging Face `transformers`, run pipeline on a set of sample financial headlines, and output sentiment scores.
8. **Save Artifacts**: Export `xgboost_model.pkl`, `scaler.pkl`, and `feature_names.json` into `models/`.

---

### [Component 2] Backend (`backend/`)

#### [NEW] [requirements.txt](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/backend/requirements.txt)
Lists exact dependencies: `fastapi`, `uvicorn`, `yfinance`, `xgboost`, `ta`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `transformers`, `torch`, `pydantic`.

#### [NEW] [model_utils.py](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/backend/model_utils.py)
- **Artifact Loading**: Lazily loads `models/xgboost_model.pkl` and `scaler.pkl`.
- **Dynamic Technical Indicator Calculation**: Replicates notebook feature engineering on dynamic yfinance ticker data.
- **Price Model Inference**: Predicts next-day direction (`up`/`down`) and probability/confidence.
- **FinBERT News Sentiment**: Downloads dynamic recent headlines using `yfinance` (`ticker.news`), passes them through Hugging Face `transformers` FinBERT model, computes average positive/negative/neutral probabilities.
- **Signal Blending**: Merges price model confidence and sentiment score into recommendation (`BUY`, `SELL`, `HOLD`).
- **Error Handling**: Graceful fallback handling for missing dynamic data or unknown tickers.

#### [NEW] [app.py](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/backend/app.py)
- Exposes `GET /analyze?ticker=XXXX`.
- Configures `CORSMiddleware` for seamless cross-origin requests from the local frontend.
- Returns formatted JSON response matching specification:
```json
{
  "ticker": "AAPL",
  "current_price": 231.4,
  "predicted_direction": "up",
  "confidence": 0.72,
  "sentiment": "positive",
  "sentiment_score": 0.81,
  "recommendation": "BUY",
  "disclaimer": "Model-generated signal for demonstration purposes only. Not financial advice.",
  "history": [{"date": "2024-01-01", "close": 230.5}]
}
```

---

### [Component 3] Models Directory (`models/`)

#### [NEW] `models/xgboost_model.pkl`, `models/scaler.pkl`, `models/feature_names.json`
Exported model artifacts generated by running the training notebook.

---

### [Component 4] Frontend (`frontend/`)

#### [NEW] [index.html](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/frontend/index.html)
- Clean, semantic HTML layout with header, search bar, stock info card, recommendation display, sentiment gauge, technical metrics grid, line chart container (`<canvas id="priceChart">`), and legal disclaimer.

#### [NEW] [style.css](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/frontend/style.css)
- Premium modern dark theme with CSS custom properties, glassmorphism cards, glowing badges for Buy/Sell/Hold, responsive layouts, and interactive hover states.

#### [NEW] [script.js](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/frontend/script.js)
- Asynchronous API call to `http://localhost:8000/analyze?ticker=...`
- Dynamic DOM updating for price, signal, sentiment, and confidence indicators.
- Renders Chart.js line chart for historical closing prices with custom styling.
- Handles loading state (spinners/disabling button) and error alerts (e.g. invalid ticker).

---

### [Component 5] Documentation (`README.md`)

#### [NEW] [README.md](file:///c:/Users/Pratham%20Bhat/OneDrive/Desktop/AAVIL/STOCK/README.md)
- Complete setup instructions (creating virtual environment, installing `requirements.txt`).
- How to run the notebook, start the FastAPI server (`uvicorn backend.app:app --reload`), and launch the frontend.
- Detailed explanation of data sources (`yfinance`), models (XGBoost + FinBERT), signal weighting logic, and MVP limitations.

---

## Verification Plan

### Automated Verification
1. **Virtual Environment Setup**: Create venv and `pip install -r backend/requirements.txt`.
2. **Notebook Execution**: Execute `train_model.ipynb` end-to-end to verify zero execution errors and artifact export into `models/`.
3. **Backend API Testing**: Start FastAPI via Uvicorn and run automated Python script / curl test for `GET /analyze?ticker=AAPL` and `GET /analyze?ticker=TSLA`.

### Manual Verification
1. **Frontend Testing**: Open `frontend/index.html` in browser, query various tickers (`AAPL`, `TSLA`, `INFY.NS`, invalid ticker `INVALID123`), and verify:
   - Chart renders correctly.
   - Recommendation, confidence, and sentiment badges display accurate values.
   - Error messages are caught and cleanly displayed when ticker fetching fails.
   - Disclaimer is visible.
