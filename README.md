# AI-Powered Stock Market Analysis System

A lightweight, end-to-end machine learning system that predicts next-day stock price directions, evaluates real-time news sentiment using Hugging Face **FinBERT**, and provides a unified **BUY / SELL / HOLD** signal with live-price streaming on a modern web dashboard.

---

## 🏗️ Architecture & Features

1. **Price Direction Model (XGBoost)**:
   - Trained on historical OHLCV stock data pulled dynamically via `yfinance`.
   - Technical Indicators: **RSI (14)**, **MACD & Signal**, **EMA (20 & 50)**, **Bollinger Bands**, and **1d/5d Returns**.
   - Binary classification forecast: Next-Day Up vs. Down.

2. **News Sentiment Analysis (FinBERT)**:
   - Fetches recent headlines for the requested ticker via `yfinance.news` (reusing the Ticker session).
   - Batched forward pass through `ProsusAI/finbert` to classify financial sentiment into `positive`, `negative`, or `neutral`.

3. **FastAPI Backend & Cold-Start Warmup**:
   - Proper `@asynccontextmanager` FastAPI lifespan manager loads ML models eagerly on server boot and executes a dummy forward pass for zero-penalty first request.
   - Exposes `/health`, `/quote`, and `/analyze` endpoints.
   - Permanent stage timing instrumentation logged at `INFO` level.

4. **Frontend Dashboard & Polling**:
   - Modern dark mode dashboard with Chart.js line graph and live quote polling every 10–15s during regular market hours (`market_state === 'REGULAR'`).
   - Dynamic currency detection (`₹` for INR tickers like `RELIANCE.NS`, `$` for USD like `AAPL`).

---

## 📁 Project Structure

```
.
├── backend/
│   ├── app.py                   # FastAPI service with lifespan manager & API endpoints
│   ├── model_utils.py           # Model loaders, warmups, yfinance fetch, FinBERT inference
│   ├── cache.py                 # Time-bucketed in-memory TTL caching
│   ├── main.py                  # Uvicorn entrypoint for container execution
│   ├── Dockerfile               # Production Docker image configuration
│   ├── .dockerignore            # Build exclusions
│   └── requirements.txt         # Backend Python dependencies
├── frontend/
│   ├── index.html               # Web dashboard markup
│   ├── style.css                # Glassmorphism dark mode styles
│   └── script.js                # Vanilla JS API client & Chart.js rendering
├── models/                      # Saved trained model artifacts (.pkl, .json)
├── .github/workflows/
│   └── deploy-pages.yml         # GitHub Actions workflow for GitHub Pages deployment
└── README.md                    # Setup and deployment documentation
```

---

## 🚀 Deployment Guide

### 1. Deploying Backend to Google Cloud Run

To build and deploy the containerized FastAPI backend on Google Cloud Run:

```bash
# 1. Navigate to the backend directory (or repository root)
cd backend

# 2. Deploy directly from source using Google Cloud CLI
gcloud run deploy stock-backend \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8080 \
  --memory 2Gi \
  --cpu 2
```

- **Health Probe**: Cloud Run checks `GET /health` returning `{"status": "ok"}`.
- **Port**: Default container exposure is port `8080`.

---

### 2. Deploying Frontend to GitHub Pages

1. **Configure API Base URL**:
   In `frontend/script.js`, set `const API_BASE_URL` to your Cloud Run service URL (e.g., `https://stock-backend-xxx-uc.a.run.app`) or leave empty `''` if served directly by FastAPI.

2. **GitHub Pages Toggle**:
   - Go to your repository on GitHub -> **Settings** -> **Pages**.
   - Under **Build and deployment** -> **Source**, select **GitHub Actions**.
   - Push code to the `main` branch. The `.github/workflows/deploy-pages.yml` workflow will automatically publish the `/frontend` directory to GitHub Pages.

---

## ⚡ Local Development Execution

### Option 1: Using Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
# Activate virtual environment (if present)
.\venv\Scripts\Activate.ps1

# Install dependencies (first time setup)
pip install -r backend/requirements.txt

# Run FastAPI dev server
.\venv\Scripts\python.exe -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

**Windows (Command Prompt / CMD):**
```cmd
:: Activate virtual environment
.\venv\Scripts\activate.bat

:: Install dependencies
pip install -r backend/requirements.txt

:: Run FastAPI dev server
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

**Linux / macOS:**
```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r backend/requirements.txt

# Run FastAPI dev server
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

### Option 2: Using Docker Container

```bash
# Build Docker image
docker build -t stock-backend ./backend

# Run container exposing port 8000
docker run -p 8000:8000 stock-backend
```

---

## 🔗 Endpoints & Dashboard

- **Web Dashboard**: `http://127.0.0.1:8000/`
- **API Health Check**: `http://127.0.0.1:8000/health`
- **Quote Endpoint**: `http://127.0.0.1:8000/quote?ticker=AAPL`
- **Analysis Endpoint**: `http://127.0.0.1:8000/analyze?ticker=AAPL`
- **Interactive Swagger Docs**: `http://127.0.0.1:8000/docs`
"# Stock_Recomendation-" 
