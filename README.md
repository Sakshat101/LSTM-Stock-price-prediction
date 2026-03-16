# LSTM Stock Oracle 📈

Stock price prediction web app powered by LSTM neural networks (TensorFlow.js).

## Features
- LSTM model with 2 stacked layers + dropout regularization
- Configurable history window (30–180 days)
- Multi-day forecast (up to 14 days)
- Adjustable training epochs
- Live training loss curve
- Beautiful dark trading UI

## Run Locally (VS Code)

```bash
npm install
npm run dev
# Open http://localhost:3000
```

## Deploy to Vercel

```bash
npm install -g vercel
vercel
# Follow prompts — it auto-detects the config
```

## Architecture

```
Frontend (public/index.html)
  └── Chart.js charts + fetch API

Backend (server.js)
  └── Express REST API
      └── /api/predict
          └── TensorFlow.js LSTM model
              ├── Data normalization
              ├── Sequence generation (lookback=10)
              ├── 2-layer LSTM + Dropout
              └── Multi-step future prediction
```

## LSTM Model Details
- Layer 1: LSTM(64 units) + Dropout(0.2)
- Layer 2: LSTM(32 units) + Dropout(0.1)
- Layer 3: Dense(16, relu)
- Output: Dense(1)
- Optimizer: Adam(lr=0.001)
- Loss: Mean Squared Error

> ⚠️ Data is simulated for demo purposes. Not financial advice.
