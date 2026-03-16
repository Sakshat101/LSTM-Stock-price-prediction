const express = require('express');
const cors = require('cors');
const path = require('path');

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

// ─── LSTM LOGIC (pure JS / TF.js) ───────────────────────────────────────────
const tf = require('@tensorflow/tfjs');

// Normalize array to [0,1]
function normalize(data) {
  const min = Math.min(...data);
  const max = Math.max(...data);
  return { normalized: data.map(v => (v - min) / (max - min)), min, max };
}

function denormalize(value, min, max) {
  return value * (max - min) + min;
}

// Create sequences for LSTM (X: lookback window, Y: next value)
function createSequences(data, lookback) {
  const X = [], Y = [];
  for (let i = lookback; i < data.length; i++) {
    X.push(data.slice(i - lookback, i));
    Y.push(data[i]);
  }
  return { X, Y };
}

// Build LSTM model
async function buildModel(lookback) {
  const model = tf.sequential();
  model.add(tf.layers.lstm({
    units: 64,
    inputShape: [lookback, 1],
    returnSequences: true
  }));
  model.add(tf.layers.dropout({ rate: 0.2 }));
  model.add(tf.layers.lstm({ units: 32, returnSequences: false }));
  model.add(tf.layers.dropout({ rate: 0.1 }));
  model.add(tf.layers.dense({ units: 16, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1 }));
  model.compile({ optimizer: tf.train.adam(0.001), loss: 'meanSquaredError' });
  return model;
}

// Train and predict
async function trainAndPredict(prices, lookback = 10, epochs = 30, futureDays = 7) {
  const { normalized, min, max } = normalize(prices);
  const { X, Y } = createSequences(normalized, lookback);

  const xs = tf.tensor3d(X.map(seq => seq.map(v => [v])));
  const ys = tf.tensor2d(Y.map(v => [v]));

  const model = await buildModel(lookback);

  const history = { loss: [] };
  await model.fit(xs, ys, {
    epochs,
    batchSize: 16,
    shuffle: false,
    verbose: 0,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        history.loss.push(logs.loss);
      }
    }
  });

  // Predict on training data
  const predNorm = model.predict(xs);
  const predArr = Array.from(await predNorm.data());

  // Multi-step future prediction
  let lastSeq = normalized.slice(-lookback);
  const futurePreds = [];
  for (let i = 0; i < futureDays; i++) {
    const inputTensor = tf.tensor3d([lastSeq.map(v => [v])]);
    const pred = model.predict(inputTensor);
    const predVal = (await pred.data())[0];
    futurePreds.push(predVal);
    lastSeq = [...lastSeq.slice(1), predVal];
    tf.dispose([inputTensor, pred]);
  }

  tf.dispose([xs, ys, predNorm]);

  return {
    trainPredictions: predArr.map(v => denormalize(v, min, max)),
    futurePredictions: futurePreds.map(v => denormalize(v, min, max)),
    lossHistory: history.loss
  };
}

// ─── Generate mock OHLCV data (realistic random walk) ───────────────────────
function generateMockData(ticker, days = 120) {
  const seeds = { AAPL: 182, TSLA: 248, GOOGL: 140, MSFT: 375, AMZN: 185, NVDA: 480, META: 500 };
  let price = seeds[ticker] || 100 + Math.random() * 200;
  const data = [];
  const now = new Date();
  for (let i = days; i >= 0; i--) {
    const date = new Date(now);
    date.setDate(now.getDate() - i);
    const change = (Math.random() - 0.485) * price * 0.025;
    price = Math.max(1, price + change);
    data.push({ date: date.toISOString().split('T')[0], close: parseFloat(price.toFixed(2)) });
  }
  return data;
}

// ─── API ROUTES ──────────────────────────────────────────────────────────────

app.post('/api/predict', async (req, res) => {
  try {
    const { ticker = 'AAPL', days = 60, futureDays = 7, epochs = 30 } = req.body;
    const historical = generateMockData(ticker.toUpperCase(), parseInt(days));
    const prices = historical.map(d => d.close);

    const lookback = 10;
    const { trainPredictions, futurePredictions, lossHistory } = await trainAndPredict(
      prices, lookback, parseInt(epochs), parseInt(futureDays)
    );

    // Align train predictions (offset by lookback)
    const alignedTrain = new Array(lookback).fill(null).concat(trainPredictions);

    // Future dates
    const lastDate = new Date(historical[historical.length - 1].date);
    const futureDates = [];
    for (let i = 1; i <= futureDays; i++) {
      const d = new Date(lastDate);
      d.setDate(lastDate.getDate() + i);
      futureDates.push(d.toISOString().split('T')[0]);
    }

    res.json({
      success: true,
      ticker: ticker.toUpperCase(),
      historical: historical.map((d, i) => ({ ...d, predicted: alignedTrain[i] ?? null })),
      future: futureDates.map((date, i) => ({ date, predicted: futurePredictions[i] })),
      lossHistory,
      metrics: {
        dataPoints: prices.length,
        epochs,
        lookback,
        lastPrice: prices[prices.length - 1],
        predictedNext: futurePredictions[0]
      }
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ success: false, error: err.message });
  }
});

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`🚀 Server running at http://localhost:${PORT}`));
