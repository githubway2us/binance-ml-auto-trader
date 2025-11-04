# dashboard.py
from flask import Flask, jsonify, render_template_string
from trade_logger import read_trades
import json
from model_utils import load_model
from data_utils import get_historical_data, create_features

app = Flask(__name__)

TEMPLATE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Auto Trader Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; margin:20px; }
    table { border-collapse: collapse; width:100%; }
    th, td { border: 1px solid #ddd; padding: 8px; font-size: 13px; }
    th { background:#f4f4f4; }
    .small { font-size:12px; color:#666; }
  </style>
</head>
<body>
  <h2>Auto Trader Dashboard</h2>
  <div>
    <strong>Symbol:</strong> {{ symbol }} |
    <strong>Interval:</strong> {{ interval }} |
    <strong>Mode:</strong> {{ mode }}
  </div>
  <div style="margin-top:10px;">
    <button onclick="loadStatus()">Refresh</button>
    <span id="status" class="small">loading...</span>
  </div>

  <h3>Recent Trades</h3>
  <div id="trades">loading...</div>

<script>
async function loadStatus(){
  document.getElementById('status').innerText = 'updating...';
  let res = await fetch('/api/status');
  let data = await res.json();
  document.getElementById('status').innerText = 'Price: ' + data.price.toFixed(2) 
    + ' | USDT: ' + (data.usdt||'N/A') + ' | Coin: ' + (data.coin||'N/A');
  let tr = await fetch('/api/trades');
  let trades = await tr.json();
  if(trades.length === 0){
    document.getElementById('trades').innerText = 'No trades yet';
    return;
  }
  let html = '<table><tr><th>Time(UTC)</th><th>Mode</th><th>Sig</th><th>Side</th><th>Symbol</th><th>Price</th><th>Qty</th><th>Notes</th></tr>';
  for(let r of trades.slice().reverse()){
    html += `<tr>
      <td>${r.timestamp_utc}</td>
      <td>${r.mode}</td>
      <td>${r.signal}</td>
      <td>${r.side}</td>
      <td>${r.symbol}</td>
      <td>${parseFloat(r.price).toFixed(2)}</td>
      <td>${r.quantity}</td>
      <td>${r.notes}</td>
    </tr>`;
  }
  html += '</table>';
  document.getElementById('trades').innerHTML = html;
}

window.onload = loadStatus;
setInterval(loadStatus, 5000);
</script>
</body>
</html>
"""

@app.route("/")
def index():
    with open("config.json") as f:
        cfg = json.load(f)
    return render_template_string(TEMPLATE, symbol=cfg.get("symbol","BTCUSDT"), interval=cfg.get("interval","1h"), mode=("testnet" if cfg.get("testnet",True) else "mainnet"))

@app.route("/api/trades")
def api_trades():
    trades = read_trades(200)
    return jsonify(trades)

@app.route("/api/status")
def api_status():
    cfg = json.load(open("config.json"))
    symbol = cfg.get("symbol","BTCUSDT")
    try:
        df = get_historical_data(symbol, cfg.get("interval","1h"), cfg.get("lookback",500))
        df = create_features(df)
        price = float(df["close"].iloc[-1])
    except Exception:
        price = 0.0
    try:
        client = None
        # try to read balances via model_utils client if arranged; else just return price
        # For minimal permission, we return None for balance here
        usdt = None
        coin = None
    except Exception:
        usdt = None
        coin = None
    return jsonify({"price": price, "usdt": usdt, "coin": coin})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5310, debug=False)
