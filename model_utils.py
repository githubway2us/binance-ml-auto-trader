import pandas as pd
import numpy as np
import ta
import json
from binance.client import Client
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os
import time
import time
from trade_logger import log_trade

# 🔧 ตำแหน่งไฟล์โมเดล ML ที่บันทึกไว้
MODEL_PATH = os.path.join(os.path.dirname(__file__), "trained_model.pkl")

def execute_live_trade(client, symbol, signal, quantity, mode="live"):
    """
    Execute trade and log result.
    - signal: "BUY" / "SELL" / "HOLD" OR 1/0 etc. We'll normalize.
    - quantity: จำนวนเหรียญ (e.g., 0.001)
    - mode: "live" or "auto" (for logging)
    """
    # normalize incoming signal
    if isinstance(signal, (int, float)):
        if signal == 1:
            signal_label = "BUY"
        elif signal == 0:
            signal_label = "SELL"
        else:
            signal_label = "HOLD"
    else:
        signal_label = str(signal).upper()

    side = "NONE"
    try:
        # get current price
        ticker = client.get_symbol_ticker(symbol=symbol)
        price = float(ticker["price"])

        # get balances (safe)
        try:
            usdt_bal_obj = client.get_asset_balance(asset="USDT")
            usdt_before = float(usdt_bal_obj["free"]) if usdt_bal_obj and usdt_bal_obj.get("free") else None
        except Exception:
            usdt_before = None

        try:
            coin = symbol.replace("USDT", "")
            coin_bal_obj = client.get_asset_balance(asset=coin)
            coin_before = float(coin_bal_obj["free"]) if coin_bal_obj and coin_bal_obj.get("free") else None
        except Exception:
            coin_before = None

        # perform action
        if signal_label == "BUY":
            side = "BUY"
            # check USDT sufficient
            if usdt_before is None:
                notes = "Cannot read USDT balance"
                log_trade(mode, signal_label, symbol, price, quantity, side, usdt_before, None, coin_before, None, notes)
                print("❌ ไม่สามารถอ่านยอด USDT ก่อนเทรด")
                return None
            cost = price * float(quantity)
            if usdt_before >= cost:
                order = client.order_market_buy(symbol=symbol, quantity=quantity)
                notes = str(order)
                # refresh balances after a short delay
                time.sleep(1)
                try:
                    usdt_after = float(client.get_asset_balance(asset="USDT")["free"])
                    coin_after = float(client.get_asset_balance(asset=coin)["free"])
                except Exception:
                    usdt_after = None
                    coin_after = None
                log_trade(mode, signal_label, symbol, price, quantity, side, usdt_before, usdt_after, coin_before, coin_after, notes)
                print("✅ BUY executed. Logged.")
                return order
            else:
                notes = "Insufficient USDT"
                log_trade(mode, signal_label, symbol, price, quantity, side, usdt_before, None, coin_before, None, notes)
                print("❌ ยอด USDT ไม่พอสำหรับซื้อ")
                return None

        elif signal_label == "SELL":
            side = "SELL"
            if coin_before is None:
                notes = "Cannot read coin balance"
                log_trade(mode, signal_label, symbol, price, quantity, side, usdt_before, None, coin_before, None, notes)
                print("❌ ไม่สามารถอ่านยอดเหรียญก่อนเทรด")
                return None
            if coin_before >= float(quantity):
                order = client.order_market_sell(symbol=symbol, quantity=quantity)
                notes = str(order)
                time.sleep(1)
                try:
                    usdt_after = float(client.get_asset_balance(asset="USDT")["free"])
                    coin_after = float(client.get_asset_balance(asset=coin)["free"])
                except Exception:
                    usdt_after = None
                    coin_after = None
                log_trade(mode, signal_label, symbol, price, quantity, side, usdt_before, usdt_after, coin_before, coin_after, notes)
                print("✅ SELL executed. Logged.")
                return order
            else:
                notes = "Insufficient coin balance"
                log_trade(mode, signal_label, symbol, price, quantity, side, usdt_before, None, coin_before, None, notes)
                print("❌ เหรียญไม่พอสำหรับขาย")
                return None
        else:
            notes = "No action (HOLD)"
            log_trade(mode, signal_label, symbol, price, 0, "HOLD", usdt_before, usdt_before, coin_before, coin_before, notes)
            print("⚠️ ไม่มีสัญญาณที่ชัดเจน (ไม่เทรด)")
            return None

    except Exception as e:
        notes = f"Exception: {e}"
        log_trade(mode, signal_label, symbol, 0, quantity, side, None, None, None, None, notes)
        print("🚨 เกิดข้อผิดพลาดระหว่างเทรด:", e)
        return None

# -----------------------------
# เทรนโมเดล
# -----------------------------
def train_model(df):
    feature_cols = [
        "EMA_12", "EMA_26", "MACD", "Signal", "MACD_Hist",
        "SMA_50", "SMA_200", "RSI", "Fib_0.236", "Fib_0.382", "Fib_0.618",
        "Trend_Slope", "Trend_Mode", "BOS_Up", "BOS_Down"
    ]
    
    df = df.copy()
    df["target"] = np.where(df["close"].shift(-1) > df["close"], 1, 0)
    df.dropna(inplace=True)

    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"✅ ความแม่นยำของโมเดล: {acc:.4f}")
    print(f"💾 โมเดลถูกบันทึกไว้ที่ {MODEL_PATH}")
    return model, acc

# -----------------------------
# โหลดโมเดลที่เทรนแล้ว
# -----------------------------
def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print("⚠️ ไม่พบโมเดล ต้องเทรนใหม่ก่อน")
        return None
    model = joblib.load(path)
    print("📦 โหลดโมเดลสำเร็จ")
    return model

# -----------------------------
# ฟังก์ชันทำนายสัญญาณจากโมเดล
# -----------------------------
def predict_signal(model, df):
    if model is None:
        return "HOLD"

    # ใช้เฉพาะ feature เดียวกับตอน train
    feature_cols = [
        "EMA_12", "EMA_26", "MACD", "Signal", "MACD_Hist",
        "SMA_50", "SMA_200", "RSI", "Fib_0.236", "Fib_0.382", "Fib_0.618",
        "Trend_Slope", "Trend_Mode", "BOS_Up", "BOS_Down"
    ]

    try:
        last_row = df[feature_cols].iloc[-1:].copy()
        prediction = model.predict(last_row)[0]
    except Exception as e:
        print(f"❌ Error while predicting: {e}")
        return "HOLD"

    if prediction == 1:
        return "BUY"
    elif prediction == 0:
        return "SELL"
    else:
        return "HOLD"

# -----------------------------
# ดึงข้อมูลราคาจาก Binance
# -----------------------------
def get_historical_data(symbol="BTCUSDT", interval="1h", lookback=500):
    klines = client.get_historical_klines(symbol, interval, f"{lookback} hours ago UTC")
    df = pd.DataFrame(klines, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_asset_volume', 'number_of_trades',
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit='ms')
    df = df.set_index("timestamp")
    print(f"✅ ดึงข้อมูล {len(df)} แท่งเรียบร้อยจาก {symbol}")
    return df

# -----------------------------
# สร้าง Indicators เชิงลึก
# -----------------------------
def create_features(df):
    df = df.copy()
    close, high, low = df['close'], df['high'], df['low']

    # --- Moving Averages ---
    df['EMA_12'] = close.ewm(span=12).mean()
    df['EMA_26'] = close.ewm(span=26).mean()
    df['SMA_50'] = close.rolling(50).mean()
    df['SMA_200'] = close.rolling(200).mean()

    # --- MACD ---
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Hist'] = df['MACD'] - df['Signal']

    # --- RSI ---
    df['RSI'] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # --- Fibonacci ---
    recent_high = high.rolling(100).max()
    recent_low = low.rolling(100).min()
    diff = recent_high - recent_low
    df['Fib_0.236'] = recent_high - 0.236 * diff
    df['Fib_0.382'] = recent_high - 0.382 * diff
    df['Fib_0.618'] = recent_high - 0.618 * diff

    # --- Trend & BOS ---
    df['Trend_Slope'] = df['SMA_200'].diff()
    df['Trend_Mode'] = np.where(df['Trend_Slope'] > 0, 1, np.where(df['Trend_Slope'] < 0, -1, 0))
    df['Prev_High'] = high.shift(1).rolling(5).max()
    df['Prev_Low'] = low.shift(1).rolling(5).min()
    df['BOS_Up'] = (high > df['Prev_High']).astype(int)
    df['BOS_Down'] = (low < df['Prev_Low']).astype(int)

    df.ffill(inplace=True)
    df.fillna(0, inplace=True)

    print("📈 สร้าง indicators ครบชุด (EMA, MACD, RSI, Fib, Trend, BOS) เรียบร้อย")
    return df
