import pandas as pd
import numpy as np
import ta
import json
from binance.client import Client

# -------------------------------
# โหลด config และเชื่อมต่อ Binance API
# -------------------------------
with open("config.json", "r") as f:
    config = json.load(f)

api_key = config.get("api_key")
api_secret = config.get("api_secret")
client = Client(api_key, api_secret, testnet=config.get("testnet", True))


# -------------------------------
# ดึงข้อมูลราคาย้อนหลังจาก Binance
# -------------------------------
def get_historical_data(symbol="BTCUSDT", interval="1h", lookback=500):
    """ดึงข้อมูลราคาย้อนหลังจาก Binance"""
    try:
        klines = client.get_historical_klines(symbol, interval, f"{lookback} hours ago UTC")
        df = pd.DataFrame(klines, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        numeric_cols = ["open", "high", "low", "close", "volume"]
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        df = df.set_index("timestamp")
        df = df.ffill().bfill()
        print(f"✅ ดึงข้อมูล {len(df)} แท่งเรียบร้อยจาก {symbol}")
        return df
    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาดในการดึงข้อมูล: {e}")
        return pd.DataFrame()


# -------------------------------
# สร้าง Feature สำหรับโมเดล ML
# -------------------------------
def create_features(df):
    """สร้าง indicators สำหรับใช้เทรนโมเดล"""
    if df.empty:
        print("⚠️ ไม่มีข้อมูลสำหรับสร้างฟีเจอร์")
        return df

    df = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- Moving Averages ---
    df["EMA_12"] = close.ewm(span=12).mean()
    df["EMA_26"] = close.ewm(span=26).mean()
    df["SMA_50"] = close.rolling(50).mean()
    df["SMA_200"] = close.rolling(200).mean()

    # --- MACD ---
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["Signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_Hist"] = df["MACD"] - df["Signal"]

    # --- RSI ---
    df["RSI"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # --- Bollinger Bands ---
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    df["BB_high"] = bb.bollinger_hband()
    df["BB_low"] = bb.bollinger_lband()
    df["BB_width"] = df["BB_high"] - df["BB_low"]

    # --- ATR ---
    df["ATR"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    # --- Fibonacci Retracement Zones ---
    recent_high = high.rolling(100).max()
    recent_low = low.rolling(100).min()
    diff = recent_high - recent_low
    df["Fib_0.236"] = recent_high - 0.236 * diff
    df["Fib_0.382"] = recent_high - 0.382 * diff
    df["Fib_0.618"] = recent_high - 0.618 * diff

    # --- Trend Detection ---
    df["Trend_Slope"] = df["SMA_200"].diff()
    df["Trend_Mode"] = np.where(df["Trend_Slope"] > 0, 1, np.where(df["Trend_Slope"] < 0, -1, 0))

    # --- Sideway Detection ---
    df["Sideway"] = (df["ATR"] / df["close"] < 0.005).astype(int)

    # --- Break of Structure (BOS) ---
    df["Prev_High"] = high.shift(1).rolling(5).max()
    df["Prev_Low"] = low.shift(1).rolling(5).min()
    df["BOS_Up"] = (high > df["Prev_High"]).astype(int)
    df["BOS_Down"] = (low < df["Prev_Low"]).astype(int)

    # --- Normalize Missing Values ---
    df = df.ffill().bfill().replace([np.inf, -np.inf], 0)

    print("📈 สร้างฟีเจอร์ทั้งหมดเรียบร้อย (EMA, SMA, MACD, RSI, BB, Fib, ATR, BOS, Trend)")
    return df
