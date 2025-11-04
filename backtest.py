import pandas as pd
from model_utils import load_model, predict_signal
from data_utils import get_historical_data, create_features

def run_backtest(symbol="BTCUSDT", interval="1h", lookback="1000 hours"):
    print(f"🏁 เริ่ม Backtest สำหรับ {symbol} timeframe {interval}")
    df = get_historical_data(symbol, interval, lookback)
    df = create_features(df)

    model = load_model()
    df["signal"] = predict_signal(model, df)

    # --- แก้จุดคำนวณที่ error ---
    df["position"] = df["signal"].shift(1).fillna(0)
    df["position"] = df["position"].replace({"BUY": 1, "SELL": -1, "HOLD": 0})
    df["position"] = pd.to_numeric(df["position"], errors="coerce").fillna(0)

    df["return"] = pd.to_numeric(df["close"], errors="coerce").pct_change().fillna(0)
    df["strategy"] = df["position"] * df["return"]

    total_return = (df["strategy"] + 1).prod() - 1
    win_rate = (df["strategy"] > 0).sum() / len(df)
    trades = df["position"].diff().abs().sum() / 2

    print(f"📈 ผลลัพธ์ Backtest สำหรับ {symbol}")
    print(f"   - ผลตอบแทนรวม: {total_return*100:.2f}%")
    print(f"   - อัตราชนะ: {win_rate*100:.2f}%")
    print(f"   - จำนวนการเทรด: {int(trades)} ครั้ง")

    try:
        import matplotlib.pyplot as plt
        (1 + df["strategy"]).cumprod().plot(title=f"Backtest {symbol} Strategy")
        plt.show()
    except Exception as e:
        print("⚠️ ไม่สามารถแสดงกราฟได้:", e)

if __name__ == "__main__":
    run_backtest()
