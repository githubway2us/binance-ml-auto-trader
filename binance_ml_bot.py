import sys
import os
import json
import time
from datetime import datetime
from data_utils import get_historical_data, create_features
from model_utils import train_model, load_model, predict_signal, execute_live_trade
from backtest import run_backtest


def main():
    # โหลด config
    with open("config.json", "r") as f:
        config = json.load(f)

    if len(sys.argv) < 2:
        print("Usage: python binance_ml_bot.py [train|run|live|auto]")
        return

    mode = sys.argv[1].lower()
    symbol = config["symbol"]

    print(f"\n🚀 เริ่มโหมด: {mode.upper()} สำหรับ {symbol}\n")

    # ------------------ TRAIN MODE ------------------
    if mode == "train":
        print("📊 กำลังดึงข้อมูลจาก Binance...")
        df = get_historical_data(symbol, config["interval"], config["lookback"])
        df = create_features(df)
        model = train_model(df)
        print("✅ เทรนโมเดลเสร็จสิ้น และบันทึกไว้ใน models/latest_model.pkl")

    # ------------------ RUN MODE ------------------
    elif mode == "run":
        print("🔍 ทดสอบทำนายจากโมเดลล่าสุด (dry-run)")
        df = get_historical_data(symbol, config["interval"], config["lookback"])
        df = create_features(df)
        model = load_model()
        signal = predict_signal(model, df)
        print(f"📈 สัญญาณล่าสุด: {'BUY 🟢' if signal == 1 else 'SELL 🔴'}")

    # ------------------ LIVE MODE ------------------
    elif mode == "live":
        print("⚡ เริ่มเทรดแบบ LIVE (ใช้ config.json)")
        from binance import Client

        client = Client(config["api_key"], config["api_secret"], testnet=config.get("testnet", True))
        df = get_historical_data(symbol, config["interval"], config["lookback"])
        df = create_features(df)
        model = load_model()
        signal = predict_signal(model, df)
        execute_live_trade(client, symbol, signal, config["quantity"])

    # ------------------ AUTO MODE ------------------
    elif mode == "auto":
        print("🤖 เริ่มโหมด Auto-Live Trading")
        from binance import Client

        client = Client(config["api_key"], config["api_secret"], testnet=config.get("testnet", True))
        last_signal = None
        total_profit = 0

        while True:
            try:
                df = get_historical_data(symbol, config["interval"], config["lookback"])
                df = create_features(df)
                model = load_model()
                signal = predict_signal(model, df)
                price = df["close"].iloc[-1]

                print(f"\n🕒 {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} | ราคา: {price:.2f} | สัญญาณ: {signal}")

                # เทรดเฉพาะเมื่อสัญญาณเปลี่ยน
                if last_signal is None:
                    last_signal = signal
                    print("⚙️ สัญญาณเริ่มต้น - ยังไม่เทรด")
                elif signal != last_signal:
                    print("🚀 สัญญาณเปลี่ยน! ทำการเทรด...")
                    execute_live_trade(client, symbol, signal, config["quantity"])
                    last_signal = signal
                else:
                    print("⏳ ยังไม่มีสัญญาณใหม่...")

                # จำลองกำไรจาก 10 แท่งล่าสุด
                df["return"] = df["close"].pct_change()
                total_profit = (df["return"].iloc[-10:].sum()) * 100
                print(f"💹 กำไรสะสมจำลอง (10 แท่งล่าสุด): {total_profit:.2f}%")

            except Exception as e:
                print(f"⚠️ เกิดข้อผิดพลาดในลูป: {e}")

            print(f"🕑 รอ {config['auto_interval']} วินาที...\n")
            time.sleep(config["auto_interval"])

    # ------------------ INVALID MODE ------------------
    else:
        print("❌ ไม่พบโหมดที่ระบุ (train|run|live|auto)")


if __name__ == "__main__":
    main()
