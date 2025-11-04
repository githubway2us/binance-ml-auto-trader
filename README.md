# Auto Trader (Binance Testnet ML Bot)

## วิธีใช้
1. ติดตั้ง dependencies:
   pip install -r requirements.txt
2. ใส่ API key ของ Binance (หรือ Testnet) ใน config.json
3. รัน:
   python binance_ml_bot.py

บอทจะ:
- ดึงข้อมูลราคา
- คำนวณ indicators (EMA, MACD, RSI ฯลฯ)
- ฝึกโมเดล RandomForest
- ทำ backtest
- ประเมินสัญญาณล่าสุดและแสดงผลการซื้อ/ขาย (dry-run)
# binance-ml-auto-trader
# binance-ml-auto-trader
