import json
import os
from datetime import datetime

LOG_FILE = os.path.join(os.path.dirname(__file__), "trade_log.json")

def log_trade(mode, signal_label, symbol, price, quantity, side,
              usdt_before=None, usdt_after=None, coin_before=None, coin_after=None, notes=None):
    """บันทึกข้อมูลการเทรดอย่างละเอียด"""
    trade = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "signal": signal_label,
        "symbol": symbol,
        "side": side,
        "price": price,
        "quantity": quantity,
        "usdt_before": usdt_before,
        "usdt_after": usdt_after,
        "coin_before": coin_before,
        "coin_after": coin_after,
        "profit": None if (usdt_before is None or usdt_after is None) else usdt_after - usdt_before,
        "notes": notes,
    }

    # สร้างไฟล์ log ถ้ายังไม่มี
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w") as f:
            json.dump([], f)

    # โหลด log เดิม
    with open(LOG_FILE, "r") as f:
        try:
            trades = json.load(f)
        except json.JSONDecodeError:
            trades = []

    # เพิ่ม log ใหม่
    trades.append(trade)

    # บันทึกกลับลงไฟล์
    with open(LOG_FILE, "w") as f:
        json.dump(trades, f, indent=4)

    print(f"🧾 บันทึกการเทรดสำเร็จ: {side} {symbol} ที่ราคา {price}")

def read_trades(limit=50):
    """อ่านข้อมูล log ย้อนหลัง"""
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, "r") as f:
        trades = json.load(f)
    return trades[-limit:]
