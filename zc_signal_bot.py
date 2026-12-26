import json
import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

# ================= CẤU HÌNH BOT =================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

SYMBOL = "ZC=F"
INTERVAL = "1h"

# Tham số chiến lược Trend Pullback
EMA_PERIOD = 200
BB_PERIOD = 20
BB_STD = 2.0
RSI_PERIOD = 14
RSI_LONG_MAX = 45.0      # Long khi RSI(14) < 45
RSI_SHORT_MIN = 55.0     # Short khi RSI(14) > 55
ATR_PERIOD = 14
SL_MULT = 2.5            # Stop Loss = 2.5 x ATR(14)

# Quản lý vốn
ACCOUNT_CAPITAL = 50000  # Vốn $50,000
RISK_PCT = 0.01          # Rủi ro 1% = $500 / lệnh
POINT_VALUE = 50.0       # 1 cent = $50 (0.25 cent = $12.50)
TICK_SIZE = 0.25

STATE_FILE = "zc_bot_state.json"
CT_TZ = ZoneInfo("America/Chicago")
# ================================================


def is_zc_market_open(dt: datetime) -> bool:
    """Kiểm tra thời điểm dt (theo giờ CT) có nằm trong phiên giao dịch ZC không."""
    dt_ct = dt.astimezone(CT_TZ)
    wd = dt_ct.weekday()  # 0=Thứ 2, ..., 4=Thứ 6, 5=Thứ 7, 6=Chủ nhật
    t = dt_ct.time()

    if wd == 5:  # Thứ 7 nghỉ cả ngày
        return False
    if wd == 6:  # Chủ nhật mở phiên đêm từ 19:00 CT
        return t >= dtime(19, 0)
    if wd == 4:  # Thứ 6 đóng cửa lúc 13:20 CT
        return (t < dtime(7, 45)) or (dtime(8, 30) <= t < dtime(13, 20))
    return (
        (t < dtime(7, 45))
        or (dtime(8, 30) <= t < dtime(13, 20))
        or (t >= dtime(19, 0))
    )


def round_tick(price: float) -> float:
    return round(price / TICK_SIZE) * TICK_SIZE


def send_telegram(message: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID!")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    res = requests.post(url, json=payload, timeout=15)
    res.raise_for_status()


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"last_bar": None, "position": None}


def save_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def fetch_data() -> pd.DataFrame:
    """Lấy dữ liệu 3 tháng (đủ nến cho EMA200 ổn định), lọc phiên CBOT và tính chỉ báo."""
    df = yf.download(SYMBOL, period="3mo", interval=INTERVAL, progress=False)
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(CT_TZ)
    else:
        df.index = df.index.tz_convert(CT_TZ)

    # Lọc chỉ giữ nến trong khung giờ giao dịch chính thức
    df = df[df.index.map(is_zc_market_open)].copy()

    # Wilder's ATR(14)
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()

    # Bollinger Bands (20, 2.0)
    df["SMA20"] = df["Close"].rolling(BB_PERIOD).mean()
    std20 = df["Close"].rolling(BB_PERIOD).std()
    df["BB_Upper"] = df["SMA20"] + BB_STD * std20
    df["BB_Lower"] = df["SMA20"] - BB_STD * std20

    # Wilder's RSI(14)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = (100 - (100 / (1 + rs))).fillna(100.0)

    # EMA(200) xác định xu hướng chính
    df["EMA200"] = df["Close"].ewm(span=EMA_PERIOD, adjust=False).mean()

    return df.dropna()


def calc_contracts(sl_distance_cents: float) -> tuple[int, float]:
    max_risk_usd = ACCOUNT_CAPITAL * RISK_PCT
    risk_per_contract = sl_distance_cents * POINT_VALUE
    if risk_per_contract <= 0:
        return 0, 0.0
    contracts = int(max_risk_usd // risk_per_contract)
    return contracts, contracts * risk_per_contract


def run_once():
    # Chế độ Test gửi tin nhắn Telegram (chạy được cả cuối tuần)
    if os.environ.get("TEST_MODE", "false").lower() == "true":
        send_telegram("✅ <b>Test Mode:</b> Bot ZC Trend Pullback (1H) kết nối Telegram thành công!")
        print("Đã gửi tin nhắn Test Mode.")
        return

    now_ct = datetime.now(CT_TZ)
    if not is_zc_market_open(now_ct):
        print(f"[{now_ct.strftime('%Y-%m-%d %H:%M %Z')}] Đang trong giờ nghỉ phiên. Bỏ qua.")
        return

    df = fetch_data()
    if len(df) < EMA_PERIOD + 5:
        print("Không đủ dữ liệu từ yfinance để tính EMA(200).")
        return

    bar = df.iloc[-2]
    bar_ts = df.index[-2]
    bar_time = bar_ts.strftime("%Y-%m-%d %H:%M %Z")

    state = load_state()
    if state["last_bar"] == bar_time:
        print(f"Nến {bar_time} đã xử lý trước đó.")
        return

    close_p = float(bar["Close"])
    high_p = float(bar["High"])
    low_p = float(bar["Low"])
    atr = float(bar["ATR"])
    bb_upper = float(bar["BB_Upper"])
    bb_lower = float(bar["BB_Lower"])
    rsi14 = float(bar["RSI14"])
    ema200 = float(bar["EMA200"])

    pos = state["position"]

    # 1. KIỂM TRA LỆNH ĐANG MỞ (SL CỐ ĐỊNH / TP ĐỘNG THEO DẢI BB ĐỐI DIỆN)
    if pos is not None:
        side = pos["side"]
        entry = pos["entry"]
        sl = pos["sl"]
        contracts = pos["contracts"]

        closed_reason = None
        exit_price = None

        if side == "LONG":
            if low_p <= sl:
                closed_reason = "STOP LOSS"
                exit_price = sl
            elif high_p >= bb_upper:
                closed_reason = "TAKE PROFIT (Chạm BB Trên)"
                exit_price = round_tick(bb_upper)
        elif side == "SHORT":
            if high_p >= sl:
                closed_reason = "STOP LOSS"
                exit_price = sl
            elif low_p <= bb_lower:
                closed_reason = "TAKE PROFIT (Chạm BB Dưới)"
                exit_price = round_tick(bb_lower)

        if closed_reason:
            pnl_cents = (exit_price - entry) if side == "LONG" else (entry - exit_price)
            pnl_usd = pnl_cents * POINT_VALUE * contracts
            icon = "✅" if pnl_usd > 0 else "❌"
            send_telegram(
                f"{icon} <b>ĐÓNG LỆNH ZC ({side}) - {closed_reason}</b>\n"
                f"• Thời gian: {bar_time}\n"
                f"• Entry: {entry:.2f} → Exit: <b>{exit_price:.2f}</b>\n"
                f"• Khối lượng: {contracts} HĐ\n"
                f"• P&L ước tính (chưa phí): <b>${pnl_usd:+,.2f}</b>"
            )
            state["position"] = None

    # 2. TÌM TÍN HIỆU MỚI (TREND PULLBACK: EMA200 + BB + RSI14)
    if state["position"] is None and bar_ts.time() != dtime(13, 0):
        signal = None
        if close_p > ema200 and close_p < bb_lower and rsi14 < RSI_LONG_MAX:
            signal = "LONG"
        elif close_p < ema200 and close_p > bb_upper and rsi14 > RSI_SHORT_MIN:
            signal = "SHORT"

        if signal:
            entry = round_tick(close_p)
            sl = round_tick(entry - SL_MULT * atr) if signal == "LONG" else round_tick(entry + SL_MULT * atr)
            tp_ref = round_tick(bb_upper) if signal == "LONG" else round_tick(bb_lower)

            contracts, actual_risk = calc_contracts(abs(entry - sl))

            if contracts < 1:
                send_telegram(
                    f"⚠️ <b>BỎ QUA TÍN HIỆU ZC ({signal})</b>\n"
                    f"• Thời gian: {bar_time}\n"
                    f"• Giá: {entry:.2f} | ATR(14): {atr:.2f}\n"
                    f"• Lý do: Rủi ro 1 HĐ (${abs(entry - sl)*POINT_VALUE:.0f}) vượt 1% vốn."
                )
            else:
                icon = "🟢" if signal == "LONG" else "🔴"
                tp_label = "BB Trên" if signal == "LONG" else "BB Dưới"
                send_telegram(
                    f"{icon} <b>TÍN HIỆU MỚI: {signal} ZC (1H - Trend Pullback)</b>\n"
                    f"• Thời gian nến: {bar_time}\n"
                    f"• Entry: <b>{entry:.2f}</b>\n"
                    f"• Stop Loss (2.5×ATR): <b>{sl:.2f}</b>\n"
                    f"• Take Profit động ({tp_label} hiện tại): <b>{tp_ref:.2f}</b>\n"
                    f"• Chỉ báo: EMA200={ema200:.2f} | RSI14={rsi14:.1f} | ATR={atr:.2f}\n"
                    f"• Khối lượng: <b>{contracts} hợp đồng</b> (Rủi ro: ${actual_risk:,.0f})"
                )
                state["position"] = {
                    "side": signal,
                    "entry": entry,
                    "sl": sl,
                    "contracts": contracts,
                    "entry_time": bar_time
                }

    state["last_bar"] = bar_time
    save_state(state)
    print(
        f"Xong nến {bar_time} | Close: {close_p:.2f} | EMA200: {ema200:.2f} | "
        f"BB: [{bb_lower:.2f}, {bb_upper:.2f}] | RSI14: {rsi14:.1f}"
    )


if __name__ == "__main__":
    run_once()
