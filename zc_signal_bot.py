import json
import os
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

# ================= CẤU HÌNH BOT =================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

SYMBOL = "ZC=F"
INTERVAL = "1h"
DONCHIAN_PERIOD = 20
ATR_PERIOD = 14

ACCOUNT_CAPITAL = 50000  # Vốn $50,000
RISK_PCT = 0.01          # Rủi ro 1% = $500 / lệnh
POINT_VALUE = 50.0       # 1 cent = $50 (0.25 cent = $12.50)
TICK_SIZE = 0.25

SL_MULT = 2.0            # Stop Loss = 2 x ATR
TP_MULT = 3.0            # Take Profit = 3 x ATR
BE_MULT = 1.0            # Breakeven kích hoạt ở 1 x ATR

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
    df = yf.download(SYMBOL, period="1mo", interval=INTERVAL, progress=False)
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(CT_TZ)
    else:
        df.index = df.index.tz_convert(CT_TZ)

    df = df[df.index.map(is_zc_market_open)].copy()

    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()

    df["DC_High"] = df["High"].shift(1).rolling(DONCHIAN_PERIOD).max()
    df["DC_Low"] = df["Low"].shift(1).rolling(DONCHIAN_PERIOD).min()

    return df.dropna()


def calc_contracts(sl_distance_cents: float) -> tuple[int, float]:
    max_risk_usd = ACCOUNT_CAPITAL * RISK_PCT
    risk_per_contract = sl_distance_cents * POINT_VALUE
    if risk_per_contract <= 0:
        return 0, 0.0
    contracts = int(max_risk_usd // risk_per_contract)
    return contracts, contracts * risk_per_contract


def run_once():
    # Chế độ Test gửi tin nhắn Telegram (chạy được cả khi thị trường đóng cửa)
    if os.environ.get("TEST_MODE", "false").lower() == "true":
        send_telegram("✅ <b>Test Mode:</b> Bot ZC (1H) kết nối Telegram thành công!")
        print("Đã gửi tin nhắn Test Mode.")
        return

    now_ct = datetime.now(CT_TZ)
    if not is_zc_market_open(now_ct):
        print(f"[{now_ct.strftime('%Y-%m-%d %H:%M %Z')}] Đang trong giờ nghỉ phiên. Bỏ qua.")
        return

    df = fetch_data()
    if len(df) < 3:
        print("Không đủ dữ liệu từ yfinance.")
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
    dc_high = float(bar["DC_High"])
    dc_low = float(bar["DC_Low"])

    pos = state["position"]

    # 1. KIỂM TRA LỆNH ĐANG MỞ (SL / TP / BREAKEVEN)
    if pos is not None:
        side = pos["side"]
        entry = pos["entry"]
        sl = pos["sl"]
        tp = pos["tp"]
        be_trigger = pos["be_trigger"]
        contracts = pos["contracts"]

        closed_reason = None
        exit_price = None

        if side == "LONG":
            if low_p <= sl:
                closed_reason = "STOP LOSS (Hòa vốn)" if pos["be_hit"] else "STOP LOSS"
                exit_price = sl
            elif high_p >= tp:
                closed_reason = "TAKE PROFIT"
                exit_price = tp
            elif not pos["be_hit"] and high_p >= be_trigger:
                pos["sl"] = entry
                pos["be_hit"] = True
                send_telegram(
                    f"🛡 <b>CẬP NHẬT BREAKEVEN | ZC (LONG)</b>\n"
                    f"• Thời gian: {bar_time}\n"
                    f"• Giá chạm mốc 1×ATR ({be_trigger:.2f})\n"
                    f"• <b>Hành động:</b> Dời SL về <b>{entry:.2f}</b>"
                )

        elif side == "SHORT":
            if high_p >= sl:
                closed_reason = "STOP LOSS (Hòa vốn)" if pos["be_hit"] else "STOP LOSS"
                exit_price = sl
            elif low_p <= tp:
                closed_reason = "TAKE PROFIT"
                exit_price = tp
            elif not pos["be_hit"] and low_p <= be_trigger:
                pos["sl"] = entry
                pos["be_hit"] = True
                send_telegram(
                    f"🛡 <b>CẬP NHẬT BREAKEVEN | ZC (SHORT)</b>\n"
                    f"• Thời gian: {bar_time}\n"
                    f"• Giá chạm mốc 1×ATR ({be_trigger:.2f})\n"
                    f"• <b>Hành động:</b> Dời SL về <b>{entry:.2f}</b>"
                )

        if closed_reason:
            pnl_cents = (exit_price - entry) if side == "LONG" else (entry - exit_price)
            pnl_usd = pnl_cents * POINT_VALUE * contracts
            icon = "✅" if pnl_usd > 0 else ("⚖️" if pnl_usd == 0 else "❌")
            send_telegram(
                f"{icon} <b>ĐÓNG LỆNH ZC ({side}) - {closed_reason}</b>\n"
                f"• Thời gian: {bar_time}\n"
                f"• Entry: {entry:.2f} → Exit: {exit_price:.2f}\n"
                f"• Khối lượng: {contracts} HĐ\n"
                f"• P&L ước tính: <b>${pnl_usd:+,.2f}</b>"
            )
            state["position"] = None

    # 2. TÌM TÍN HIỆU MỚI
    if state["position"] is None and bar_ts.time() != dtime(13, 0):
        signal = None
        if close_p > dc_high:
            signal = "LONG"
        elif close_p < dc_low:
            signal = "SHORT"

        if signal:
            entry = round_tick(close_p)
            sl = round_tick(entry - SL_MULT * atr) if signal == "LONG" else round_tick(entry + SL_MULT * atr)
            tp = round_tick(entry + TP_MULT * atr) if signal == "LONG" else round_tick(entry - TP_MULT * atr)
            be_trigger = round_tick(entry + BE_MULT * atr) if signal == "LONG" else round_tick(entry - BE_MULT * atr)

            contracts, actual_risk = calc_contracts(abs(entry - sl))

            if contracts < 1:
                send_telegram(
                    f"⚠️ <b>BỎ QUA TÍN HIỆU ZC ({signal})</b>\n"
                    f"• Thời gian: {bar_time}\n"
                    f"• Giá đóng cửa: {entry:.2f} | ATR(14): {atr:.2f}\n"
                    f"• Lý do: Rủi ro 1 HĐ (${abs(entry - sl)*POINT_VALUE:.0f}) vượt 1% vốn."
                )
            else:
                icon = "🟢" if signal == "LONG" else "🔴"
                send_telegram(
                    f"{icon} <b>TÍN HIỆU MỚI: {signal} ZC (1H)</b>\n"
                    f"• Thời gian nến: {bar_time}\n"
                    f"• Entry: <b>{entry:.2f}</b>\n"
                    f"• Stop Loss (2×ATR): <b>{sl:.2f}</b>\n"
                    f"• Take Profit (3×ATR): <b>{tp:.2f}</b>\n"
                    f"• Mốc Breakeven (1×ATR): <b>{be_trigger:.2f}</b>\n"
                    f"• ATR(14): {atr:.2f} cent\n"
                    f"• Khối lượng: <b>{contracts} hợp đồng</b> (Rủi ro: ${actual_risk:,.0f})"
                )
                state["position"] = {
                    "side": signal,
                    "entry": entry,
                    "sl": sl,
                    "tp": tp,
                    "be_trigger": be_trigger,
                    "contracts": contracts,
                    "be_hit": False,
                    "entry_time": bar_time
                }

    state["last_bar"] = bar_time
    save_state(state)
    print(f"Xong nến {bar_time} | Close: {close_p:.2f} | ATR: {atr:.2f}")


if __name__ == "__main__":
    run_once()
