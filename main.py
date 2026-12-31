from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
from google import genai
from google.genai import types
from pydantic import BaseModel
import pandas as pd
import numpy as np
import urllib.request
import json

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

app = FastAPI(title="PipsDoctor Pro")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Candle(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float

class NewsItem(BaseModel):
    title: str
    pub_date: str
    impact: str

class TradeAnalysis(BaseModel):
    symbol: str
    timeframe: str
    current_price: float
    source: str
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    confidence_score: int
    technical_reasons: list[str] = []
    price_action_reasons: list[str] = []
    news_events: list[NewsItem] = []
    candles: list[Candle] = []

class AccountConnectRequest(BaseModel):
    login: int
    password: str
    server: str

class ExecuteTradeRequest(BaseModel):
    symbol: str
    action: str
    volume: float = 0.01
    sl: float = 0.0
    tp: float = 0.0

class ChatRequest(BaseModel):
    message: str
    symbol: str = "EURUSD"
    current_bias: str = "NEUTRAL"

class ChatResponse(BaseModel):
    reply: str

def fetch_economic_news() -> list[NewsItem]:
    try:
        req = urllib.request.Request(
            "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            items = []
            for ev in data[:5]:
                impact = ev.get("impact", "Low").upper()
                items.append(NewsItem(
                    title=f"{ev.get('country', '')} - {ev.get('title', '')}",
                    pub_date=ev.get("date", "Live")[:16],
                    impact=impact if impact in ["HIGH", "MEDIUM"] else "LOW"
                ))
            if items:
                return items
    except Exception:
        pass

    return [
        NewsItem(title="USD - Federal Reserve Liquidity Operations", pub_date="Live Flow", impact="HIGH"),
        NewsItem(title="EUR - ECB Core Inflation Outlook", pub_date="Live Flow", impact="HIGH"),
        NewsItem(title="XAU - Gold Institutional Reserve Flows", pub_date="Live Flow", impact="MEDIUM"),
    ]

def calculate_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    df['ema_fast'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['ema_slow'] = df['Close'].ewm(span=50, adjust=False).mean()
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    df['rsi'] = df['rsi'].fillna(50)
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.rolling(window=14).mean().bfill()
    return df

@app.post("/api/account/connect")
def connect_account(req: AccountConnectRequest):
    if not MT5_AVAILABLE:
        raise HTTPException(status_code=500, detail="MetaTrader5 Python module not installed. Run 'pip install MetaTrader5'.")

    if not mt5.initialize():
        raise HTTPException(status_code=500, detail="Could not initialize MT5. Ensure MetaTrader 5 is open on your laptop.")

    authorized = mt5.login(login=int(req.login), password=str(req.password), server=str(req.server).strip())
    if not authorized:
        err = mt5.last_error()
        raise HTTPException(status_code=401, detail=f"MT5 login failed: {err}")

    acc = mt5.account_info()
    return {
        "status": "connected",
        "login": req.login,
        "balance": acc.balance if acc else 0.0,
        "equity": acc.equity if acc else 0.0,
        "currency": acc.currency if acc else "USD"
    }

@app.post("/api/trade/execute")
def execute_trade(req: ExecuteTradeRequest):
    if not MT5_AVAILABLE or not mt5.terminal_info():
        raise HTTPException(status_code=400, detail="MetaTrader 5 terminal is not connected.")

    action_type = req.action.upper()
    sym = req.symbol.upper()

    matched_sym = sym
    if not mt5.symbol_select(sym, True):
        for s in mt5.symbols_get():
            if sym in s.name:
                matched_sym = s.name
                mt5.symbol_select(matched_sym, True)
                break

    tick = mt5.symbol_info_tick(matched_sym)
    if not tick:
        raise HTTPException(status_code=400, detail=f"No tick data available for {matched_sym}")

    price = tick.ask if action_type == "BUY" else tick.bid
    order_type = mt5.ORDER_TYPE_BUY if action_type == "BUY" else mt5.ORDER_TYPE_SELL

    trade_req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": matched_sym,
        "volume": float(req.volume),
        "type": order_type,
        "price": price,
        "sl": float(req.sl),
        "tp": float(req.tp),
        "deviation": 20,
        "magic": 202610,
        "comment": "PipsDoctor Pro",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(trade_req)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        raise HTTPException(status_code=500, detail=f"Order rejected ({result.retcode}): {result.comment}")

    return {"status": "success", "ticket": result.order, "price": result.price}

@app.get("/api/analyze", response_model=TradeAnalysis)
def analyze(symbol: str = "EURUSD", timeframe: str = "1h"):
    raw_df = pd.DataFrame()
    data_source = "Global Web Aggregator"

    if MT5_AVAILABLE and mt5.terminal_info():
        tf_map = {
            "15m": mt5.TIMEFRAME_M15,
            "1h": mt5.TIMEFRAME_H1,
            "4h": mt5.TIMEFRAME_H4,
            "1d": mt5.TIMEFRAME_D1
        }
        mt_tf = tf_map.get(timeframe, mt5.TIMEFRAME_H1)
        matched_sym = symbol
        if not mt5.symbol_select(symbol, True):
            for s in mt5.symbols_get():
                if symbol in s.name:
                    matched_sym = s.name
                    mt5.symbol_select(matched_sym, True)
                    break

        rates = mt5.copy_rates_from_pos(matched_sym, mt_tf, 0, 100)
        if rates is not None and len(rates) > 30:
            raw_df = pd.DataFrame(rates)
            raw_df['Open'] = raw_df['open']
            raw_df['High'] = raw_df['high']
            raw_df['Low'] = raw_df['low']
            raw_df['Close'] = raw_df['close']
            raw_df.index = pd.to_datetime(raw_df['time'], unit='s')
            data_source = "Live MT5 Broker Feed"

    if raw_df.empty:
        import yfinance as yf
        tickers_to_try = ["GC=F", "XAUUSD=X", "GLD"] if symbol == "XAUUSD" else [f"{symbol}=X"]
        valid_intervals = {"15m": ("1mo", "15m"), "1h": ("1mo", "1h"), "1d": ("1y", "1d")}
        period, interval = valid_intervals.get(timeframe, ("1mo", "1h"))
        raw_df = None
        for pair_sym in tickers_to_try:
            temp_df = yf.Ticker(pair_sym).history(period=period, interval=interval)
            if temp_df is not None and not temp_df.empty and len(temp_df) >= 30:
                raw_df = temp_df
                break
        if raw_df is None or raw_df.empty or len(raw_df) < 30:
            raise HTTPException(status_code=503, detail=f"Data feed unavailable for {symbol}.")

    df = calculate_technical_features(raw_df.copy())
    candles = [
        Candle(
            time=int(idx.timestamp()),
            open=round(float(row['Open']), 5),
            high=round(float(row['High']), 5),
            low=round(float(row['Low']), 5),
            close=round(float(row['Close']), 5)
        )
        for idx, row in df.iterrows()
    ]

    last = df.iloc[-1]
    prev1 = df.iloc[-2]
    curr_price = float(last['Close'])
    atr = float(last['atr'])

    tech_reasons = []
    pa_reasons = []
    bullish = 0
    bearish = 0

         if last['ema_fast'] > last['ema_slow']:
        bullish += 2
        tech_reasons.append("EMA 20 > EMA 50: Bullish structural trend established.")
    elif last['ema_fast'] < last['ema_slow']:
        bearish += 2
        tech_reasons.append("EMA 20 < EMA 50: Bearish structural trend in control.")

    if float(last['Close']) > float(last['ema_fast']):
        bullish += 1
        tech_reasons.append("Price is trading above EMA 20 (short-term bullish control).")
    elif float(last['Close']) < float(last['ema_fast']):
        bearish += 1
        tech_reasons.append("Price is trading below EMA 20 (short-term bearish control).")

 

    if float(last['rsi']) > 55:
        bullish += 1
        tech_reasons.append("RSI shows sustained buyer momentum.")
    elif float(last['rsi']) < 45:
        bearish += 1
        tech_reasons.append("RSI highlights prevailing selling pressure.")

    high_20 = df['High'].iloc[-21:-1].max()
    low_20 = df['Low'].iloc[-21:-1].min()

        if prev1['High'] > high_20 and last['Close'] < high_20:
        bearish += 3
        pa_reasons.append("CRT Liquidity Sweep: Price pierced swing high and closed back inside range.")
    elif prev1['Low'] < low_20 and last['Close'] > low_20:
        bullish += 3
        pa_reasons.append("CRT Liquidity Sweep: Price swept swing low and reclaimed range.")


    digits = 2 if "XAU" in symbol else (3 if "JPY" in symbol else 5)
    if bullish > bearish and bullish >= 3:
        direction = "BUY"
        entry_price = curr_price
        stop_loss = round(max(curr_price - (1.5 * atr), low_20), digits)
        sl_dist = abs(entry_price - stop_loss)
        take_profit = round(entry_price + (sl_dist * 3.0), digits)
        confidence = min(94, 55 + (bullish * 6))
    elif bearish > bullish and bearish >= 3:
        direction = "SELL"
        entry_price = curr_price
        stop_loss = round(min(curr_price + (1.5 * atr), high_20), digits)
        sl_dist = abs(stop_loss - entry_price)
        take_profit = round(entry_price - (sl_dist * 3.0), digits)
        confidence = min(94, 55 + (bearish * 6))
    else:
        if bullish > bearish:
            direction = "BUY"
            entry_price = curr_price
            stop_loss = round(curr_price - (1.5 * atr), digits)
            sl_dist = abs(entry_price - stop_loss)
            take_profit = round(entry_price + (sl_dist * 3.0), digits)
            confidence = min(80, 52 + (bullish * 5))
            pa_reasons.append("Price action bias: Bullish structure and upward momentum.")
        elif bearish > bullish:
            direction = "SELL"
            entry_price = curr_price
            stop_loss = round(curr_price + (1.5 * atr), digits)
            sl_dist = abs(stop_loss - entry_price)
            take_profit = round(entry_price - (sl_dist * 3.0), digits)
            confidence = min(80, 52 + (bearish * 5))
            pa_reasons.append("Price action bias: Bearish structure and downward momentum.")
        else:
            direction = "NEUTRAL"
            entry_price = curr_price
            stop_loss = curr_price
            take_profit = curr_price
            confidence = 50
            pa_reasons.append("Consolidation: Price action is balanced with no clear trend.")


           
             


    sl_dist = abs(entry_price - stop_loss)
    tp_dist = abs(take_profit - entry_price)
    rr = round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0

    return TradeAnalysis(
        symbol=symbol,
        timeframe=timeframe,
        current_price=round(curr_price, digits),
        source=data_source,
        direction=direction,
        entry_price=round(entry_price, digits),
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_reward=rr,
        confidence_score=confidence,
        technical_reasons=tech_reasons,
        price_action_reasons=pa_reasons,
        news_events=fetch_economic_news(),
        candles=candles
    )

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

SYSTEM_PROMPT = """
You are PipsDoctor AI, an elite institutional Forex trading assistant and educator.
Expertise:
- Smart Money Concepts (SMC): liquidity sweeps, fair value gaps (FVG), order blocks.
- Candle Range Theory (CRT): high/low boundaries, wick sweeps, candle body closes.
- Strict Risk Management: lot size calculations, 1% rule, risk-to-reward ratios.
- Gold (XAUUSD) & major FX pairs session dynamics (London & New York sessions).
Keep your answers direct, practical, institutional, and under 4-5 sentences.
"""
genai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
@app.post("/api/chat", response_model=ChatResponse)

async def bot_chat(req: ChatRequest):
    if not genai_client:
        return ChatResponse(reply="API key not detected. Verify GEMINI_API_KEY in Render settings.")

    prompt = (
        f"Active Symbol: {req.symbol}\n"
        f"Current Market Bias: {req.current_bias}\n"
        f"User Question: {req.message}"
    )

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


    for model_name in models_to_try:
        try:
            response = genai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        f"{SYSTEM_PROMPT}\n"
                        "Be direct, accurate, and concise. Answer any question the user asks clearly."
                    ),
                    temperature=0.4,
                    max_output_tokens=250,
                    
                ),
            )
            if response and response.text:
                return ChatResponse(reply=response.text.strip())
        except Exception as e:
                print(f"[BOT_CHAT ERROR] {model_name}: {e}", flush=True)
                continue


    return ChatResponse(
        reply=(
            f"I'm temporarily busy reaching the AI server for your question on {req.symbol} "
            f"({req.current_bias}). Please resend in a few seconds."
        )
    )

@app.get("/api/calendar")
def get_economic_calendar():
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=6)
        if res.status_code == 200:
            events = res.json()
            filtered = []
            for ev in events:
                # Target High and Medium impact news affecting USD, EUR, GBP, or Gold
                if ev.get("impact") in ["High", "Medium"] and ev.get("country") in ["USD", "EUR", "GBP"]:
                    filtered.append({
                        "impact": ev.get("impact").upper(),
                        "currency": ev.get("country"),
                        "title": ev.get("title"),
                        "date": ev.get("date"),
                        "forecast": ev.get("forecast") or "-",
                        "previous": ev.get("previous") or "-"
                    })
            return {"status": "success", "news": filtered[:8]}
    except Exception as e:
        pass
    
    return {
        "status": "fallback",
        "news": [
            {"impact": "HIGH", "currency": "USD", "title": "Federal Reserve Rate Decision", "forecast": "-", "previous": "-"},
            {"impact": "HIGH", "currency": "EUR", "title": "ECB Monetary Policy Statement", "forecast": "-", "previous": "-"}
        ]
    }

@app.get("/")
async def read_index():
    return FileResponse("static/index.html")

app.mount("/", StaticFiles(directory="static", html=True), name="static")
if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
