# Multi-agent PAPER trading system. Runs hourly on GitHub Actions and writes docs/data/system.json for the dashboard.
# Agents: 1 Market Analyst, 2 News, 3 Candlestick, 4 Live Feed & Liquidity, 5 Confirmation (the only one that can open a trade).
# Entries come from ONE rule that passed testing (daily 20-day breakout in the 200-EMA trend direction). Each asset must also
# pass its own history check first. News, candlesticks and the live feed can only HOLD a trade back, never create one.
import json
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests

MODE = "paper"  # fake money only. Real-money execution is a separate step, after months of paper results.
START_BAL, RISK, RR, AM, N = 10000.0, 0.005, 2.0, 2.5, 20  # risk 0.5% to make 1%
MAX_OPEN, MAX_CRYPTO = 3, 2
DATA = "docs/data/system.json"
COST = {"crypto": 0.0015, "gold": 0.0004, "forex": 0.0002}  # fee + slippage per side
ASSETS = {"ETH": ("crypto", "ETH-USD"), "BTC": ("crypto", "BTC-USD"), "SOL": ("crypto", "SOL-USD"), "ADA": ("crypto", "ADA-USD"),
          "LTC": ("crypto", "LTC-USD"), "GOLD": ("gold", "GC=F"), "EURUSD": ("forex", "EURUSD=X"), "GBPUSD": ("forex", "GBPUSD=X"),
          "USDJPY": ("forex", "JPY=X")}
WORDS = {"ETH": "ethereum|ether|eth", "BTC": "bitcoin|btc", "SOL": "solana|sol", "ADA": "cardano|ada", "LTC": "litecoin|ltc"}
HAZARD = ["hack", "exploit", "ban ", "lawsuit", "sues", "sec charges", "crash", "liquidat", "delist", "bankrupt", "insolven", "outage",
          "stolen", "rug pull", "default", "emergency", "sanction", "intervention", "collapse"]
CB = "https://api.exchange.coinbase.com/products/{}"
CRYPTO_FEEDS = ["https://www.coindesk.com/arc/outboundfeeds/rss/", "https://cointelegraph.com/rss"]
NOW = pd.Timestamp.now(tz="UTC")
TODAY = NOW.tz_localize(None).normalize()


def get(url, **kw):
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 paper-agent"}, timeout=20, **kw)
    r.raise_for_status()
    return r


def add_ind(df):
    c = df.Close
    df["e200"] = c.ewm(span=200, adjust=False).mean()
    tr = pd.concat([df.High - df.Low, (df.High - c.shift()).abs(), (df.Low - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["hh"], df["ll"] = df.High.rolling(N).max().shift(), df.Low.rolling(N).min().shift()
    return df.dropna(subset=["e200", "atr", "hh", "ll"])


def fetch(name, long):
    kind, sym = ASSETS[name]
    live = None
    if kind == "crypto":
        end, left, rows = TODAY.tz_localize("UTC"), 3000 if long else 450, []
        while left > 0:
            n = min(300, left)
            start = end - pd.Timedelta(days=n)
            rows += get(CB.format(sym) + "/candles", params={"granularity": 86400, "start": start.isoformat(), "end": end.isoformat()}).json()
            end, left = start, left - n
        df = pd.DataFrame(rows, columns=["t", "Low", "High", "Open", "Close", "Volume"])
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t"), unit="s")).normalize()
        live = float(get(CB.format(sym) + "/ticker").json()["price"])
    else:
        import yfinance as yf
        df = yf.Ticker(sym).history(period="10y" if long else "2y", interval="1d", auto_adjust=True)[["Open", "High", "Low", "Close", "Volume"]]
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        if len(df) and df.index[-1] >= TODAY:
            live = float(df.Close.iloc[-1])  # today's unfinished bar = latest price
    df = df[~df.index.duplicated()].sort_index().dropna(subset=["Open", "High", "Low", "Close"])
    df = add_ind(df[df.index < TODAY].copy())
    if len(df) < 60:
        raise ValueError("not enough candles")
    return {"df": df, "live": live if live else float(df.Close.iloc[-1]), "long": long}


def backtest(df, side):
    H, L, C, A, E, HH, LL = (df[x].values for x in ("High", "Low", "Close", "atr", "e200", "hh", "ll"))
    out, pos = [], None
    for i in range(1, len(df)):
        if pos:
            d, stop, tp, dist, e = pos
            hs, ht = (L[i] <= stop, H[i] >= tp) if d > 0 else (H[i] >= stop, L[i] <= tp)
            if hs or ht:
                out.append((df.index[i], (-1.0 if hs else RR) - 2 * side * e / dist))
                pos = None
            continue
        d = 1 if (C[i] > HH[i] and C[i] > E[i]) else -1 if (C[i] < LL[i] and C[i] < E[i]) else 0
        if d:
            dist = AM * A[i]
            pos = (d, C[i] - d * dist, C[i] + d * RR * dist, dist, C[i])
    return pd.DataFrame(out, columns=["date", "R"])


def pf(r):
    w, l = r[r > 0].sum(), -r[r <= 0].sum()
    return float(w / l) if l else 9.99


def history_check(df, kind):  # the validation gate: is the rule enabled for this asset?
    t = backtest(df, COST[kind])
    if len(t) < 25:
        return {"ok": False, "n": len(t), "pf": None, "late": None, "checked": str(TODAY.date())}
    a, b = pf(t.R), pf(t.R.iloc[len(t) // 2:])
    return {"ok": bool(a >= 1.2 and b >= 1.0), "n": len(t), "pf": round(a, 2), "late": round(b, 2), "checked": str(TODAY.date())}


def rss(url, params=None):
    try:
        out = []
        for it in ET.fromstring(get(url, params=params).content).iter("item"):
            t = pd.to_datetime(it.findtext("pubDate"), utc=True, errors="coerce")
            title = (it.findtext("title") or "").strip()
            if pd.notna(t) and NOW - t < pd.Timedelta(hours=24) and title:
                out.append({"t": t.strftime("%d %b %H:%M"), "title": title[:110], "hz": any(h in title.lower() for h in HAZARD)})
        return out
    except Exception:
        return None


def market_agent(df):
    r = df.iloc[-1]
    d = 1 if (r.Close > r.hh and r.Close > r.e200) else -1 if (r.Close < r.ll and r.Close < r.e200) else 0
    dist = AM * r.atr
    return {"trend": "up" if r.Close > r.e200 else "down", "signal": d, "entry": float(r.Close), "dist": float(dist),
            "stop": float(r.Close - d * dist), "tp": float(r.Close + d * RR * dist), "candle": str(df.index[-1].date()),
            "up_level": float(df.High.tail(N).max()), "down_level": float(df.Low.tail(N).min())}


def news_agent(name, kind, shared, own):
    items = shared if kind == "crypto" else own
    if items is None:
        return {"ok": False, "veto": False, "hz": 0, "heads": [], "note": "news feed unreachable, trading without a news check"}
    if kind == "crypto":
        mine = [i for i in items if re.search(r"\b(" + WORDS[name] + r")\b", i["title"].lower())]
        veto = sum(i["hz"] for i in mine) >= 2 or sum(i["hz"] for i in items) >= 4
        heads = (mine or items)[:4]
    else:
        veto, heads = sum(i["hz"] for i in items) >= 2, items[:4]
    return {"ok": True, "veto": bool(veto), "hz": int(sum(i["hz"] for i in heads)), "heads": heads, "note": "negative news" if veto else "clear"}


def candle_agent(df):
    o, h, l, c = (df[x].values[-3:] for x in ("Open", "High", "Low", "Close"))
    b = abs(c[-1] - o[-1])
    lw, uw, pats, s = min(o[-1], c[-1]) - l[-1], h[-1] - max(o[-1], c[-1]), [], 0
    if c[-2] < o[-2] and c[-1] > o[-1] and c[-1] >= o[-2] and o[-1] <= c[-2]:
        pats.append("bullish engulfing"); s += 2
    if c[-2] > o[-2] and c[-1] < o[-1] and c[-1] <= o[-2] and o[-1] >= c[-2]:
        pats.append("bearish engulfing"); s -= 2
    if b > 0 and lw >= 2 * b and uw <= 0.5 * b:
        pats.append("hammer"); s += 1
    if b > 0 and uw >= 2 * b and lw <= 0.5 * b:
        pats.append("shooting star"); s -= 1
    if b <= 0.1 * max(h[-1] - l[-1], 1e-12):
        pats.append("doji")
    b2 = abs(c[-3] - o[-3])
    if c[-3] < o[-3] and abs(c[-2] - o[-2]) <= 0.3 * b2 and c[-1] > o[-1] and c[-1] > (o[-3] + c[-3]) / 2:
        pats.append("morning star"); s += 2
    if c[-3] > o[-3] and abs(c[-2] - o[-2]) <= 0.3 * b2 and c[-1] < o[-1] and c[-1] < (o[-3] + c[-3]) / 2:
        pats.append("evening star"); s -= 2
    return {"patterns": pats, "bias": 1 if s > 0 else -1 if s < 0 else 0}


def feed_agent(df, live, kind):
    notes, age = [], (TODAY - df.index[-1]).days
    if age > (2 if kind == "crypto" else 4):
        notes.append(f"last candle is {age} days old")
    if abs(live - df.Close.iloc[-1]) > 3 * df.atr.iloc[-1]:
        notes.append("live price is far from the last close")
    if kind == "crypto" and (df.index[-30:].to_series().diff().dropna() > pd.Timedelta(days=1)).any():
        notes.append("missing days in the data")
    vol = df.Volume.tail(21)
    if kind != "forex" and vol.iloc[:-1].mean() > 0 and vol.iloc[-1] < 0.3 * vol.iloc[:-1].mean():
        notes.append("thin volume")
    return {"ok": not notes, "notes": notes or ["live and liquid"], "live": float(live)}


def new_state():
    return {"bal": START_BAL, "streak": 0, "pos": {}, "last": {}, "decided": {}, "gate": {}, "trades": [], "equity": [], "log": [], "status": {}}


def log(st, msg):
    st["log"] = ([{"t": NOW.strftime("%d %b %H:%M"), "m": msg}] + st["log"])[:50]


def manage(st, name, df, kind):  # exits for any open position on candles we have not processed yet
    last = pd.Timestamp(st["last"][name]) if name in st["last"] else None
    for ts, r in df.iterrows():
        if last is not None and ts <= last:
            continue
        p = st["pos"].get(name)
        if p:
            sl = r.Low <= p["stop"] if p["dir"] > 0 else r.High >= p["stop"]
            tp = r.High >= p["tp"] if p["dir"] > 0 else r.Low <= p["tp"]
            if sl or tp:  # if both in one day, assume the stop hit first
                R = (-1.0 if sl else RR) - 2 * COST[kind] * p["entry"] / p["dist"]
                pnl = p["risk"] * R
                st["bal"] += pnl
                st["streak"] = st["streak"] + 1 if R < 0 else 0
                st["trades"].append({"d": str(ts.date()), "asset": name, "side": "long" if p["dir"] > 0 else "short", "entry": round(p["entry"], 4),
                                     "R": round(R, 2), "pnl": round(pnl, 2), "bal": round(st["bal"], 2), "why": p["why"]})
                log(st, f"{name}: closed {'long' if p['dir'] > 0 else 'short'} at the {'stop' if sl else 'target'} ({R:+.2f}R)")
                del st["pos"][name]
    st["last"][name] = str(df.index[-1].date())


# ---------------- EXPERIMENTAL DAY-TRADING LANE (paper only, separate account) ----------------
# Hourly breakout of the previous 24-hour range, only when volatility is rising and the 4H trend agrees. 2 x ATR trailing stop, no fixed
# target, and every trade is closed by the end of the UTC day. In testing this rule worked only when round-trip fees were ~0.1% or lower.
DAY_ASSETS = ["ETH", "BTC", "SOL", "ADA"]
DAY_RISK, DAY_FEE_RT, DAY_MAX_OPEN, DAY_DD_STOP, DAY_LOSS_R = 0.005, 0.002, 2, 0.05, 3.0  # -3R in a day = -1.5%, pause at -5% drawdown
NOW_H = NOW.tz_localize(None).floor("h")


def fetch_h(name):
    sym = ASSETS[name][1]
    end, left, rows = NOW.floor("h"), 1200, []
    while left > 0:
        n = min(300, left)
        start = end - pd.Timedelta(hours=n)
        rows += get(CB.format(sym) + "/candles", params={"granularity": 3600, "start": start.isoformat(), "end": end.isoformat()}).json()
        end, left = start, left - n
    df = pd.DataFrame(rows, columns=["t", "Low", "High", "Open", "Close", "Volume"])
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t"), unit="s"))
    df = df[~df.index.duplicated()].sort_index()
    live = float(get(CB.format(sym) + "/ticker").json()["price"])
    c = df.Close
    tr = pd.concat([df.High - df.Low, (df.High - c.shift()).abs(), (df.Low - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["expand"] = df.atr > df.atr.rolling(50).mean()
    df["hh"], df["ll"] = df.High.rolling(24).max().shift(), df.Low.rolling(24).min().shift()
    h4 = df.Close.resample("4h").last().dropna()
    t4 = pd.DataFrame({"e20": h4.ewm(span=20, adjust=False).mean(), "e50": h4.ewm(span=50, adjust=False).mean()}).shift(1)
    df = df.join(t4.reindex(df.index, method="ffill")).dropna()
    df["up"], df["dn"] = (df.Close > df.e50) & (df.e20 > df.e50), (df.Close < df.e50) & (df.e20 < df.e50)
    df = df[df.index < NOW_H]
    if len(df) < 100:
        raise ValueError("not enough hourly candles")
    return {"df": df, "live": live}


def day_close(d, name, p, px, ts, how):
    g = (px - p["entry"]) * p["dir"] / p["dist"]
    k = p["entry"] / p["dist"]
    net = g - DAY_FEE_RT * k
    pnl = p["risk"] * net
    d["bal"] += pnl
    d["peak"] = max(d["peak"], d["bal"])
    d["dl"][str(ts.date())] = d["dl"].get(str(ts.date()), 0) + net
    d["trades"].append({"d": str(ts)[:16], "asset": name, "side": "long" if p["dir"] > 0 else "short", "entry": round(p["entry"], 4), "g": round(g, 2),
                        "k": round(k, 2), "R": round(net, 2), "pnl": round(pnl, 2), "bal": round(d["bal"], 2), "how": how, "why": p["why"]})
    d["log"] = ([{"t": NOW.strftime("%d %b %H:%M"), "m": f"{name}: closed {'long' if p['dir'] > 0 else 'short'} ({how}), {net:+.2f}R after fees"}] + d["log"])[:40]
    del d["pos"][name]
    if (d["peak"] - d["bal"]) / d["peak"] >= DAY_DD_STOP and not d["paused"]:
        d["paused"] = True
        d["log"].insert(0, {"t": NOW.strftime("%d %b %H:%M"), "m": "Day lane paused itself after a 5% paper drawdown. No new day trades until reviewed."})


def day_lane(st, shared):
    d = st.setdefault("day", {})
    for k, v in {"bal": START_BAL, "peak": START_BAL, "pos": {}, "last": {}, "decided": {}, "trades": [], "equity": [], "paused": False,
                 "dl": {}, "board": {}, "log": []}.items():
        d.setdefault(k, v)

    def job(n):
        try:
            return n, fetch_h(n), None
        except Exception as e:
            return n, None, str(e)[:80]

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(job, DAY_ASSETS))
    d["board"] = {}
    for n, res, err in results:
        if err:
            d["board"][n] = {"decision": f"Hourly data unavailable ({err}). Standing by."}
            continue
        df = res["df"]
        last = pd.Timestamp(d["last"][n]) if n in d["last"] else None
        for ts, r in df.iterrows():  # manage the open trade on candles not yet processed
            p = d["pos"].get(n)
            if (last is not None and ts <= last) or not p:
                continue
            hit = r.Low <= p["stop"] if p["dir"] > 0 else r.High >= p["stop"]
            px = min(p["stop"], r.Open) if p["dir"] > 0 else max(p["stop"], r.Open)
            if hit or ts.hour == 23:  # stop hit, or the day ends and day trades are closed
                day_close(d, n, p, px if hit else r.Close, ts, "trailing stop" if hit else "end of day")
            elif p["dir"] > 0:
                p["ext"] = max(p["ext"], r.High)
                p["stop"] = max(p["stop"], p["ext"] - 2 * r.atr)
            else:
                p["ext"] = min(p["ext"], r.Low)
                p["stop"] = min(p["stop"], p["ext"] + 2 * r.atr)
        d["last"][n] = str(df.index[-1])
        r, ts = df.iloc[-1], df.index[-1]
        sig = 1 if (r.Close > r.hh and r.expand and r.up) else -1 if (r.Close < r.ll and r.expand and r.dn) else 0
        trend = "up" if r.up else "down" if r.dn else "flat"
        up_lvl, dn_lvl = float(df.High.tail(24).max()), float(df.Low.tail(24).min())
        b = {"price": res["live"], "trend": trend, "vol_up": bool(r.expand), "up_level": up_lvl, "down_level": dn_lvl}
        if n in d["pos"]:
            p = d["pos"][n]
            b["decision"] = f"In a {'long' if p['dir'] > 0 else 'short'} day trade. Trailing stop {p['stop']:.5g}. Closes by 23:59 UTC."
        elif sig and d["decided"].get(n) != str(ts):
            d["decided"][n] = str(ts)
            nw, cd, hold = news_agent(n, "crypto", shared, None), candle_agent(df), []
            if d["paused"]:
                hold.append("day lane is paused after a 5% paper drawdown")
            if len(d["pos"]) >= DAY_MAX_OPEN:
                hold.append("two day trades already open")
            if d["dl"].get(str(ts.date()), 0) <= -DAY_LOSS_R:
                hold.append("daily loss limit (-1.5%) reached")
            if ts.hour >= 21:
                hold.append("too late in the day for a day trade")
            if not nw["ok"]:
                hold.append("news feed unreachable")
            elif nw["veto"]:
                hold.append("negative news")
            if cd["bias"] == -sig:
                hold.append("candlestick pattern points the other way")
            if abs(res["live"] - r.Close) > 3 * r.atr:
                hold.append("live price is far from the last close")
            if hold:
                b["decision"] = "Setup found, held back: " + "; ".join(hold) + "."
            else:
                dist = 2 * r.atr
                d["pos"][n] = {"dir": sig, "entry": float(r.Close), "dist": float(dist), "stop": float(r.Close - sig * dist), "ext": float(r.Close),
                               "risk": d["bal"] * DAY_RISK, "opened": str(ts),
                               "why": "24h range break + rising volatility + 4H trend + news clear"}
                b["decision"] = "All agents agree. Paper day trade opened."
                d["log"] = ([{"t": NOW.strftime("%d %b %H:%M"), "m": f"{n}: OPENED paper day {'long' if sig > 0 else 'short'} at {r.Close:.5g}"}] + d["log"])[:40]
        else:
            need = f"above {up_lvl:.5g}" if trend == "up" else f"below {dn_lvl:.5g}" if trend == "down" else "(4H trend is flat, so no trade)"
            b["decision"] = f"Watching. Needs a 1H close {need} with volatility rising ({'yes' if r.expand else 'not yet'})."
        d["board"][n] = b
    if not d["equity"] or d["equity"][-1]["d"] != str(NOW_H)[:13]:
        d["equity"].append({"d": str(NOW_H)[:13], "b": round(d["bal"], 2)})
        d["equity"] = d["equity"][-400:]
    d["trades"] = d["trades"][-300:]
    d["dl"] = {k: v for k, v in d["dl"].items() if k >= str((NOW_H - pd.Timedelta(days=5)).date())}


def main():
    st = json.load(open(DATA)) if os.path.exists(DATA) else new_state()
    need = {n: (n not in st["gate"] or (TODAY - pd.Timestamp(st["gate"][n].get("checked", "2000-01-01"))).days >= 7) for n in ASSETS}
    shared = None
    if any(k == "crypto" for k, _ in ASSETS.values()):
        feeds = [rss(u) for u in CRYPTO_FEEDS]
        shared = [i for f in feeds if f for i in f] if any(f is not None for f in feeds) else None

    def job(n):
        try:
            return n, fetch(n, need[n]), None
        except Exception as e:
            return n, None, str(e)[:80]

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(job, ASSETS))
        own = dict(zip(ASSETS, ex.map(lambda n: rss("https://feeds.finance.yahoo.com/rss/2.0/headline",
                                                    {"s": ASSETS[n][1], "region": "US", "lang": "en-US"}) if ASSETS[n][0] != "crypto" else [], ASSETS)))
    board, ready = {}, {}
    for n, res, err in results:
        kind = ASSETS[n][0]
        if err:
            board[n] = {"kind": kind, "error": err, "decision": f"Data unavailable this hour ({err}). Standing by."}
            continue
        if res["long"]:
            st["gate"][n] = history_check(res["df"], kind)
        manage(st, n, res["df"], kind)
        ready[n] = res
    cand = []
    for n, res in ready.items():
        kind, df = ASSETS[n][0], res["df"]
        m, nw, cd, fd = market_agent(df), news_agent(n, kind, shared, own[n]), candle_agent(df), feed_agent(df, res["live"], kind)
        g = st["gate"].get(n, {"ok": False, "n": 0, "pf": None})
        board[n] = {"kind": kind, "price": res["live"], "market": m, "news": nw, "candle": cd, "feed": fd, "gate": g}
        if n in st["pos"]:
            p = st["pos"][n]
            board[n]["decision"] = f"In a {'long' if p['dir'] > 0 else 'short'} trade. Stop {p['stop']:.4g}, target {p['tp']:.4g}."
        elif m["signal"] and st["decided"].get(n) != m["candle"]:
            cand.append((g.get("pf") or 0, n))
        elif m["signal"]:
 
