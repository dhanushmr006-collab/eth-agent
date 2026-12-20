# Autonomous ETH paper agent. Runs hourly on GitHub Actions and writes docs/data/state.json for the dashboard.
# Entries come only from the tested daily 20-day breakout rule. News can only VETO a trade (never create one).
import json, os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests

MODE = "paper"  # paper only. Real-money execution is a separate, later step.
RISK, RR, AM, N, SIDE = 0.005, 2.0, 2.5, 20, 0.0015  # risk 0.5% -> target 1%, 0.15% cost per side
DATA = "docs/data/state.json"
BASE = "https://api.exchange.coinbase.com/products/ETH-USD"
HAZARD = ["hack", "exploit", "ban ", "lawsuit", "sues", "sec charges", "crash", "liquidat", "delist", "bankrupt", "insolven", "outage", "stolen", "rug pull"]
FEEDS = ["https://www.coindesk.com/arc/outboundfeeds/rss/", "https://cointelegraph.com/rss"]
now = pd.Timestamp.now(tz="UTC")


def get(url, **kw):
    r = requests.get(url, headers={"User-Agent": "paper-agent"}, timeout=20, **kw)
    r.raise_for_status()
    return r


def candles(days=600):
    end, left, rows = now.floor("D"), days, []
    while left > 0:
        n = min(300, left)
        start = end - pd.Timedelta(days=n)
        rows += get(BASE + "/candles", params={"granularity": 86400, "start": start.isoformat(), "end": end.isoformat()}).json()
        end, left = start, left - n
    df = pd.DataFrame(rows, columns=["t", "Low", "High", "Open", "Close", "Vol"])
    df.index = pd.to_datetime(df.pop("t"), unit="s", utc=True)
    df = df[~df.index.duplicated()].sort_index()[["Open", "High", "Low", "Close"]]
    c = df.Close
    df["e200"] = c.ewm(span=200, adjust=False).mean()
    tr = pd.concat([df.High - df.Low, (df.High - c.shift()).abs(), (df.Low - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["hh"], df["ll"] = df.High.rolling(N).max().shift(), df.Low.rolling(N).min().shift()
    return df.dropna()


def news():
    items, ok = [], False
    for u in FEEDS:
        try:
            for it in ET.fromstring(get(u).content).iter("item"):
                t = pd.to_datetime(it.findtext("pubDate"), utc=True, errors="coerce")
                title = (it.findtext("title") or "").strip()
                if pd.notna(t) and now - t < pd.Timedelta(hours=24) and title:
                    items.append({"t": t.strftime("%H:%M"), "title": title[:110], "hazard": any(h in title.lower() for h in HAZARD), "ts": t})
            ok = True
        except Exception:
            pass
    items.sort(key=lambda x: x["ts"], reverse=True)
    for i in items:
        del i["ts"]
    return items[:12], ok, sum(i["hazard"] for i in items)


def log(s, msg):
    s["log"] = ([{"t": now.strftime("%d %b %H:%M"), "m": msg}] + s["log"])[:40]


s = json.load(open(DATA)) if os.path.exists(DATA) else {"bal": 10000.0, "pos": None, "last": None, "decided": None,
                                                         "streak": 0, "trades": [], "equity": [], "log": []}
df = candles()
df = df[df.index < now.floor("D")]
items, news_ok, hazards = news()
veto = hazards >= 3
try:
    price = float(get(BASE + "/ticker").json()["price"])
except Exception:
    price = float(df.Close.iloc[-1])
try:
    fng = get("https://api.alternative.me/fng/").json()["data"][0]
    fng = {"value": int(fng["value"]), "label": fng["value_classification"]}
except Exception:
    fng = None

last = pd.Timestamp(s["last"]) if s["last"] else None
for i in range(len(df)):
    ts, r = df.index[i], df.iloc[i]
    if last is not None and ts <= last:
        continue
    p = s["pos"]
    if p:
        sl = r.Low <= p["sl"] if p["dir"] > 0 else r.High >= p["sl"]
        tp = r.High >= p["tp"] if p["dir"] > 0 else r.Low <= p["tp"]
        if sl or tp:  # if both in one day, assume the stop hit first
            R = (-1.0 if sl else RR) - 2 * SIDE * p["entry"] / p["dist"]
            pnl = p["risk"] * R
            s["bal"] += pnl
            s["streak"] = s["streak"] + 1 if R < 0 else 0
            s["trades"].append({"d": str(ts.date()), "side": "long" if p["dir"] > 0 else "short", "entry": round(p["entry"], 2),
                                "R": round(R, 2), "pnl": round(pnl, 2), "bal": round(s["bal"], 2), "why": p["why"]})
            log(s, f"Closed {'long' if p['dir'] > 0 else 'short'}: {'stop hit' if sl else 'target hit'}, {R:+.2f}R, balance {s['bal']:.2f}")
            s["pos"] = None
    elif i == len(df) - 1 and s["decided"] != str(ts):
        up = r.Close > r.hh and r.Close > r.e200
        dn = r.Close < r.ll and r.Close < r.e200
        d = 1 if up else -1 if dn else 0
        if not d:
            s["decided"] = str(ts)
            log(s, f"{ts.date()} candle closed: no breakout setup. Waiting.")
        elif not news_ok:
            log(s, "Setup found but no news feed reachable. Will retry next hour.")
        elif veto:
            s["decided"] = str(ts)
            log(s, f"Setup found but VETOED: {hazards} negative-news headlines in 24h.")
        else:
            s["decided"] = str(ts)
            dist, frac = AM * r.atr, (RISK / 2 if s["streak"] >= 3 else RISK)  # 3 losses in a row -> half risk
            s["pos"] = {"dir": d, "entry": float(r.Close), "dist": float(dist), "sl": float(r.Close - d * dist),
                        "tp": float(r.Close + d * RR * dist), "risk": s["bal"] * frac,
                        "why": f"20-day breakout + 200-day trend + news clear ({hazards} hazard headlines)", "opened": str(ts.date())}
            log(s, f"OPENED paper {'long' if d > 0 else 'short'} at {r.Close:.2f}, stop {s['pos']['sl']:.2f}, target {s['pos']['tp']:.2f}")
    s["last"] = str(ts)

r = df.iloc[-1]
if not s["equity"] or s["equity"][-1]["d"] != str(df.index[-1].date()):
    s["equity"].append({"d": str(df.index[-1].date()), "b": round(s["bal"], 2)})
s["status"] = {"updated": now.isoformat(), "mode": MODE, "price": price, "candle": str(df.index[-1].date()),
               "e200": round(float(r.e200), 2), "hh": round(float(df.High.tail(N).max()), 2), "ll": round(float(df.Low.tail(N).min()), 2),
               "trend": "up" if price > r.e200 else "down", "news": items, "news_ok": news_ok, "hazards": hazards, "veto": veto, "fng": fng}
os.makedirs("docs/data", exist_ok=True)
json.dump(s, open(DATA, "w"), indent=1)
print("ok", now.isoformat(), "price", price, "balance", round(s["bal"], 2), "open:", bool(s["pos"]))
