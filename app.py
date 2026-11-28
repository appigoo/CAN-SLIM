# CAN SLIM 美股飆股自動選股器
# 安裝: pip install streamlit yfinance pandas numpy requests lxml
# 執行: streamlit run canslim_app.py
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="CAN SLIM 飆股選股器", layout="wide")
st.title("📈 CAN SLIM 美股飆股選股器")

FALLBACK = ["NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "NFLX", "AMD",
            "CRM", "UBER", "PLTR", "ANET", "PANW", "NOW", "LLY", "COST", "ISRG", "SHOP"]


# ---------------- 資料層 ----------------
@st.cache_data(ttl=86400)
def get_sp500():
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).text
        df = pd.read_html(io.StringIO(html))[0]
        return df["Symbol"].str.replace(".", "-", regex=False).tolist()
    except Exception:
        return FALLBACK


@st.cache_data(ttl=3600, show_spinner=False)
def get_prices(tickers: tuple):
    raw = yf.download(list(tickers), period="2y", auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            df = raw[t][["Close", "Volume"]].dropna()
            if len(df) >= 260:
                out[t] = df
        except Exception:
            pass
    return out


@st.cache_data(ttl=3600)
def market_status():
    c = yf.Ticker("SPY").history(period="1y")["Close"]
    ma50, ma200, p = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1], c.iloc[-1]
    if p > ma50 > ma200:
        return "多頭", p, ma50, ma200
    if p < ma50 and p < ma200:
        return "空頭", p, ma50, ma200
    return "整理", p, ma50, ma200


def tech(df):
    c, v = df["Close"], df["Volume"]
    r = lambda n: c.iloc[-1] / c.iloc[-n] - 1
    return dict(
        價格=c.iloc[-1],
        rs_raw=0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252),
        距52週高=c.iloc[-1] / c.iloc[-252:].max() - 1,
        MA50=c.rolling(50).mean().iloc[-1],
        MA200=c.rolling(200).mean().iloc[-1],
        量比=v.iloc[-1] / v.iloc[-51:-1].mean(),
        突破價=c.iloc[-51:-1].max(),
    )


def _eps(df):
    for k in ("Diluted EPS", "Basic EPS"):
        if df is not None and k in df.index:
            return df.loc[k].dropna().sort_index(ascending=False)
    return None


@st.cache_data(ttl=21600, show_spinner=False)
def fundamentals(t):
    try:
        tk = yf.Ticker(t)
        info = tk.info
        cg = ag = None
        q = _eps(tk.quarterly_income_stmt)
        if q is not None and len(q) >= 5 and q.iloc[4] > 0:
            cg = q.iloc[0] / q.iloc[4] - 1
        elif info.get("earningsQuarterlyGrowth") is not None:
            cg = info["earningsQuarterlyGrowth"]
        a = _eps(tk.income_stmt)
        if a is not None and len(a) >= 3:
            n = min(3, len(a) - 1)
            if a.iloc[n] > 0 and a.iloc[0] > 0:
                ag = (a.iloc[0] / a.iloc[n]) ** (1 / n) - 1
        return dict(代號=t, 名稱=info.get("shortName", ""), 產業=info.get("sector", ""),
                    C_季EPS成長=cg, A_年EPS年化成長=ag, ROE=info.get("returnOnEquity"),
                    法人持股=info.get("heldPercentInstitutions"),
                    流通股_百萬=(info.get("floatShares") or np.nan) / 1e6)
    except Exception:
        return dict(代號=t)


# ---------------- 側邊欄參數 ----------------
with st.sidebar:
    st.header("⚙️ 參數")
    src = st.radio("股票池", ["S&P 500", "自訂代號"])
    custom = st.text_area("自訂代號(逗號分隔)", "NVDA,PLTR,AVGO,ANET,TSLA") if src == "自訂代號" else ""
    top_n = st.slider("RS 前 N 名進入財報檢查", 20, 200, 80, 10)
    st.subheader("門檻")
    th_c = st.slider("C 當季EPS成長 ≥ %", 10, 100, 25) / 100
    th_a = st.slider("A 年EPS年化成長 ≥ %", 10, 60, 25) / 100
    th_roe = st.slider("A ROE ≥ %", 5, 40, 17) / 100
    th_n = st.slider("N 距52週高點 ≤ %", 3, 30, 15) / 100
    th_vol = st.slider("S 量比 ≥ (今日量/50日均量)", 1.0, 3.0, 1.4, 0.1)
    th_float = st.slider("S 流通股 ≤ (百萬股)", 100, 5000, 2000, 100)
    th_rs = st.slider("L RS 評分 ≥", 50, 99, 80)
    th_inst = st.slider("I 法人持股 ≥ %", 10, 90, 30) / 100
    min_score = st.slider("最低通過項目 (滿分6)", 3, 6, 5)

# ---------------- M:市場方向 ----------------
state, p, m50, m200 = market_status()
icon = {"多頭": "🟢", "整理": "🟡", "空頭": "🔴"}[state]
st.subheader(f"M 市場方向:{icon} {state}")
st.caption(f"SPY {p:.2f} | 50MA {m50:.2f} | 200MA {m200:.2f}")
if state != "多頭":
    st.warning("大盤非多頭:CAN SLIM 原則是 75% 個股隨大盤走,建議降低倉位、只觀察不追價。")

# ---------------- 執行選股 ----------------
if st.button("🚀 開始選股", type="primary"):
    tickers = get_sp500() if src == "S&P 500" else [x.strip().upper() for x in custom.split(",") if x.strip()]
    with st.spinner(f"下載 {len(tickers)} 檔價格資料..."):
        prices = get_prices(tuple(tickers))
    rows = {t: tech(df) for t, df in prices.items()}
    tdf = pd.DataFrame(rows).T
    tdf["RS"] = (tdf["rs_raw"].astype(float).rank(pct=True) * 99).round(0)
    # 預篩:趨勢向上、RS 高
    pre = tdf[(tdf["價格"] > tdf["MA200"]) & (tdf["距52週高"] > -0.30)].sort_values("RS", ascending=False).head(top_n)

    prog = st.progress(0.0, text="抓取財報資料...")
    funds = []
    with ThreadPoolExecutor(8) as ex:
        for i, f in enumerate(ex.map(fundamentals, pre.index)):
            funds.append(f)
            prog.progress((i + 1) / len(pre), text=f"財報 {i + 1}/{len(pre)}")
    prog.empty()

    df = pd.DataFrame(funds).set_index("代號").join(pre)
    df["C"] = df["C_季EPS成長"] >= th_c
    df["A"] = (df["A_年EPS年化成長"] >= th_a) & (df["ROE"] >= th_roe)
    df["N"] = (df["距52週高"] >= -th_n) & (df["價格"] > df["MA50"])
    df["S"] = (df["量比"] >= th_vol) & (df["流通股_百萬"] <= th_float)
    df["L"] = df["RS"] >= th_rs
    df["I"] = df["法人持股"] >= th_inst
    df["得分"] = df[["C", "A", "N", "S", "L", "I"]].sum(axis=1)
    df["停損價(-8%)"] = df["突破價"] * 0.92
    st.session_state["res"] = df
    st.session_state["prices"] = prices

if "res" in st.session_state:
    df = st.session_state["res"]
    picks = df[df["得分"] >= min_score].sort_values(["得分", "RS"], ascending=False)

    def verdict(s):
        if state == "空頭":
            return "⛔ 觀望"
        return "🔥 強力買進" if (s >= 6 and state == "多頭") else ("✅ 買進觀察" if state == "多頭" else "👀 等大盤轉強")

    picks = picks.assign(建議=picks["得分"].map(verdict))
    st.subheader(f"🎯 入選 {len(picks)} 檔(得分 ≥ {min_score})")
    cols = ["名稱", "產業", "建議", "得分", "C", "A", "N", "S", "L", "I", "RS", "價格", "突破價", "停損價(-8%)",
            "C_季EPS成長", "A_年EPS年化成長", "ROE", "法人持股", "量比", "距52週高"]
    fmt = {c: "{:.1%}" for c in ["C_季EPS成長", "A_年EPS年化成長", "ROE", "法人持股", "距52週高"]}
    fmt.update({c: "{:.2f}" for c in ["價格", "突破價", "停損價(-8%)", "量比"]})
    if picks.empty:
        st.info("沒有符合條件的股票,可降低門檻或擴大 RS 前 N 名。")
    else:
        st.dataframe(picks[cols].style.format(fmt, na_rep="-"), use_container_width=True)
        st.download_button("下載 CSV", picks[cols].to_csv().encode("utf-8-sig"), "canslim_picks.csv")
        sel = st.selectbox("查看走勢", picks.index)
        d = st.session_state["prices"][sel]["Close"].iloc[-252:].to_frame("收盤")
        full = st.session_state["prices"][sel]["Close"]
        d["50MA"] = full.rolling(50).mean().iloc[-252:]
        d["200MA"] = full.rolling(200).mean().iloc[-252:]
        st.line_chart(d)
        st.caption("買點 = 突破近50日高點且量比放大;停損 = 買點下方 8%。")

    with st.expander("全部檢查結果"):
        st.dataframe(df[[c for c in cols if c in df.columns]], use_container_width=True)

st.divider()
st.caption("僅供研究參考,非投資建議。財報資料來自 yfinance,可能有缺漏。")
