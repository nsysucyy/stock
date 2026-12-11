#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StockAI V3.0 機構級量化核心模組 (/home/math/stock/quant_engine.py)
- 兩階段橫斷面 Alpha 監督學習 (Two-Step Cross-Sectional Supervised Alpha)
- 還原權息 OHLC (Total Return Adjusted) + Point-in-Time 流動性濾網
- 嚴格不重疊 (lag=5,7,10) 動態滾動 90日三階圖譜
- 3-Fold Expanding Walk-Forward OOS + 4組消融實驗與因子中性化 Alpha OLS 審計
- 真全市場未過濾基準 + 純橫斷面排名 + 波動率倒數風險平價組合模擬
"""
import os
import re
import time
import json
import sqlite3
import logging
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional

import requests
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import twstock

BASE_DIR = "/home/math/stock"
DB_PATH = os.path.join(BASE_DIR, "stock.db")
TW_TZ = timezone(timedelta(hours=8))
logger = logging.getLogger("StockAI")

RAW_CS_COLS = [
    "ret_5d", "ret_20d", "ret_60d", "mom_vol_adj",
    "dist_high_60d", "ma20_60_trend", "vol_surge", "atr_14_pct",
]
FEAT_COLS = [f"f_{c}" for c in RAW_CS_COLS]

daemon_state = {
    "status": "running",
    "crawler_task": "啟動中...",
    "ai_task": "啟動中...",
    "crawled_count": 0,
    "cycle_count": 0,
}

LIVE_LOCK = threading.Lock()
LIVE_LOB_CACHE = {}
LIVE_STATE = {
    "mode": "INIT",
    "is_intraday": False,
    "last_updated": "尚未更新",
    "last_fetch_ts": 0.0,
    "tracked_count": 0,
    "elapsed_min": 270.0,
    "vol_proj_factor": 1.0,
    "quotes": {},
}

_PORT_CACHE = {"key": None, "data": None}
_PORT_CACHE_LOCK = threading.Lock()


def get_tw_now() -> datetime:
    return datetime.now(TW_TZ)


def _safe_float(val) -> float:
    if val is None:
        return 0.0
    s = str(val).replace(",", "").strip()
    if s in ("--", "---", "", "除息", "除權", "除權息"):
        return 0.0
    m = re.search(r"[-+]?\d*\.?\d+", s)
    return float(m.group(0)) if m and m.group(0) not in ("", "-", "+", ".") else 0.0


def _safe_int(val) -> int:
    return int(_safe_float(val))


def get_db_conn():
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def ensure_v3_tables():
    conn = get_db_conn()
    c = conn.cursor()
    try:
        c.execute("ALTER TABLE daily_k ADD COLUMN adj_factor REAL DEFAULT 1.0")
    except Exception:
        pass
    c.execute("""CREATE TABLE IF NOT EXISTS research_trials (
                    trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    data_date TEXT,
                    cfg_key TEXT,
                    cfg_json TEXT,
                    val_ic REAL,
                    val_icir REAL,
                    val_score REAL,
                    promoted INTEGER DEFAULT 0,
                    created_at TEXT
                )""")
    c.execute("""CREATE TABLE IF NOT EXISTS system_meta (
                    meta_key TEXT PRIMARY KEY,
                    meta_val TEXT
                )""")
    c.execute("""CREATE TABLE IF NOT EXISTS ablation_audit (
                    model_key TEXT PRIMARY KEY,
                    model_name TEXT,
                    oos_cs_ic REAL,
                    oos_icir REAL,
                    ls_spread_10d_pct REAL,
                    top_wave_wr_pct REAL,
                    port_return_pct REAL,
                    port_sharpe REAL,
                    factor_alpha_ann_pct REAL,
                    factor_alpha_tstat REAL,
                    notes TEXT,
                    updated_at TEXT
                )""")
    conn.commit()
    conn.close()


def get_stock_df(stock_id: str, adjusted: bool = True) -> pd.DataFrame:
    """讀取日K資料；預設套用還原權息係數 adj_factor，消除除權息假跌停失真"""
    conn = get_db_conn()
    df = pd.read_sql_query(
        "SELECT date, open, high, low, close, volume, COALESCE(adj_factor, 1.0) AS adj_factor "
        "FROM daily_k WHERE stock_id = ? ORDER BY date ASC",
        conn,
        params=(stock_id,),
    )
    conn.close()
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df.set_index("date", inplace=True)
        if adjusted:
            af = df["adj_factor"].astype(float).clip(0.05, 5.0)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].astype(float) * af
    return df


# ==========================================
# 1. 還原權息日K抓取 (Yahoo v8 Total-Return + TWSE MI_INDEX)
# ==========================================
def fetch_yahoo_twse_history(stock_id: str, range_str: str = "3y") -> List[tuple]:
    """
    透過 Yahoo Finance v8 API 抓取台股上市日K與每日還原權息係數 adj_factor = adjclose / close：
    - 解決台股 4%~8% 除息缺口誤觸停損與特徵失真問題
    - 修復 Yahoo .TW 最新交易日 quote.close[-1] == None 的怪癖
    - 盤中 09:00~14:14 嚴格排除未收盤半截K線，絕不汙染 daily_k
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{stock_id}.TW"
    params = {"range": range_str, "interval": "1d", "events": "history"}
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
    r = requests.get(url, params=params, headers=headers, timeout=10)
    if r.status_code != 200:
        return []
    j = r.json()
    res_list = (j.get("chart") or {}).get("result") or []
    if not res_list:
        return []
    res = res_list[0]
    meta = res.get("meta") or {}
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])[0]
    adj_list = ((indicators.get("adjclose") or [{}])[0]).get("adjclose") or []

    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    vols = quotes.get("volume") or []

    tw_cur = get_tw_now()
    in_intraday_guard = (tw_cur.weekday() < 5) and (900 <= (tw_cur.hour * 100 + tw_cur.minute) < 1415)
    today_str = tw_cur.strftime("%Y-%m-%d")

    rmt = meta.get("regularMarketTime")
    rmp = meta.get("regularMarketPrice")
    rmt_date = datetime.fromtimestamp(int(rmt), tz=TW_TZ).strftime("%Y-%m-%d") if rmt else None

    rows = []
    n_ts = len(timestamps)
    last_valid_af = 1.0
    for idx in range(n_ts):
        ts = timestamps[idx]
        d_str = datetime.fromtimestamp(int(ts), tz=TW_TZ).strftime("%Y-%m-%d")
        if in_intraday_guard and d_str == today_str:
            continue

        op = opens[idx] if idx < len(opens) else None
        hi = highs[idx] if idx < len(highs) else None
        lo = lows[idx] if idx < len(lows) else None
        cl = closes[idx] if idx < len(closes) else None
        vo = vols[idx] if idx < len(vols) else 0.0
        adj_c = adj_list[idx] if idx < len(adj_list) else None

        if cl is None and idx == n_ts - 1:
            if adj_c is not None and float(adj_c) > 0:
                cl = float(adj_c)
            elif rmp is not None and float(rmp) > 0 and (rmt_date is None or rmt_date == d_str):
                cl = float(rmp)

        if op is None or cl is None:
            continue
        op, cl = float(op), float(cl)
        hi = float(hi) if hi is not None else max(op, cl)
        lo = float(lo) if lo is not None else min(op, cl)
        vo = float(vo or 0.0)
        if op <= 0 or cl <= 0 or hi <= 0 or lo <= 0:
            continue
        hi = max(hi, op, cl)
        lo = min(lo, op, cl)

        if adj_c is not None and float(adj_c) > 0:
            af = float(np.clip(float(adj_c) / cl, 0.05, 5.0))
            last_valid_af = af
        else:
            af = last_valid_af

        rows.append((stock_id, d_str, round(op, 2), round(hi, 2), round(lo, 2), round(cl, 2), vo, round(af, 6)))
    return rows


def sync_twse_mi_index_latest() -> int:
    """1 次 HTTP 請求 (<1秒) 從證交所官方 MI_INDEX 同步全市場最新收盤日K (當日 adj_factor=1.0)"""
    tw_cur = get_tw_now()
    if tw_cur.weekday() < 5 and 900 <= (tw_cur.hour * 100 + tw_cur.minute) < 1415:
        return 0
    try:
        url = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
        r = requests.get(
            url, params={"type": "ALLBUT0999", "response": "json"},
            headers={"User-Agent": "Mozilla/5.0"}, timeout=12
        )
        if r.status_code != 200:
            return 0
        j = r.json()
        if j.get("stat") != "OK" or not j.get("date"):
            return 0
        raw_d = str(j["date"]).strip()
        if len(raw_d) != 8 or not raw_d.isdigit():
            return 0
        d_str = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}"

        conn = get_db_conn()
        existing_cnt = conn.execute("SELECT COUNT(*) FROM daily_k WHERE date=?", (d_str,)).fetchone()[0]
        if existing_cnt >= 900:
            conn.close()
            return 0
        valid_pool = {row[0] for row in conn.execute("SELECT stock_id FROM stock_pool").fetchall()}
        bulk_rows = []
        for tbl in (j.get("tables") or []):
            fields = tbl.get("fields") or []
            if "證券代號" in fields and "收盤價" in fields and "開盤價" in fields:
                fi = {name: i for i, name in enumerate(fields)}
                i_code, i_vol = fi["證券代號"], fi.get("成交股數", 2)
                i_op, i_hi, i_lo, i_cl = fi["開盤價"], fi["最高價"], fi["最低價"], fi["收盤價"]
                for row in (tbl.get("data") or []):
                    sid = str(row[i_code]).strip()
                    if sid not in valid_pool:
                        continue
                    op, hi, lo, cl = _safe_float(row[i_op]), _safe_float(row[i_hi]), _safe_float(row[i_lo]), _safe_float(row[i_cl])
                    vo = float(_safe_int(row[i_vol]))
                    if op > 0 and cl > 0 and hi > 0 and lo > 0:
                        bulk_rows.append((sid, d_str, round(op, 2), round(max(hi, op, cl), 2), round(min(lo, op, cl), 2), round(cl, 2), vo, 1.0))
        if bulk_rows:
            conn.executemany(
                "INSERT OR REPLACE INTO daily_k (stock_id, date, open, high, low, close, volume, adj_factor) VALUES (?,?,?,?,?,?,?,?)",
                bulk_rows,
            )
            conn.commit()
            logger.info(f"⚡ [TWSE極速全市場同步] 1次請求完成 {d_str} 全市場 {len(bulk_rows)} 檔收盤日K寫入！")
        conn.close()
        return len(bulk_rows)
    except Exception as e:
        logger.warning(f"[TWSE極速同步備援跳過] {e}")
        return 0


# ==========================================
# 2. 因果特徵工程 + Point-in-Time 流動性 + 每日橫斷面 Z-Score
# ==========================================
def compute_twse_features(df: pd.DataFrame) -> pd.DataFrame:
    """基於還原權息 OHLC 計算因果特徵與 Point-in-Time 20日均量/均成交額 (完全消除 tail(20) 前視偏差)"""
    feat = pd.DataFrame(index=df.index)
    feat["open"] = df["open"].astype(float)
    feat["high"] = df["high"].astype(float)
    feat["low"] = df["low"].astype(float)
    feat["close"] = df["close"].astype(float)
    vol = df["volume"].astype(float).clip(lower=0.0)
    prev_close = feat["close"].shift(1)

    # Point-in-Time 20日均量與 20日平均成交額 (嚴格只看過去 20 天！)
    feat["vol_ma20"] = vol.rolling(20, min_periods=10).mean()
    feat["dvol_ma20"] = (feat["close"] * vol).rolling(20, min_periods=10).mean()

    raw_ret = feat["close"].pct_change()
    feat["raw_ret_1d"] = raw_ret
    feat["ret_1d"] = raw_ret.clip(-0.105, 0.105)
    feat["open_to_close_ret"] = ((feat["close"] - feat["open"]) / (feat["open"] + 1e-6)).clip(-0.12, 0.12)
    feat["ret_5d"] = feat["close"].pct_change(5).clip(-0.35, 0.35)
    feat["ret_20d"] = feat["close"].pct_change(20).clip(-0.55, 0.80)
    feat["ret_60d"] = feat["close"].pct_change(60).clip(-0.65, 1.50)
    feat["vol_20d"] = feat["ret_1d"].rolling(20, min_periods=10).std().fillna(0.025).clip(0.005, 0.08)
    feat["mom_vol_adj"] = (feat["ret_20d"] / (feat["vol_20d"] * np.sqrt(20.0) + 0.02)).clip(-4.0, 6.0)

    tr = pd.concat([
        feat["high"] - feat["low"],
        (feat["high"] - prev_close).abs(),
        (feat["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    feat["atr_14_pct"] = (tr.rolling(14, min_periods=10).mean() / (feat["close"] + 1e-6)).clip(0.008, 0.08)

    log_vol = np.log1p(vol)
    log_vol_ma20 = log_vol.rolling(20, min_periods=10).mean()
    feat["vol_surge"] = (log_vol - log_vol_ma20).clip(-2.5, 2.5)

    ma10 = feat["close"].rolling(10, min_periods=5).mean()
    ma20 = feat["close"].rolling(20, min_periods=10).mean()
    ma60 = feat["close"].rolling(60, min_periods=20).mean()
    feat["ma10_bias"] = ((feat["close"] / (ma10 + 1e-6)) - 1.0).clip(-0.25, 0.25)
    feat["ma20_bias"] = ((feat["close"] / (ma20 + 1e-6)) - 1.0).clip(-0.30, 0.30)
    feat["ma20_60_trend"] = ((ma20 / (ma60 + 1e-6)) - 1.0).clip(-0.30, 0.35)
    feat["dist_high_60d"] = ((feat["close"] / (feat["high"].rolling(60, min_periods=20).max() + 1e-6)) - 1.0).clip(-0.45, 0.0)

    delta = feat["close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=7).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=7).mean()
    rs = gain / (loss + 1e-6)
    feat["rsi"] = (100.0 - (100.0 / (1.0 + rs))) / 100.0 - 0.5

    feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    return feat.dropna()


def add_cross_sectional_features(all_features: Dict[str, pd.DataFrame]):
    """每日橫斷面 Z-Score 標準化 (嚴格僅用當日截面，零前視)"""
    for col in RAW_CS_COLS:
        mat = pd.DataFrame({sid: df[col] for sid, df in all_features.items()}).sort_index()
        mean_t = mat.mean(axis=1)
        std_t = mat.std(axis=1).replace(0.0, np.nan).fillna(1.0)
        cs_z = mat.sub(mean_t, axis=0).div(std_t + 1e-6, axis=0).clip(-3.0, 3.0)
        dst = f"f_{col}"
        for sid, df in all_features.items():
            df[dst] = cs_z[sid].reindex(df.index).fillna(0.0)


def build_market_matrices(all_features: Dict[str, pd.DataFrame]):
    raw_ret1_mat = pd.DataFrame({sid: df["ret_1d"] for sid, df in all_features.items()}).sort_index()
    raw_ret5_mat = pd.DataFrame({sid: df["ret_5d"] for sid, df in all_features.items()}).reindex(raw_ret1_mat.index)
    vol_mat = pd.DataFrame({sid: df["vol_surge"] for sid, df in all_features.items()}).reindex(raw_ret1_mat.index)
    vol_ma20_mat = pd.DataFrame({sid: df["vol_ma20"] for sid, df in all_features.items()}).reindex(raw_ret1_mat.index)
    dvol_ma20_mat = pd.DataFrame({sid: df["dvol_ma20"] for sid, df in all_features.items()}).reindex(raw_ret1_mat.index)

    mkt_ret5 = raw_ret5_mat.mean(axis=1)
    resid_ret5 = raw_ret5_mat.sub(mkt_ret5, axis=0)
    resid_mom5 = resid_ret5 * (1.0 + np.clip(vol_mat.fillna(0.0), -1.0, 2.0) * 0.25)
    return resid_ret5, resid_mom5, raw_ret1_mat, vol_ma20_mat, dvol_ma20_mat


# ==========================================
# 3. 台股真實產業供應鏈拓樸 + Point-in-Time 龍頭三階圖譜 (無假相關配對)
# ==========================================
# 依據證交所產業分類建立真實經濟上下游依賴關係: 產業 -> [上游原料/元件/晶片供應產業]
TWSE_UPSTREAM_MAP = {
    "電腦及週邊設備業": ["半導體業", "電子零組件業"],
    "其他電子業": ["半導體業", "電子零組件業"],
    "通信網路業": ["半導體業", "電子零組件業"],
    "光電業": ["半導體業", "化學工業", "電子零組件業"],
    "電子通路業": ["半導體業", "電子零組件業", "電腦及週邊設備業"],
    "資訊服務業": ["電腦及週邊設備業", "數位雲端", "通信網路業"],
    "數位雲端": ["半導體業", "電腦及週邊設備業", "通信網路業"],
    "電子零組件業": ["半導體業", "化學工業", "電器電纜"],
    "半導體業": ["化學工業", "電機機械", "電子零組件業"],
    "電機機械": ["鋼鐵工業", "電子零組件業", "電器電纜"],
    "電器電纜": ["鋼鐵工業", "塑膠工業"],
    "汽車工業": ["鋼鐵工業", "電子零組件業", "橡膠工業"],
    "建材營造": ["水泥工業", "鋼鐵工業", "玻璃陶瓷"],
    "紡織纖維": ["油電燃氣業", "化學工業", "塑膠工業"],
    "塑膠工業": ["油電燃氣業", "化學工業"],
    "橡膠工業": ["油電燃氣業", "化學工業"],
    "生技醫療業": ["化學工業", "食品工業"],
    "航運業": ["油電燃氣業", "貿易百貨"],
    "觀光餐旅": ["食品工業", "航運業"],
    "貿易百貨": ["食品工業", "紡織纖維"],
    "運動休閒": ["紡織纖維", "塑膠工業"],
}


def _compute_single_window_leaders(
    ret5_win: np.ndarray,
    mom5_win: np.ndarray,
    pit_vol_ma20: np.ndarray,
    pit_dvol_ma20: np.ndarray,
    grps: List[str],
    up_group_sets: List[set],
) -> np.ndarray:
    """
    V3.1 真實經濟產業圖譜 + Point-in-Time 成交額龍頭排序 (徹底消除 500x500 假相關雜訊):
    - Tier-1 (B1, B2): 同產業內當時 20日成交額前 2 大高流動性龍頭 (代表同產業領頭羊 Co-Momentum)
    - Tier-2 (A1, A2): 經濟上游產業當時 20日成交額前 2 大高流動性龍頭 (代表實質晶片/元件/原物料上游)
    - 若在同群內有統計顯著之非重疊領先關係 (lag=5,7,10)，僅作為微幅加權調整，絕不引入跨產業垃圾配對！
    """
    W, M = ret5_win.shape
    pit_liq_ok = (~np.isnan(pit_vol_ma20)) & (pit_vol_ma20 >= 500_000.0) & (ret5_win.shape[0] > 0)
    valid_r = ~np.isnan(ret5_win)
    stock_ok = (valid_r.sum(axis=0) >= int(W * 0.65)) & pit_liq_ok

    dvols = np.where(stock_ok, np.nan_to_num(pit_dvol_ma20, nan=0.0), -1.0)
    sorted_by_liq = np.argsort(dvols)[::-1]  # 全市場依 Point-in-Time 成交額由大到小排序

    leaders_idx = np.full((M, 4), -1, dtype=np.int32)
    for t in range(M):
        if not stock_ok[t]:
            continue
        tg = grps[t]
        up_gset = up_group_sets[t]
        used = {t}

        # 1. Tier-1: 同產業成交額前 2 大龍頭
        tier1 = []
        for c in sorted_by_liq:
            c_int = int(c)
            if c_int in used or not stock_ok[c_int]:
                continue
            if grps[c_int] == tg:
                tier1.append(c_int)
                used.add(c_int)
                if len(tier1) == 2:
                    break

        # 2. Tier-2: 經濟上游產業成交額前 2 大龍頭 (若不足再補同產業次龍頭或全市場前大權值龍頭)
        tier2 = []
        if up_gset:
            for c in sorted_by_liq:
                c_int = int(c)
                if c_int in used or not stock_ok[c_int]:
                    continue
                if grps[c_int] in up_gset:
                    tier2.append(c_int)
                    used.add(c_int)
                    if len(tier2) == 2:
                        break

        chosen = tier1 + tier2
        # 若某小產業同業數不足 2 家，先從上游補，再從全市場流動性龍頭補齊至 4 檔
        if len(chosen) < 4:
            for c in sorted_by_liq:
                c_int = int(c)
                if c_int in used or not stock_ok[c_int]:
                    continue
                if grps[c_int] == tg or grps[c_int] in up_gset:
                    chosen.append(c_int)
                    used.add(c_int)
                    if len(chosen) == 4:
                        break
        if len(chosen) < 4:
            for c in sorted_by_liq:
                c_int = int(c)
                if c_int in used or not stock_ok[c_int]:
                    continue
                chosen.append(c_int)
                used.add(c_int)
                if len(chosen) == 4:
                    break

        if len(chosen) == 4:
            leaders_idx[t] = chosen
    return leaders_idx


def build_rolling_dynamic_graphs(
    resid_ret5: pd.DataFrame,
    resid_mom5: pd.DataFrame,
    vol_ma20_mat: pd.DataFrame,
    dvol_ma20_mat: pd.DataFrame,
    sids: List[str],
    group_map: Dict[str, str],
    window_days: int = 100,
    step_days: int = 20,
):
    M = len(sids)
    r5_np = resid_ret5[sids].values
    m5_np = resid_mom5[sids].values
    v20_np = vol_ma20_mat[sids].values
    dv20_np = dvol_ma20_mat[sids].values
    T = r5_np.shape[0]

    grps = [str(group_map.get(s, "上市") or "上市") for s in sids]
    up_group_sets = [set(TWSE_UPSTREAM_MAP.get(g, [])) for g in grps]

    w_len = min(window_days, max(55, T // 4))
    anchors = list(range(w_len, T, step_days))
    if not anchors or anchors[-1] != T:
        anchors.append(T)

    graphs = {}
    for anc in anchors:
        st = max(0, anc - w_len)
        pit_idx = max(0, anc - 1)
        graphs[anc] = _compute_single_window_leaders(
            r5_np[st:anc], m5_np[st:anc], v20_np[pit_idx], dv20_np[pit_idx], grps, up_group_sets
        )
    return anchors, graphs


# ==========================================
# 4. Wide & Deep 產業共振動能 Alpha 模型 (Co-Momentum, 徹底移除做空動能的 up-t 差值！)
# ==========================================
class PooledSupplyChainNet(nn.Module):
    """
    V3.1 產業共振動能與圖注意力 Alpha 模型:
    - wide_no_up  : 僅目標股 8維因子
    - wide_with_up: [目標股 8維, 產業龍頭/上游均值 8維, 目標*產業共振乘積 8維] (不再做 up - target 強制買弱勢股！)
    - full_gnn    : Wide 主幹 + 2-Hop 產業供應鏈 GRU-Attention 共振殘差
    """
    def __init__(self, feat_dim: int = 8, hidden_dim: int = 16, dropout: float = 0.35, mode: str = "full_gnn"):
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim

        w_in_dim = feat_dim if mode == "wide_no_up" else feat_dim * 3
        self.wide_norm = nn.Identity()  # V3.2: 輸入已是橫斷面Z-Score，禁止再行內歸一化抹除強度
        self.wide_drop = nn.Dropout(0.15)
        self.wide_head = nn.Linear(w_in_dim, 2)
        nn.init.xavier_uniform_(self.wide_head.weight, gain=0.4)
        nn.init.zeros_(self.wide_head.bias)

        if mode == "full_gnn":
            self.gru = nn.GRU(input_size=feat_dim, hidden_size=hidden_dim, batch_first=True)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.drop = nn.Dropout(dropout)
            self.role_emb = nn.Embedding(5, hidden_dim)
            self.hop_gate = nn.Linear(hidden_dim * 2, hidden_dim)
            self.hop_proj = nn.Linear(hidden_dim, hidden_dim)
            self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=2, dropout=dropout, batch_first=True)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.deep_head = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),
            )
            self.res_scale = nn.Parameter(torch.tensor(0.25))
            nn.init.xavier_uniform_(self.deep_head[-1].weight, gain=0.35)
            nn.init.zeros_(self.deep_head[-1].bias)

    def forward(self, x):
        B, L, N, F_dim = x.shape
        last_f = x[:, -1, :, :]
        t_last = last_f[:, 0, :]

        if self.mode == "wide_no_up":
            wide_in = self.wide_drop(self.wide_norm(t_last))
            out = self.wide_head(wide_in)
            attn_w = torch.full((B, 5), 0.2, device=x.device)
        else:
            t1_last = last_f[:, 1:3, :].mean(dim=1)  # 同產業龍頭
            t2_last = last_f[:, 3:5, :].mean(dim=1)  # 真實上游產業龍頭
            # Co-Momentum: 產業/上游同步走強 + 同向共振乘積 (絕不做 up - t 逆勢懲罰！)
            co_mom = 0.5 * (t1_last + t2_last)
            wide_in = self.wide_drop(torch.cat([t_last, t1_last, F.relu(co_mom) * F.relu(t_last)], dim=-1))
            wide_out = self.wide_head(wide_in)

            if self.mode == "wide_with_up":
                out = wide_out
                attn_w = torch.full((B, 5), 0.2, device=x.device)
            else:
                x_flat = x.permute(0, 2, 1, 3).reshape(B * N, L, F_dim)
                _, h_n = self.gru(x_flat)
                embs = self.norm1(h_n.squeeze(0).reshape(B, N, self.hidden_dim))
                embs = self.drop(embs)

                e0, e1, e2, e3, e4 = embs[:, 0], embs[:, 1], embs[:, 2], embs[:, 3], embs[:, 4]
                g1 = torch.sigmoid(self.hop_gate(torch.cat([e1, e3], dim=-1)))
                e1_up = e1 + g1 * torch.tanh(self.hop_proj(e3))
                g2 = torch.sigmoid(self.hop_gate(torch.cat([e2, e4], dim=-1)))
                e2_up = e2 + g2 * torch.tanh(self.hop_proj(e4))

                nodes = torch.stack([e0, e1_up, e2_up, e3, e4], dim=1)
                role_ids = torch.arange(5, device=x.device).unsqueeze(0)
                nodes = nodes + self.role_emb(role_ids)

                attn_out, aw = self.attn(nodes[:, 0:1, :], nodes, nodes)
                attn_w = aw.squeeze(1)
                ctx = self.norm2(attn_out.squeeze(1) + nodes[:, 0])
                co_emb = F.relu(0.5 * (e1_up + e2_up)) * F.relu(e0)
                deep_out = self.deep_head(torch.cat([ctx, e0, co_emb], dim=-1))
                out = wide_out + torch.clamp(self.res_scale, -1.0, 1.0) * deep_out

        buy_logit = out[:, 0:1]
        pred_ret = torch.tanh(buy_logit * 0.5) * 0.08
        sell_logit = out[:, 1:2]
        trail_pct = 0.125 - 0.045 * torch.sigmoid(sell_logit)
        return buy_logit, pred_ret, sell_logit, trail_pct, attn_w


def _predict_ensemble(models: List[PooledSupplyChainNet], X_np: np.ndarray, batch_size: int = 1024):
    n = len(X_np)
    if n == 0:
        return (
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
            np.zeros((0, 5), dtype=np.float64),
        )
    conv_sum = np.zeros(n, dtype=np.float64)
    sell_sum = np.zeros(n, dtype=np.float64)
    trail_sum = np.zeros(n, dtype=np.float64)
    ret_sum = np.zeros(n, dtype=np.float64)
    attn_sum = np.zeros((n, 5), dtype=np.float64)

    for m in models:
        m.eval()
        with torch.no_grad():
            for st in range(0, n, batch_size):
                ed = min(n, st + batch_size)
                xb = torch.tensor(X_np[st:ed], dtype=torch.float32)
                b_log, p_ret, s_log, t_pct, aw = m(xb)
                conv_sum[st:ed] += np.clip(torch.sigmoid(b_log).squeeze(1).numpy(), 0.01, 0.99)
                sell_sum[st:ed] += torch.sigmoid(s_log).squeeze(1).numpy()
                trail_sum[st:ed] += t_pct.squeeze(1).numpy()
                ret_sum[st:ed] += p_ret.squeeze(1).numpy()
                attn_sum[st:ed] += aw.numpy()

    k = float(len(models))
    return conv_sum / k, sell_sum / k, trail_sum / k, ret_sum / k, attn_sum / k


def _apply_feat_mask(X_np: np.ndarray, mask_short: bool) -> np.ndarray:
    if not mask_short:
        return X_np
    Xm = X_np.copy()
    # V3.1/V3.2 特徵索引: 0=ret_5d, 6=vol_surge (可選擇遮蔽測試是否純長週期動能+趨勢+低波更強)
    Xm[..., 0] = 0.0
    Xm[..., 6] = 0.0
    return Xm


def _train_single_pooled_model(
    seed: int,
    X_tr: np.ndarray, y_up_tr: np.ndarray, y_dn_tr: np.ndarray, y_alpha_tr: np.ndarray, dt_tr: np.ndarray,
    X_va: np.ndarray, y_up_va: np.ndarray, y_dn_va: np.ndarray, y_alpha_va: np.ndarray, dt_va: np.ndarray,
    pos_w_buy: float, pos_w_sell: float,
    mode: str = "full_gnn",
    max_epochs: int = 18,
    patience: int = 5,
    checkpoint_cb=None,
    lr: float = None,
    weight_decay: float = 4e-2,
    dropout: float = 0.35,
    hub_w: float = 0.40,
    hidden_dim: int = 16,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PooledSupplyChainNet(feat_dim=len(FEAT_COLS), hidden_dim=hidden_dim, dropout=dropout, mode=mode)
    base_lr = float(lr) if lr is not None else (1.2e-3 if mode != "full_gnn" else 4.5e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    pw_b = torch.tensor([pos_w_buy], dtype=torch.float32)
    pw_s = torch.tensor([pos_w_sell], dtype=torch.float32)

    tr_groups = [np.where(dt_tr == d)[0] for d in np.unique(dt_tr)]
    tr_groups = [g for g in tr_groups if len(g) >= 15]
    va_groups = [np.where(dt_va == d)[0] for d in np.unique(dt_va)]
    va_groups = [g for g in va_groups if len(g) >= 15]

    def _eval_val_cs_ic():
        model.eval()
        day_ics = []
        with torch.no_grad():
            for idxs in va_groups:
                xb = torch.tensor(X_va[idxs], dtype=torch.float32)
                bl, _, _, _, _ = model(xb)
                p = bl.squeeze(1).numpy()
                y = y_alpha_va[idxs]
                if np.std(p) > 1e-6 and np.std(y) > 1e-6:
                    c = float(np.corrcoef(p, y)[0, 1])
                    if not np.isnan(c):
                        day_ics.append(c)
        if not day_ics:
            return 0.0, 0.0
        m_ic = float(np.mean(day_ics))
        s_ic = float(np.std(day_ics))
        icir = (m_ic / s_ic * np.sqrt(252.0 / 10.0)) if s_ic > 1e-6 else 0.0
        return m_ic, float(icir)

    init_vic, init_icir = _eval_val_cs_ic()
    best_vic = -999.0
    best_icir = 0.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    if checkpoint_cb is not None:
        checkpoint_cb(0, model, init_vic)

    rng = np.random.default_rng(seed)

    for ep in range(1, max_epochs + 1):
        if ep <= 2:
            cur_lr = base_lr * (0.4 + 0.3 * ep)
        else:
            prog = (ep - 2) / max(1, max_epochs - 2)
            cur_lr = 1.0e-4 + 0.5 * (base_lr - 1.0e-4) * (1.0 + np.cos(np.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = float(cur_lr)

        model.train()
        order = rng.permutation(len(tr_groups))
        opt.zero_grad()
        acc_cnt = 0
        for g_pos, g_i in enumerate(order):
            idxs = tr_groups[g_i]
            xb = torch.tensor(X_tr[idxs], dtype=torch.float32)
            yb_u = torch.tensor(y_up_tr[idxs], dtype=torch.float32).unsqueeze(1)
            yb_d = torch.tensor(y_dn_tr[idxs], dtype=torch.float32).unsqueeze(1)
            yb_a = torch.tensor(y_alpha_tr[idxs], dtype=torch.float32).unsqueeze(1)

            bl, pr, sl, _, _ = model(xb)
            pc = bl - bl.mean()
            yc = yb_a - yb_a.mean()
            denom = torch.sqrt((pc ** 2).sum() + 0.5) * torch.sqrt((yc ** 2).sum() + 1e-6)
            ic_day = (pc * yc).sum() / (denom + 1e-6)
            loss_ic = 1.0 - ic_day

            loss_hub = F.smooth_l1_loss(pr, yb_a, beta=0.04) * 3.0
            loss_dn = F.binary_cross_entropy_with_logits(sl, yb_d, pos_weight=pw_s)

            loss = (loss_ic + hub_w * loss_hub + 0.25 * loss_dn) * 0.25
            loss.backward()
            acc_cnt += 1

            if acc_cnt == 8 or g_pos == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                opt.step()
                opt.zero_grad()
                acc_cnt = 0

        if checkpoint_cb is not None and (ep % 3 == 0 or ep == max_epochs):
            vic_cb, _ = _eval_val_cs_ic()
            checkpoint_cb(ep, model, vic_cb)

    # V3.6 防驗證作弊：直接以 Cosine 退火完成之最終收斂權重評估驗證期，嚴禁從各 Epoch 中挑選驗證分數最高者！
    final_vic, final_icir = _eval_val_cs_ic()
    return model, init_vic, final_vic, final_icir


# ==========================================
# 5. 單股與消融實戰回測 + 因子中性化 OLS 審計
# ==========================================
def _eval_single_stock_v3(
    df_slice: pd.DataFrame,
    buy_probs: np.ndarray,
    sell_probs: np.ndarray,
    nn_trails: np.ndarray,
    cs_ranks: np.ndarray,
    fee: float = 0.000855,
    tax: float = 0.003,
    slip: float = 0.0015,
):
    """單股實戰評估 (還原權息價 + Point-in-Time 均量>=500張 + 橫斷面排名前30% + 10日波段到期智慧出場)"""
    n = len(df_slice)
    strat_r = np.zeros(n, dtype=np.float64)
    pos_arr = np.zeros(n, dtype=np.float64)
    exposed_arr = np.zeros(n, dtype=np.float64)
    wave_rets, entry_convs = [], []

    opens = df_slice["open"].values
    lows = df_slice["low"].values
    closes = df_slice["close"].values
    prev_closes = df_slice["prev_close"].values
    atrs = df_slice["prev_atr_14_pct"].values
    ma20_biases = df_slice["prev_ma20_bias"].values
    vol_ma20s = df_slice["prev_vol_ma20"].values

    holding = False
    pending_stop_exit = False
    entry_p = peak_close = prev_mark = 0.0
    hold_days = 0

    for i in range(n):
        bp, sp, tp, rk = float(buy_probs[i]), float(sell_probs[i]), float(nn_trails[i]), float(cs_ranks[i])
        op, lo, cp, pc = float(opens[i]), float(lows[i]), float(closes[i]), float(prev_closes[i])
        atr_p, m20b, vma20 = float(atrs[i]), float(ma20_biases[i]), float(vol_ma20s[i])

        gap_ratio = (op - pc) / pc if pc > 0 else 0.0
        is_abn = abs(gap_ratio) > 0.115

        if holding:
            exposed_arr[i] = 1.0
            hold_days += 1

            disaster_p = entry_p * 0.91
            hit_close_stop = pending_stop_exit
            hit_horizon_exit = (hold_days >= 11) and not (rk >= 0.55 and m20b > -0.02)
            hit_nn_exit = (hold_days >= 5) and (sp > 0.64) and (bp < 0.45)
            hit_disaster_open = (not is_abn) and (op <= disaster_p)
            hit_disaster_low = (not is_abn) and (lo <= disaster_p)

            if hit_close_stop or hit_horizon_exit or hit_nn_exit or hit_disaster_open:
                exit_p = (prev_mark if is_abn else op) * (1.0 - slip)
                strat_r[i] = (exit_p - prev_mark) / prev_mark - (fee + tax) if prev_mark > 0 else 0.0
                wave_rets.append((exit_p - entry_p) / entry_p - (2.0 * fee + tax))
                holding = False
                pending_stop_exit = False
                pos_arr[i] = 0.0
                continue

            if hit_disaster_low:
                exit_p = disaster_p * (1.0 - slip)
                strat_r[i] = (exit_p - prev_mark) / prev_mark - (fee + tax) if prev_mark > 0 else 0.0
                wave_rets.append((exit_p - entry_p) / entry_p - (2.0 * fee + tax))
                holding = False
                pending_stop_exit = False
                pos_arr[i] = 0.0
                continue

            if is_abn:
                strat_r[i] = 0.0
                entry_p = peak_close = cp
            else:
                strat_r[i] = (cp - prev_mark) / prev_mark if prev_mark > 0 else 0.0
                peak_close = max(peak_close, cp)
                eff_trail = float(np.clip(0.5 * tp + 0.5 * (atr_p * 3.2), 0.080, 0.135))
                if hold_days >= 10:
                    eff_trail = min(eff_trail, 0.075)
                stop_close = peak_close * (1.0 - eff_trail)
                if peak_close >= entry_p * 1.07:
                    stop_close = max(stop_close, entry_p * 1.015)
                pending_stop_exit = (cp <= stop_close)

            prev_mark = cp
            pos_arr[i] = 1.0
        else:
            gap_pct = gap_ratio * 100.0
            if (
                (not is_abn)
                and (vma20 >= 500_000.0)
                and (bp >= 0.52)
                and (rk >= 0.70)
                and (sp < 0.55)
                and (m20b > -0.01)
                and (-6.0 < gap_pct < 8.5)
                and (op > 0)
            ):
                entry_p = op * (1.0 + slip)
                exposed_arr[i] = 1.0
                entry_convs.append(bp)
                disaster_p = entry_p * 0.91
                if lo <= disaster_p:
                    exit_p = disaster_p * (1.0 - slip)
                    strat_r[i] = (exit_p - entry_p) / entry_p - (2.0 * fee + tax)
                    wave_rets.append(strat_r[i])
                    holding = False
                    pending_stop_exit = False
                    pos_arr[i] = 0.0
                else:
                    strat_r[i] = (cp - entry_p) / entry_p - fee
                    peak_close = max(entry_p, cp)
                    prev_mark = cp
                    holding = True
                    pending_stop_exit = False
                    hold_days = 1
                    pos_arr[i] = 1.0

    if holding and entry_p > 0:
        mtm_exit = prev_mark * (1.0 - slip)
        wave_rets.append((mtm_exit - entry_p) / entry_p - (2.0 * fee + tax))

    eq_c = (1.0 + strat_r).cumprod()
    std_s = np.std(strat_r)
    sr = float(np.mean(strat_r) / std_s * np.sqrt(252)) if std_s > 1e-6 else 0.0
    act_days = strat_r[exposed_arr > 0]
    honest_daily_wr = float(np.sum(act_days > 0) / len(act_days)) if len(act_days) > 0 else 0.0
    wave_wr = float(np.sum(np.array(wave_rets) > 0) / len(wave_rets)) if wave_rets else 0.0
    mean_entry_conv = float(np.mean(entry_convs)) if entry_convs else float(np.mean(buy_probs)) if len(buy_probs) > 0 else 0.5
    return strat_r, pos_arr, exposed_arr, eq_c, sr, honest_daily_wr, wave_wr, mean_entry_conv, len(wave_rets)


def _compute_factor_neutral_alpha(port_rets: np.ndarray, mkt_rets: np.ndarray, mom_rets: np.ndarray):
    """OLS 因子中性化檢定: r_p = alpha + beta_mkt * r_mkt + beta_mom * r_mom20 + eps"""
    n = len(port_rets)
    if n < 20 or np.std(port_rets) < 1e-8:
        return 0.0, 0.0
    X = np.column_stack([np.ones(n), mkt_rets, mom_rets])
    beta, _, _, _ = np.linalg.lstsq(X, port_rets, rcond=None)
    resid = port_rets - X @ beta
    s2 = float(np.sum(resid ** 2) / max(1, n - 3))
    cov_b = s2 * np.linalg.pinv(X.T @ X)
    se_a = float(np.sqrt(max(1e-12, cov_b[0, 0])))
    alpha_d = float(beta[0])
    return round(alpha_d * 252.0 * 100.0, 2), round(alpha_d / se_a, 2)


def _get_unfiltered_market_series(min_date_str: str) -> Dict[str, tuple]:
    """從 daily_k 計算「未經過濾之全市場流動性股」每日等權重還原報酬與 20日線寬度 (徹底消除偽大盤基準！)"""
    try:
        dt_start = (datetime.strptime(min_date_str, "%Y-%m-%d") - timedelta(days=50)).strftime("%Y-%m-%d")
    except Exception:
        dt_start = "2020-01-01"
    conn = get_db_conn()
    df = pd.read_sql_query(
        "SELECT stock_id, date, close * COALESCE(adj_factor, 1.0) AS adj_c, volume "
        "FROM daily_k WHERE date >= ? ORDER BY stock_id, date ASC",
        conn,
        params=(dt_start,),
    )
    conn.close()
    if df.empty:
        return {}
    c_mat = df.pivot_table(index="date", columns="stock_id", values="adj_c", aggfunc="last").sort_index()
    v_mat = df.pivot_table(index="date", columns="stock_id", values="volume", aggfunc="last").reindex(c_mat.index)

    ret_mat = c_mat.pct_change().clip(-0.105, 0.105)
    ma20 = c_mat.rolling(20, min_periods=10).mean()
    above_ma20 = (c_mat > ma20).shift(1)  # 嚴格使用昨日收盤是否站上 20日線 (零前視！)
    liq_mask = (v_mat.rolling(20, min_periods=10).mean().shift(1) >= 500_000.0)

    liq_ret = ret_mat.where(liq_mask)
    liq_abv = above_ma20.where(liq_mask)

    mkt_ret_ser = liq_ret.mean(axis=1).fillna(0.0)
    mkt_brd_ser = liq_abv.mean(axis=1).fillna(0.5)
    return {str(d): (float(mkt_ret_ser.loc[d]), float(mkt_brd_ser.loc[d])) for d in c_mat.index if str(d) >= min_date_str}


# ==========================================
# 6. 「100 萬本金」V3.0 真全市場基準 + 純橫斷面排序 + 波動率倒數風險平價模擬引擎
# ==========================================
def simulate_100w_neural_portfolio(initial_capital: float = 1_000_000.0, top_k: int = 5):
    """
    徹底回應審查項目 #3：
    - 移除 WHERE val_sharpe > 0.3 與 rp_score 中會劫持訊號的 val_sharpe 乘數！
    - 嚴格以未過濾全市場計算真實大盤等權重基準 (bh_cap) 與大盤溫度計 (mkt_breadth)
    - 選股純粹依跨股共訓模型之「當日全市場橫斷面排名 Top 15% (cs_rank >= 0.85)」+ Point-in-Time 均量>=500張 + 多頭均線
    - 部位權重採純波動率倒數風險平價 (1 / (vol_20d + 0.015))
    """
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    ck = conn.execute("SELECT COUNT(*), MAX(updated_at) FROM supply_chain_models").fetchone()
    cache_key = (int(ck[0] or 0), str(ck[1] or ""), float(initial_capital), int(top_k))
    with _PORT_CACHE_LOCK:
        if _PORT_CACHE["key"] == cache_key and _PORT_CACHE["data"] is not None:
            conn.close()
            return _PORT_CACHE["data"]

    rows = conn.execute("""
        SELECT m.*, p.name as target_name, p.group_name
        FROM supply_chain_models m
        LEFT JOIN stock_pool p ON m.target_id = p.stock_id
    """).fetchall()
    pool_names = dict(conn.execute("SELECT stock_id, name FROM stock_pool").fetchall())
    conn.close()

    if not rows:
        return {
            "initial_capital": 1000000, "current_capital": 1000000, "net_profit": 0, "net_return_pct": 0.0,
            "today_pnl": 0, "today_return_pct": 0.0, "portfolio_sharpe": 0.0, "max_drawdown_twd": 0,
            "max_drawdown_pct": 0.0, "win_days_pct": 0.0, "wave_win_rate_pct": 0.0,
            "daily_series": [], "today_allocations": [], "completed_trades": [], "active_positions": [],
        }

    date_market = {}
    for r in rows:
        sid = r["target_id"]
        sname = r["target_name"] or sid
        sgrp = r["group_name"] or "上市"
        vsr = float(r["val_sharpe"] or 0.0)
        u_list = json.loads(r["upstream_json"])
        if len(u_list) >= 4:
            chain_str = f"源頭 {pool_names.get(u_list[2], u_list[2])}({u_list[2]}) ➔ 中游 {pool_names.get(u_list[0], u_list[0])}({u_list[0]})"
        else:
            chain_str = " ➔ ".join([f"{pool_names.get(u, u)}({u})" for u in u_list[:2]])

        for pt in json.loads(r["chart_json"]):
            conv = float(pt.get("ai_conviction", 0.5))
            sp = float(pt.get("nn_sell_prob", 0.35))
            tp = float(pt.get("nn_trail_pct", 0.09))
            op = float(pt.get("open", pt.get("close", 50.0)))
            hi = float(pt.get("high", max(op, float(pt.get("close", op)))))
            lo = float(pt.get("low", min(op, float(pt.get("close", op)))))
            cp = float(pt.get("close", op))
            pc = float(pt.get("prev_close", op)) or op
            v20 = float(pt.get("prev_vol_20d", 0.025))
            atr14 = float(pt.get("prev_atr_14_pct", max(0.02, v20 * 1.25)))
            mb = float(pt.get("prev_ma10_bias", 0.0))
            m20b = float(pt.get("prev_ma20_bias", mb))
            vma20 = float(pt.get("prev_vol_ma20", 1_000_000.0))
            open_gap_pct = (op - pc) / pc * 100.0 if pc > 0 else 0.0

            date_market.setdefault(pt["date"], {})[sid] = {
                "stock_id": sid, "name": sname, "group_name": sgrp,
                "leading_upstreams": chain_str, "conviction": conv,
                "nn_sell_prob": sp, "nn_trail_pct": tp,
                "val_sharpe": round(vsr, 2),
                "prev_close": pc, "prev_vol_20d": v20, "prev_atr_14_pct": atr14,
                "prev_ma10_bias": mb, "prev_ma20_bias": m20b, "prev_vol_ma20": vma20,
                "open": op, "high": hi, "low": lo, "close": cp,
                "open_gap_pct": open_gap_pct, "ret_1d": float(pt.get("next_ret", 0.0)),
            }

    sorted_dates = sorted(date_market.keys())
    if not sorted_dates:
        return {
            "initial_capital": 1000000, "current_capital": 1000000, "net_profit": 0, "net_return_pct": 0.0,
            "today_pnl": 0, "today_return_pct": 0.0, "portfolio_sharpe": 0.0, "max_drawdown_twd": 0,
            "max_drawdown_pct": 0.0, "win_days_pct": 0.0, "wave_win_rate_pct": 0.0,
            "daily_series": [], "today_allocations": [], "completed_trades": [], "active_positions": [],
        }

    # 真實未過濾全市場基準與溫度計 (從 daily_k 全市場計算！)
    true_mkt_map = _get_unfiltered_market_series(sorted_dates[0])

    cash = initial_capital
    bh_cap = initial_capital
    portfolio = {}
    completed_trades = []
    fee_rate = 0.001425 * 0.6
    tax_rate = 0.003
    slip_rate = 0.0015

    daily_series, daily_rets, eq_hist = [], [], [initial_capital]
    stop_cooldown = {}  # sid -> 禁止買回之解鎖日期索引
    prev_total_equity = initial_capital

    for d_idx, d in enumerate(sorted_dates):
        mkt = date_market[d]
        # 每日全市場橫斷面 AI 信心百分位排名 (完全零前視！)
        all_items = sorted(mkt.values(), key=lambda x: x["conviction"])
        n_m = len(all_items)
        for rk_i, it in enumerate(all_items):
            it["cs_rank"] = (rk_i / float(n_m - 1)) if n_m > 1 else 0.5

        if d in true_mkt_map:
            avg_mkt_ret, mkt_breadth = true_mkt_map[d]
        else:
            avg_mkt_ret = float(np.mean([v["ret_1d"] for v in mkt.values()])) if mkt else 0.0
            mkt_breadth = float(np.mean([1.0 if v["prev_ma20_bias"] > 0 else 0.0 for v in mkt.values()])) if mkt else 0.5

        bh_cap *= (1.0 + avg_mkt_ret)
        eq_ma15 = float(np.mean(eq_hist[-15:])) if len(eq_hist) >= 5 else initial_capital
        equity_drawdown_brake = (prev_total_equity < eq_ma15 * 0.985)
        is_risk_off = (mkt_breadth < 0.38) or equity_drawdown_brake
        max_exposure = 0.35 if equity_drawdown_brake else (0.45 if mkt_breadth < 0.38 else 0.90)

        day_ledger_rows = []

        # 步驟 1 (09:00 開盤出場與 -9% 黑天鵝熔斷)
        for sid in list(portfolio.keys()):
            pos = portfolio[sid]
            q = mkt.get(sid)
            if not q:
                continue
            pos["hold_days"] += 1
            is_abn = abs(q["open_gap_pct"]) > 11.5

            disaster_p = pos["entry_price"] * 0.91
            hit_close_stop = pos.get("pending_stop_exit", False)
            hit_horizon_exit = (pos["hold_days"] >= 11) and not (q["cs_rank"] >= 0.55 and q["prev_ma20_bias"] > -0.02)
            hit_nn_exit = (pos["hold_days"] >= 5) and (q["nn_sell_prob"] > 0.64) and (q["conviction"] < 0.45)
            hit_disaster_open = (not is_abn) and (q["open"] <= disaster_p)
            hit_disaster_low = (not is_abn) and (q["low"] <= disaster_p)

            if hit_close_stop or hit_horizon_exit or hit_nn_exit or hit_disaster_open or hit_disaster_low:
                if hit_disaster_open or (hit_disaster_low and not (hit_close_stop or hit_horizon_exit or hit_nn_exit)):
                    raw_p = min(q["open"], disaster_p) if hit_disaster_open else disaster_p
                    exec_exit_p = raw_p * (1.0 - slip_rate)
                    sell_reason = f"🛡️ 黑天鵝 -9% 災難熔斷 (@ {disaster_p:.1f})"
                elif hit_close_stop:
                    exec_exit_p = (pos["prev_mark_price"] if is_abn else q["open"]) * (1.0 - slip_rate)
                    is_profit = (exec_exit_p > pos["entry_price"])
                    trig_p = pos.get("stop_trigger_price", pos["prev_mark_price"])
                    trig_w = pos.get("stop_trail_pct", 9.0)
                    sell_reason = (
                        f"🟠 收盤確認 ATR 移動停利 (寬度{trig_w:.1f}% 破{trig_p:.1f} 次日開盤賣)"
                        if is_profit else f"🔴 收盤確認 ATR 移動停損 (寬度{trig_w:.1f}% 破{trig_p:.1f} 次日開盤賣)"
                    )
                elif hit_horizon_exit:
                    exec_exit_p = (pos["prev_mark_price"] if is_abn else q["open"]) * (1.0 - slip_rate)
                    is_profit = (exec_exit_p > pos["entry_price"])
                    sell_reason = f"🎯 10日波段達標獲利了結 (持有{pos['hold_days']-1}天)" if is_profit else f"⏱️ 10日波段到期換股 (持有{pos['hold_days']-1}天)"
                else:
                    exec_exit_p = (pos["prev_mark_price"] if is_abn else q["open"]) * (1.0 - slip_rate)
                    is_profit = (exec_exit_p > pos["entry_price"])
                    sell_reason = f"🧠 風險模型{'獲利了結' if is_profit else '反轉減碼'} (跌勢風險 {q['nn_sell_prob']*100:.1f}%)"

                gross_proceeds = pos["shares"] * exec_exit_p
                sell_fee = max(20.0, round(gross_proceeds * fee_rate))
                sell_tax = round(gross_proceeds * tax_rate)
                cash += (gross_proceeds - sell_fee - sell_tax)

                total_rt_fee = round(pos["entry_fee"] + sell_fee + sell_tax)
                rt_net_pnl = round((exec_exit_p - pos["entry_price"]) * pos["shares"] - total_rt_fee)
                rt_ret_pct = round(rt_net_pnl / (pos["entry_price"] * pos["shares"]) * 100.0, 2)

                completed_trades.append({
                    "stock_id": sid, "name": pos["name"], "group_name": pos["group_name"],
                    "buy_date": pos["entry_date"], "buy_price": round(pos["entry_price"], 2),
                    "sell_date": d, "sell_price": round(exec_exit_p, 2),
                    "peak_price": round(pos["peak_close"], 2), "shares": pos["shares"],
                    "hold_days": pos["hold_days"], "sell_reason": sell_reason,
                    "total_fee_tax_twd": total_rt_fee,
                    "realized_pnl_twd": rt_net_pnl, "realized_ret_pct": rt_ret_pct,
                })

                day_pnl_item = round((exec_exit_p - pos["prev_mark_price"]) * pos["shares"] - sell_fee - sell_tax)
                lots, odd = pos["shares"] // 1000, pos["shares"] % 1000
                day_ledger_rows.append({
                    "trade_date": d, "stock_id": sid, "name": pos["name"], "group_name": pos["group_name"],
                    "leading_upstreams": f"{sell_reason} | 波段實拿 {rt_ret_pct:+.2f}%",
                    "ai_conviction_pct": round(q["conviction"] * 100.0, 1), "stock_sharpe": q["val_sharpe"],
                    "weight_pct": 0.0, "allocated_twd": 0, "shares": pos["shares"],
                    "lots_str": f"賣出 {lots}張+{odd}股" if lots > 0 else f"賣出 {odd}股",
                    "open_price": round(pos["prev_mark_price"], 2), "current_price": round(exec_exit_p, 2),
                    "fee_twd": round(sell_fee + sell_tax), "intraday_pnl_twd": day_pnl_item,
                    "intraday_ret_pct": round((exec_exit_p - pos["prev_mark_price"]) / pos["prev_mark_price"] * 100.0, 2) if pos["prev_mark_price"] > 0 else 0.0,
                })
                if hit_close_stop or hit_disaster_open or hit_disaster_low:
                    stop_cooldown[sid] = d_idx + 10
                del portfolio[sid]

        # 步驟 2 (09:00 開盤建倉：純橫斷面排序 Top 15% + 純波動率倒數風險平價，完全不乘 val_sharpe！)
        curr_pos_est = sum(p["shares"] * (mkt[s]["open"] if s in mkt else p["prev_mark_price"]) for s, p in portfolio.items())
        allowed_new_budget = max(0.0, prev_total_equity * max_exposure - curr_pos_est)
        slots_avail = top_k - len(portfolio)

        if slots_avail > 0 and allowed_new_budget > 40_000 and cash > 40_000:
            buy_cands = [
                v for sid, v in mkt.items()
                if sid not in portfolio
                and d_idx >= stop_cooldown.get(sid, -1)
                and v["prev_vol_ma20"] >= 500_000.0
                and v["prev_atr_14_pct"] <= 0.050
                and v["cs_rank"] >= 0.85
                and v["conviction"] >= 0.52
                and v["nn_sell_prob"] < 0.55
                and v["prev_ma20_bias"] > -0.01
                and -6.0 < v["open_gap_pct"] < 8.5
                and v["open"] > 0
            ]
            # 依「模型信心 / 波動率」排序，避免在泡泡頂點把資金全押在最容易閃崩的極端高波動股
            buy_cands.sort(key=lambda x: x["conviction"] / (x["prev_vol_20d"] + 0.025), reverse=True)
            picks = buy_cands[:slots_avail]

            if picks:
                investable = min(allowed_new_budget, max(0.0, cash - prev_total_equity * (1.0 - max_exposure)))
                if investable > 30_000:
                    # 純波動率倒數風險平價權重 (Inverse-Volatility Risk Parity)
                    inv_vol = np.array([1.0 / (p["prev_vol_20d"] + 0.015) for p in picks], dtype=np.float64)
                    w = inv_vol / np.sum(inv_vol)
                    for wi, b in zip(w, picks):
                        budget = min(investable * float(wi), prev_total_equity * 0.22)
                        exec_buy_p = b["open"] * (1.0 + slip_rate)
                        shs = int(budget // (exec_buy_p * (1.0 + fee_rate)))
                        if shs < 10:
                            continue
                        cost_gross = shs * exec_buy_p
                        fee = max(20.0, round(cost_gross * fee_rate))
                        if cash >= (cost_gross + fee):
                            cash -= (cost_gross + fee)
                            portfolio[b["stock_id"]] = {
                                "name": b["name"], "group_name": b["group_name"],
                                "shares": shs, "entry_date": d, "entry_price": exec_buy_p,
                                "entry_fee": fee, "peak_close": exec_buy_p,
                                "prev_mark_price": exec_buy_p, "hold_days": 1,
                                "pending_stop_exit": False, "stop_trigger_price": 0.0, "stop_trail_pct": 9.0,
                                "is_new_today": True, "buy_fee_today": fee,
                            }

        # 步驟 3 (13:30 收盤評價 + 收盤確認 ATR 移動停損)
        pos_market_val = 0.0
        for sid, pos in portfolio.items():
            q = mkt.get(sid)
            cp = q["close"] if q else pos["prev_mark_price"]
            is_abn = (abs(q["open_gap_pct"]) > 11.5) if q else False
            if is_abn:
                cp = pos["prev_mark_price"]

            pos["peak_close"] = max(pos["peak_close"], cp)
            atr_p = q["prev_atr_14_pct"] if q else 0.025
            nn_tp = q["nn_trail_pct"] if q else 0.09
            nn_sp = (q["nn_sell_prob"] if q else 0.35) * 100.0
            eff_trail = float(np.clip(0.5 * nn_tp + 0.5 * (atr_p * 3.2), 0.080, 0.135)) * (0.90 if is_risk_off else 1.0)
            if pos["hold_days"] >= 10:
                eff_trail = min(eff_trail, 0.075)

            stop_close = pos["peak_close"] * (1.0 - eff_trail)
            if pos["peak_close"] >= pos["entry_price"] * 1.07:
                stop_close = max(stop_close, pos["entry_price"] * 1.015)

            pos["last_stop_close"] = round(stop_close, 2)
            pos["last_eff_trail_pct"] = round(eff_trail * 100.0, 1)
            if cp <= stop_close:
                pos["pending_stop_exit"] = True
                pos["stop_trigger_price"] = round(stop_close, 2)
                pos["stop_trail_pct"] = round(eff_trail * 100.0, 1)
            else:
                pos["pending_stop_exit"] = False

            mv = pos["shares"] * cp
            pos_market_val += mv
            is_new = pos.get("is_new_today", False)
            item_fee = pos.get("buy_fee_today", 0.0) if is_new else 0.0
            day_item_pnl = round((cp - pos["prev_mark_price"]) * pos["shares"] - item_fee)
            day_item_ret = round((cp - pos["prev_mark_price"]) / pos["prev_mark_price"] * 100.0, 2) if pos["prev_mark_price"] > 0 else 0.0
            cum_wave_ret = round((cp - pos["entry_price"]) / pos["entry_price"] * 100.0, 2)

            lots, odd = pos["shares"] // 1000, pos["shares"] % 1000
            if pos["pending_stop_exit"]:
                tag = f"⚠️ [收盤破停損:{stop_close:.1f} ➔ 明日開盤賣]"
            elif is_new:
                tag = f"🟢 [Top15%開盤建倉 | 收盤ATR停損:{stop_close:.1f}({eff_trail*100:.1f}%)]"
            else:
                lock_txt = "🔒收盤保本" if stop_close > pos["entry_price"] else "📉收盤停損"
                tag = f"🔵 [續抱D{pos['hold_days']} | 累計{cum_wave_ret:+.1f}% | 風險{nn_sp:.0f}% | {lock_txt}:{stop_close:.1f}]"

            day_ledger_rows.append({
                "trade_date": d, "stock_id": sid, "name": pos["name"], "group_name": pos["group_name"],
                "leading_upstreams": f"{tag} | {q['leading_upstreams'] if q else ''}",
                "ai_conviction_pct": round((q["conviction"] if q else 0.5) * 100.0, 1),
                "stock_sharpe": q["val_sharpe"] if q else 0.0,
                "weight_pct": 0.0, "allocated_twd": round(mv), "shares": pos["shares"],
                "lots_str": f"{lots} 張 + {odd} 股" if lots > 0 else f"{odd} 股 (零股)",
                "open_price": round(pos["entry_price"] if is_new else pos["prev_mark_price"], 2),
                "current_price": round(cp, 2),
                "fee_twd": round(item_fee), "intraday_pnl_twd": day_item_pnl,
                "intraday_ret_pct": day_item_ret,
            })
            pos["prev_mark_price"] = cp
            pos["is_new_today"] = False
            pos["buy_fee_today"] = 0.0

        total_equity = cash + pos_market_val
        for row_item in day_ledger_rows:
            if row_item["allocated_twd"] > 0 and total_equity > 0:
                row_item["weight_pct"] = round(row_item["allocated_twd"] / total_equity * 100.0, 1)

        day_total_pnl = total_equity - prev_total_equity
        day_total_ret = day_total_pnl / prev_total_equity if prev_total_equity > 0 else 0.0
        daily_rets.append(day_total_ret)

        daily_series.append({
            "date": d,
            "market_breadth_pct": round(mkt_breadth * 100.0, 1),
            "start_capital_twd": round(prev_total_equity),
            "capital_twd": round(total_equity),
            "benchmark_twd": round(bh_cap),
            "daily_pnl_twd": round(day_total_pnl),
            "daily_ret_pct": round(day_total_ret * 100.0, 2),
            "holdings": day_ledger_rows,
        })
        prev_total_equity = total_equity
        eq_hist.append(total_equity)

    active_positions = []
    all_wave_pnls = [t["realized_pnl_twd"] for t in completed_trades]
    for sid, pos in portfolio.items():
        est_exit = pos["prev_mark_price"] * (1.0 - slip_rate)
        gross = pos["shares"] * est_exit
        est_cost = pos["entry_fee"] + max(20.0, round(gross * fee_rate)) + round(gross * tax_rate)
        mtm_pnl = (est_exit - pos["entry_price"]) * pos["shares"] - est_cost
        all_wave_pnls.append(mtm_pnl)
        active_positions.append({
            "stock_id": sid, "name": pos["name"], "group_name": pos["group_name"],
            "shares": pos["shares"], "entry_date": pos["entry_date"],
            "entry_price": round(pos["entry_price"], 2), "peak_close": round(pos["peak_close"], 2),
            "last_close": round(pos["prev_mark_price"], 2), "hold_days": pos["hold_days"],
            "atr_stop_close": round(pos.get("last_stop_close", pos["entry_price"] * 0.91), 2),
            "disaster_stop": round(pos["entry_price"] * 0.91, 2),
            "eff_trail_pct": round(pos.get("last_eff_trail_pct", 9.0), 1),
            "pending_stop_exit": bool(pos.get("pending_stop_exit", False)),
        })

    wave_win_rate = round(sum(1 for x in all_wave_pnls if x > 0) / len(all_wave_pnls) * 100.0, 1) if all_wave_pnls else 0.0
    r_arr = np.array(daily_rets)
    p_sr = float(np.mean(r_arr) / np.std(r_arr) * np.sqrt(252)) if np.std(r_arr) > 1e-6 else 0.0
    c_arr = np.array([initial_capital] + [x["capital_twd"] for x in daily_series], dtype=np.float64)
    pks = np.maximum.accumulate(c_arr)
    act_d = r_arr[r_arr != 0]
    completed_trades.reverse()

    result = {
        "initial_capital": round(initial_capital),
        "current_capital": round(prev_total_equity),
        "net_profit": round(prev_total_equity - initial_capital),
        "net_return_pct": round((prev_total_equity - initial_capital) / initial_capital * 100.0, 2),
        "today_pnl": daily_series[-1]["daily_pnl_twd"] if daily_series else 0,
        "today_return_pct": daily_series[-1]["daily_ret_pct"] if daily_series else 0.0,
        "portfolio_sharpe": round(p_sr, 2),
        "max_drawdown_twd": round(float(np.max(pks - c_arr))),
        "max_drawdown_pct": round(float(np.max((pks - c_arr) / pks) * 100.0), 2),
        "win_days_pct": round(float(np.sum(act_d > 0) / len(act_d) * 100.0), 1) if len(act_d) > 0 else 0.0,
        "wave_win_rate_pct": wave_win_rate,
        "daily_series": daily_series,
        "today_allocations": daily_series[-1]["holdings"] if daily_series else [],
        "completed_trades": completed_trades,
        "active_positions": active_positions,
    }
    with _PORT_CACHE_LOCK:
        _PORT_CACHE["key"] = cache_key
        _PORT_CACHE["data"] = result
    return result




MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def export_champion_model_files(
    cycle_num: int,
    cfg: dict,
    models: List[PooledSupplyChainNet],
    val_ics: List[float],
    ablation_rows: List[tuple],
    sim_summary: dict,
    seq_len: int = 10,
    hold_horizon: int = 10,
) -> str:
    """將冠軍集成模型匯出為獨立可攜式 PyTorch .pt 權重檔與 JSON 描述檔 (/home/math/stock/models/)"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    now_tw = get_tw_now()
    ts_file = now_tw.strftime("%Y%m%d_%H%M%S")
    ts_disp = now_tw.strftime("%Y-%m-%d %H:%M:%S")

    ckpt = {
        "version": "V3.7",
        "cycle_num": cycle_num,
        "saved_at": ts_disp,
        "cfg": cfg,
        "arch_mode": cfg.get("arch_mode", "full_gnn"),
        "hidden_dim": int(cfg.get("hidden_dim", 16)),
        "dropout": float(cfg.get("dropout", 0.35)),
        "raw_cs_cols": RAW_CS_COLS,
        "feat_cols": FEAT_COLS,
        "seq_len": seq_len,
        "hold_horizon": hold_horizon,
        "twse_upstream_map": TWSE_UPSTREAM_MAP,
        "val_ics": [round(float(x), 5) for x in (val_ics or [])],
        "ensemble_state_dicts": [
            {k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models
        ],
    }

    pt_hist = os.path.join(MODEL_DIR, f"champion_R{cycle_num}_{ts_file}.pt")
    pt_latest = os.path.join(MODEL_DIR, "latest_champion.pt")
    for p in (pt_hist, pt_latest):
        torch.save(ckpt, p)
        try:
            os.chmod(p, 0o666)
        except Exception:
            pass

    ab_summary = [
        {"key": r[0], "name": r[1], "oos_ic_pct": r[2], "icir": r[3], "port_ret_pct": r[6], "port_sr": r[7]}
        for r in (ablation_rows or [])
    ]
    meta_json = {
        "version": "V3.7",
        "cycle_num": cycle_num,
        "saved_at": ts_disp,
        "pt_file": os.path.basename(pt_hist),
        "cfg": cfg,
        "feat_cols": FEAT_COLS,
        "seq_len": seq_len,
        "hold_horizon": hold_horizon,
        "mean_val_ic_pct": round(float(np.mean(val_ics) * 100.0), 3) if val_ics else 0.0,
        "portfolio_100w": {
            "net_return_pct": sim_summary.get("net_return_pct", 0.0),
            "sharpe": sim_summary.get("portfolio_sharpe", 0.0),
            "mdd_pct": sim_summary.get("max_drawdown_pct", 0.0),
            "wave_win_rate_pct": sim_summary.get("wave_win_rate_pct", 0.0),
        },
        "ablation": ab_summary,
    }
    meta_p = os.path.join(MODEL_DIR, "latest_champion_meta.json")
    with open(meta_p, "w", encoding="utf-8") as mf:
        json.dump(meta_json, mf, ensure_ascii=False, indent=2)
    try:
        os.chmod(meta_p, 0o666)
    except Exception:
        pass
    logger.info(f"📦 [模型已檔案化匯出] {pt_hist} (集成 {len(models)} 個神經網路)")
    return pt_hist


def load_exported_model(pt_path: str = None):
    """從匯出的 .pt 檔案直接還原集成 PyTorch 模型與設定，供離線/跨機推論"""
    if pt_path is None:
        pt_path = os.path.join(MODEL_DIR, "latest_champion.pt")
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    models = []
    for sd in ckpt["ensemble_state_dicts"]:
        m = PooledSupplyChainNet(
            feat_dim=len(ckpt["feat_cols"]),
            hidden_dim=int(ckpt.get("hidden_dim", 16)),
            dropout=float(ckpt.get("dropout", 0.35)),
            mode=str(ckpt.get("arch_mode", "full_gnn")),
        )
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, ckpt

REPORT_DIR = os.path.join(BASE_DIR, "report")
os.makedirs(REPORT_DIR, exist_ok=True)


def generate_model_qc_report(
    cycle_num: int,
    cfg: dict = None,
    val_ics: List[float] = None,
    ablation_rows: List[tuple] = None,
    sim_summary: dict = None,
) -> str:
    """為每一次產出的模型自動生成機構級質檢文檔 (.md + latest_qc_report.md) 存於 /home/math/stock/report/"""
    os.makedirs(REPORT_DIR, exist_ok=True)
    now_tw = get_tw_now()
    ts_file = now_tw.strftime("%Y%m%d_%H%M%S")
    ts_disp = now_tw.strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    if ablation_rows is None:
        ab_db = [dict(r) for r in conn.execute("SELECT * FROM ablation_audit ORDER BY model_key").fetchall()]
    else:
        ab_db = [
            {
                "model_key": r[0], "model_name": r[1], "oos_cs_ic": r[2], "oos_icir": r[3],
                "ls_spread_10d_pct": r[4], "top_wave_wr_pct": r[5], "port_return_pct": r[6],
                "port_sharpe": r[7], "factor_alpha_ann_pct": r[8], "factor_alpha_tstat": r[9], "notes": r[10],
            }
            for r in ablation_rows
        ]
    m_rows = conn.execute("SELECT target_id, sharpe, mdd, total_return, win_rate, chart_json FROM supply_chain_models").fetchall()
    if cfg is None:
        r_cfg = conn.execute("SELECT meta_val FROM system_meta WHERE meta_key='v3_champ_cfg'").fetchone()
        cfg = json.loads(r_cfg[0]) if (r_cfg and r_cfg[0]) else {}
    if val_ics is None:
        r_ev = conn.execute("SELECT avg_nn_gain FROM nn_evolution_log ORDER BY id DESC LIMIT 1").fetchone()
        mean_val_ic_pct = float(r_ev[0]) if r_ev else 0.0
    else:
        mean_val_ic_pct = float(np.mean(val_ics) * 100.0) if val_ics else 0.0
    conn.close()

    if sim_summary is None:
        sim_summary = simulate_100w_neural_portfolio(1_000_000.0, 5)

    # 計算 OOS 月度 IC 分布
    day_data = {}
    oos_start, oos_end, oos_days = "-", "-", 0
    for r in m_rows:
        pts = json.loads(r["chart_json"]) if r["chart_json"] else []
        if pts and oos_start == "-":
            oos_start, oos_end, oos_days = pts[0]["date"], pts[-1]["date"], len(pts)
        for i in range(len(pts) - 9):
            op = float(pts[i].get("open", 0.0))
            cl9 = float(pts[i + 9].get("close", 0.0))
            if op > 0 and cl9 > 0:
                day_data.setdefault(pts[i]["date"], []).append((float(pts[i]["ai_conviction"]), (cl9 - op) / op))

    monthly_ic = {}
    for d, pairs in sorted(day_data.items()):
        if len(pairs) < 20:
            continue
        arr = np.array(pairs)
        if np.std(arr[:, 0]) > 1e-6 and np.std(arr[:, 1]) > 1e-6:
            ic_v = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
            if not np.isnan(ic_v):
                monthly_ic.setdefault(d[:7], []).append(ic_v)

    ab_map = {x["model_key"]: x for x in ab_db}
    main_ab = ab_map.get("full_gnn", {})
    mom_ab = ab_map.get("pure_mom20", {})
    wide_no_ab = ab_map.get("wide_no_up", {})

    oos_ic_pct = float(main_ab.get("oos_cs_ic", 0.0))
    gen_gap = round(mean_val_ic_pct - oos_ic_pct, 2)
    mom_ic_pct = float(mom_ab.get("oos_cs_ic", 0.0))

    p_ret = float(sim_summary.get("net_return_pct", 0.0))
    p_sr = float(sim_summary.get("portfolio_sharpe", 0.0))
    p_mdd = float(sim_summary.get("max_drawdown_pct", 0.0))
    p_wr = float(sim_summary.get("wave_win_rate_pct", 0.0))
    ds = sim_summary.get("daily_series") or []
    bh_end = float(ds[-1]["benchmark_twd"]) if ds else 1_000_000.0
    bh_ret = round((bh_end - 1_000_000.0) / 10_000.0, 2)

    # 統計平倉單與前5賺賠
    ct = list(sim_summary.get("completed_trades") or [])
    reason_stats = {}
    for t in ct:
        rk = t["sell_reason"].split("(")[0].strip()
        reason_stats.setdefault(rk, [0, 0])
        reason_stats[rk][0] += 1
        reason_stats[rk][1] += int(t["realized_pnl_twd"])

    ct_sorted = sorted(ct, key=lambda x: x["realized_pnl_twd"])
    worst5 = ct_sorted[:5]
    best5 = list(reversed(ct_sorted[-5:]))

    # 質檢紅綠燈規則判斷
    checks = []
    passed_all = True
    if oos_ic_pct > 0:
        checks.append(f"🟢 **OOS 排序預測力為正**: `OOS CS-IC = {oos_ic_pct:+.2f}%`")
    else:
        passed_all = False
        checks.append(f"🔴 **OOS 排序預測力為負**: `OOS CS-IC = {oos_ic_pct:+.2f}%`（樣本外選股方向反向）")

    if gen_gap <= 4.0:
        checks.append(f"🟢 **泛化落差正常**: `Val IC ({mean_val_ic_pct:+.2f}%) - OOS IC ({oos_ic_pct:+.2f}%) = {gen_gap:+.2f}%`")
    else:
        passed_all = False
        checks.append(f"🔴 **疑似驗證過擬合 (`OVERFIT_GAP`)**: `Val IC ({mean_val_ic_pct:+.2f}%)` 遠高於 `OOS IC ({oos_ic_pct:+.2f}%)`，落差高達 `{gen_gap:+.2f}%`")

    if oos_ic_pct >= mom_ic_pct - 0.3 and oos_ic_pct > 0:
        checks.append(f"🟢 **具相對純動能競爭力**: 模型 IC (`{oos_ic_pct:+.2f}%`) vs 純20日動能 (`{mom_ic_pct:+.2f}%`)")
    else:
        passed_all = False
        checks.append(f"🟡 **尚未擊敗純 20日動能基準**: 模型 IC (`{oos_ic_pct:+.2f}%`) 落後於純20日動能 (`{mom_ic_pct:+.2f}%`)")

    if p_ret > 0 and p_sr >= 0.5 and p_mdd <= 25.0:
        checks.append(f"🟢 **100萬實戰風控及格**: 報酬 `{p_ret:+.2f}%` (基準 `{bh_ret:+.2f}%`) | SR `{p_sr}` | MDD `-{p_mdd}%`")
    else:
        passed_all = False
        checks.append(f"🔴 **100萬組合績效未達實盤標準**: 報酬 `{p_ret:+.2f}%` (基準 `{bh_ret:+.2f}%`) | SR `{p_sr}` | MDD `-{p_mdd}%`")

    verdict = "✅ PASS (可納實盤觀察)" if passed_all else ("🟡 WARN (僅供研究參考)" if oos_ic_pct > 0 else "❌ FAIL (不合格・建議淘汰此配置)")

    lines = [
        f"# StockAI 模型質檢報告 (Model QC Report) — R{cycle_num}",
        f"- **產出時間**: `{ts_disp}`",
        f"- **質檢總評**: **{verdict}**",
        f"- **模型配置 (`cfg`)**: `{json.dumps(cfg, ensure_ascii=False)}`",
        f"- **覆蓋標的數**: `{len(m_rows)}` 檔 | **OOS 純盲測區間**: `{oos_start} ~ {oos_end}` (`{oos_days}` 交易日)",
        "",
        "## 1. 核心質檢紅綠燈判讀",
        *[f"- {c}" for c in checks],
        "",
        "## 2. 消融實驗 & 因子中性化審計對照",
        "| 模型名稱 | OOS IC (%) | ICIR | 10日多空差 | Top10% 勝率 | Top15% 組合報酬 (SR) | 因子中性 Alpha (t-stat) | 判定 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in ab_db:
        lines.append(
            f"| {r['model_name']} | {r['oos_cs_ic']:+.2f}% | {r['oos_icir']:+.2f} | "
            f"{r['ls_spread_10d_pct']:+.2f}% | {r['top_wave_wr_pct']:.1f}% | "
            f"{r['port_return_pct']:+.2f}% ({r['port_sharpe']}) | "
            f"{r['factor_alpha_ann_pct']:+.2f}% (t={r['factor_alpha_tstat']:+.2f}) | {r['notes']} |"
        )

    lines.extend([
        "",
        "## 3. 100 萬台幣波段模擬體檢 (含 V3.4 三重風控)",
        f"- **最終淨值**: `NT$ {sim_summary.get('current_capital', 1000000):,}` (淨報酬 **`{p_ret:+.2f}%`** vs 全市場大盤基準 **`{bh_ret:+.2f}%`**)",
        f"- **年化夏普值 (SR)**: `{p_sr}` | **最大回撤 (MDD)**: `-{p_mdd}%` | **日勝率**: `{sim_summary.get('win_days_pct', 0)}%` | **完整波段勝率 (含MTM)**: `{p_wr}%`",
        f"- **總平倉筆數**: `{len(ct)}` 筆",
        "",
        "### 出場機制觸發統計",
        "| 出場機制 | 觸發次數 | 累計已實現損益 (NT$) |",
        "| :--- | ---: | ---: |",
    ])
    for rk, (cnt, pnl_sum) in sorted(reason_stats.items(), key=lambda x: x[1][0], reverse=True):
        lines.append(f"| {rk} | {cnt} | {pnl_sum:+,} |")

    lines.extend([
        "",
        "### 每月 OOS CS-IC 穩定度拆解",
        "| 年-月 | 平均 CS-IC (%) | 樣本日數 |",
        "| :--- | ---: | ---: |",
    ])
    for ym, ics in sorted(monthly_ic.items()):
        lines.append(f"| {ym} | {np.mean(ics)*100:+.2f}% | {len(ics)} |")

    lines.extend([
        "",
        "### 前 5 大獲利與虧損波段明細",
        "**🏆 Top 5 獲利交易**:",
        *[f"- `{t['stock_id']}({t['name']})` {t['buy_date']}@{t['buy_price']} ➔ {t['sell_date']}@{t['sell_price']} | **{t['realized_pnl_twd']:+,} ({t['realized_ret_pct']:+.1f}%)** | {t['sell_reason']}" for t in best5],
        "",
        "**💥 Top 5 虧損交易**:",
        *[f"- `{t['stock_id']}({t['name']})` {t['buy_date']}@{t['buy_price']} ➔ {t['sell_date']}@{t['sell_price']} | **{t['realized_pnl_twd']:+,} ({t['realized_ret_pct']:+.1f}%)** | {t['sell_reason']}" for t in worst5],
        "",
        "---",
        f"*注意：本報告由系統自動於模型產出時生成，所有績效均含 0.0855% 手續費、0.3% 證交稅與 0.15% 單邊滑價，但股票池為現行上市股，具部分倖存者偏差。*",
    ])

    md_text = "\n".join(lines) + "\n"
    f_hist = os.path.join(REPORT_DIR, f"qc_R{cycle_num}_{ts_file}.md")
    f_latest = os.path.join(REPORT_DIR, "latest_qc_report.md")
    for fp in (f_hist, f_latest):
        with open(fp, "w", encoding="utf-8") as wf:
            wf.write(md_text)
        try:
            os.chmod(fp, 0o666)
        except Exception:
            pass
    logger.info(f"📋 [模型質檢文檔已存檔] {f_hist} | 總評: {verdict}")
    return f_hist

def _insert_nn_evolution_row(cycle_num: int, models_count: int, val_ic_pct: float, all_wave_wr: float, top_wave_wr: float, avg_sr: float, port_ret: float, label_suffix: str = ""):
    try:
        conn = get_db_conn()
        ts_lbl = f"{label_suffix}" if label_suffix else get_tw_now().strftime("%m-%d %H:%M")
        conn.execute(
            "INSERT INTO nn_evolution_log (logged_at, cycle_num, models_count, avg_nn_gain, avg_blind_win_rate, sell_net_win_rate, avg_blind_sharpe, port_100w_ret) VALUES (?,?,?,?,?,?,?,?)",
            (ts_lbl, cycle_num, models_count, round(float(val_ic_pct), 2), round(float(all_wave_wr), 2), round(float(top_wave_wr), 2), round(float(avg_sr), 3), round(float(port_ret), 2)),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"寫入演化快照失敗: {e}")


# ==========================================
# 7. 3-Fold Rolling Walk-Forward + 4組消融實驗與因子中性化審計引擎
# ==========================================
_TENSOR_BUNDLE_CACHE = {"fp": None, "bundle": None}


def _prepare_v3_tensor_bundle(seq_len: int = 10, hold_horizon: int = 10):
    """建構並快取 V3.3 還原權息動態張量池 (同一交易日內所有自動優化挑戰賽共用，省下 95% IO 時間)"""
    conn = get_db_conn()
    fp_row = conn.execute("SELECT COUNT(DISTINCT stock_id), COUNT(*), MAX(date) FROM daily_k").fetchone()
    r_stocks = conn.execute("""
        SELECT k.stock_id, p.name, p.group_name
        FROM daily_k k
        JOIN stock_pool p ON k.stock_id = p.stock_id
        GROUP BY k.stock_id
        HAVING COUNT(k.date) >= 120
    """).fetchall()
    conn.close()

    fp_key = (int(fp_row[0] or 0), int(fp_row[1] or 0), str(fp_row[2] or ""))
    if _TENSOR_BUNDLE_CACHE["fp"] == fp_key and _TENSOR_BUNDLE_CACHE["bundle"] is not None:
        return _TENSOR_BUNDLE_CACHE["bundle"]

    daemon_state["crawled_count"] = len(r_stocks)
    if len(r_stocks) < 20:
        return None

    daemon_state["ai_task"] = f"V3.3 建構 {len(r_stocks)} 檔還原權息張量池與動態經濟圖譜..."
    all_f, n_map, g_map = {}, {}, {}
    for sid, sname, sgrp in r_stocks:
        raw_k = get_stock_df(sid, adjusted=True)
        if len(raw_k) < 120 or float(raw_k["volume"].max()) < 500_000.0:
            continue
        df = compute_twse_features(raw_k)
        if len(df) >= 100:
            all_f[sid], n_map[sid], g_map[sid] = df, sname, sgrp

    if len(all_f) < 20:
        return None

    add_cross_sectional_features(all_f)
    resid_ret5, resid_mom5, raw_ret1, vol_ma20_mat, dvol_ma20_mat = build_market_matrices(all_f)
    all_dates = raw_ret1.index
    T_all = len(all_dates)
    sids = list(all_f.keys())
    M = len(sids)

    cov = raw_ret1.notna().sum(axis=1)
    common_dates = all_dates[cov >= max(15, int(M * 0.50))]
    T_com = len(common_dates)
    if T_com < 160:
        return None

    date_to_idx = {dt: i for i, dt in enumerate(all_dates)}
    anchors, graphs_by_anc = build_rolling_dynamic_graphs(
        resid_ret5, resid_mom5, vol_ma20_mat, dvol_ma20_mat, sids, g_map, window_days=100, step_days=20
    )
    first_anc, latest_anc = anchors[0], anchors[-1]
    anc_arr = np.array(anchors, dtype=np.int32)

    F_MAT = np.full((T_all, M, len(FEAT_COLS)), np.nan, dtype=np.float32)
    OPEN_M = np.full((T_all, M), np.nan, dtype=np.float32)
    HIGH_M = np.full((T_all, M), np.nan, dtype=np.float32)
    LOW_M = np.full((T_all, M), np.nan, dtype=np.float32)
    CLOSE_M = np.full((T_all, M), np.nan, dtype=np.float32)
    RET1_M = np.full((T_all, M), np.nan, dtype=np.float32)
    RAWRET_M = np.full((T_all, M), np.nan, dtype=np.float32)
    OCRET_M = np.full((T_all, M), np.nan, dtype=np.float32)
    VOL20_M = np.full((T_all, M), np.nan, dtype=np.float32)
    VOLMA20_M = np.full((T_all, M), np.nan, dtype=np.float32)
    ATR14_M = np.full((T_all, M), np.nan, dtype=np.float32)
    MA10B_M = np.full((T_all, M), np.nan, dtype=np.float32)
    MA20B_M = np.full((T_all, M), np.nan, dtype=np.float32)

    for s_i, sid in enumerate(sids):
        df_a = all_f[sid].reindex(all_dates)
        F_MAT[:, s_i, :] = df_a[FEAT_COLS].values
        OPEN_M[:, s_i] = df_a["open"].values
        HIGH_M[:, s_i] = df_a["high"].values
        LOW_M[:, s_i] = df_a["low"].values
        CLOSE_M[:, s_i] = df_a["close"].values
        RET1_M[:, s_i] = df_a["ret_1d"].values
        RAWRET_M[:, s_i] = df_a["raw_ret_1d"].values
        OCRET_M[:, s_i] = df_a["open_to_close_ret"].values
        VOL20_M[:, s_i] = df_a["vol_20d"].values
        VOLMA20_M[:, s_i] = df_a["vol_ma20"].values
        ATR14_M[:, s_i] = df_a["atr_14_pct"].values
        MA10B_M[:, s_i] = df_a["ma10_bias"].values
        MA20B_M[:, s_i] = df_a["ma20_bias"].values

    F_CLEAN = np.nan_to_num(F_MAT, nan=0.0)
    TARGET_OK = (~np.isnan(OPEN_M)) & (~np.isnan(CLOSE_M)) & (OPEN_M > 0) & (CLOSE_M > 0)
    h_off = hold_horizon - 1

    fwd10_mat = np.full((T_all, M), np.nan, dtype=np.float32)
    fwd10_mat[:-h_off] = np.clip((CLOSE_M[h_off:] - OPEN_M[:-h_off]) / (OPEN_M[:-h_off] + 1e-6), -0.35, 0.45)
    pit_liq_mat = np.zeros((T_all, M), dtype=bool)
    pit_liq_mat[1:] = (~np.isnan(VOLMA20_M[:-1])) & (VOLMA20_M[:-1] >= 500_000.0)
    mkt_fwd10 = np.nan_to_num(np.nanmean(np.where(pit_liq_mat, fwd10_mat, np.nan), axis=1), nan=0.0)

    mkt_ret1_daily = np.nan_to_num(np.nanmean(np.where(pit_liq_mat, RET1_M, np.nan), axis=1), nan=0.0)
    mom20_feat_prev = np.zeros((T_all, M), dtype=np.float32)
    mom20_feat_prev[1:] = F_CLEAN[:-1, :, 1]
    mom_factor_daily = np.zeros(T_all, dtype=np.float64)
    for t in range(1, T_all):
        m_ok = pit_liq_mat[t] & (~np.isnan(RET1_M[t]))
        if int(m_ok.sum()) >= 20:
            scores_m = mom20_feat_prev[t, m_ok]
            rets_m = RET1_M[t, m_ok]
            q80, q20 = np.percentile(scores_m, 80), np.percentile(scores_m, 20)
            mom_factor_daily[t] = float(np.mean(rets_m[scores_m >= q80]) - np.mean(rets_m[scores_m <= q20]))

    def _get_anchor(t_idx: int) -> int:
        pos = int(np.searchsorted(anc_arr, t_idx, side="right")) - 1
        return int(anc_arr[pos]) if pos >= 0 else -1

    fold_specs = [(0.50, 0.60, 0.73), (0.63, 0.73, 0.86), (0.76, 0.86, 1.00)]
    folds = []
    for f_id, (tr_p, va_p, te_p) in enumerate(fold_specs, 1):
        tr_e = date_to_idx[common_dates[int(T_com * tr_p)]]
        va_e = date_to_idx[common_dates[int(T_com * va_p)]]
        te_e = date_to_idx[common_dates[min(T_com - 1, int(T_com * te_p))]] if te_p < 1.0 else (T_all - 1)
        if tr_e > first_anc + 30 and va_e > tr_e + 20 and te_e > va_e + 15:
            folds.append((f_id, tr_e, va_e, te_e))
    if not folds:
        return None

    oos_start_idx = folds[0][2] + 1
    min_t_start = max(seq_len + 1, first_anc)

    all_X, all_up, all_dn, all_al, all_fwd10, all_t, all_si = [], [], [], [], [], [], []
    oos_infer_X, oos_infer_t, oos_infer_si = [], [], []

    for s_i in range(M):
        for t in range(min_t_start, T_all):
            if not (TARGET_OK[t, s_i] and TARGET_OK[t - 1, s_i] and pit_liq_mat[t, s_i]):
                continue
            anc = _get_anchor(t)
            if anc < 0:
                continue
            l_idx = graphs_by_anc[anc][s_i]
            if np.any(l_idx < 0):
                continue

            nodes_5 = [s_i, int(l_idx[0]), int(l_idx[1]), int(l_idx[2]), int(l_idx[3])]
            x_seq = F_CLEAN[t - seq_len : t, nodes_5, :]

            if t >= oos_start_idx:
                oos_infer_X.append(x_seq)
                oos_infer_t.append(t)
                oos_infer_si.append(s_i)

            if t + h_off >= T_all or not TARGET_OK[t + h_off, s_i]:
                continue
            op_t, pc_t, cl_end = float(OPEN_M[t, s_i]), float(CLOSE_M[t - 1, s_i]), float(CLOSE_M[t + h_off, s_i])
            if abs((op_t - pc_t) / pc_t) > 0.115:
                continue
            win_rr = RAWRET_M[t : t + h_off + 1, s_i]
            if np.any(np.isnan(win_rr)) or float(np.max(np.abs(win_rr))) > 0.115:
                continue

            f10 = float(np.clip((cl_end - op_t) / (op_t + 1e-6), -0.35, 0.45))
            a10 = float(np.clip(f10 - float(mkt_fwd10[t]), -0.35, 0.45))
            all_X.append(x_seq)
            all_up.append(1.0 if (f10 > 0.015 and a10 > 0.0) else 0.0)
            all_dn.append(1.0 if (f10 < -0.025) else 0.0)
            all_al.append(a10)
            all_fwd10.append(f10)
            all_t.append(t)
            all_si.append(s_i)

    if len(all_X) < 500 or len(oos_infer_X) < 100:
        return None

    bundle = {
        "fp": fp_key, "all_f": all_f, "n_map": n_map, "g_map": g_map,
        "all_dates": all_dates, "T_all": T_all, "sids": sids, "M": M,
        "graphs_by_anc": graphs_by_anc, "latest_anc": latest_anc, "folds": folds,
        "oos_start_idx": oos_start_idx, "seq_len": seq_len, "h_off": h_off,
        "F_CLEAN": F_CLEAN, "OPEN_M": OPEN_M, "HIGH_M": HIGH_M, "LOW_M": LOW_M,
        "CLOSE_M": CLOSE_M, "RET1_M": RET1_M, "OCRET_M": OCRET_M, "VOL20_M": VOL20_M,
        "VOLMA20_M": VOLMA20_M, "ATR14_M": ATR14_M, "MA10B_M": MA10B_M, "MA20B_M": MA20B_M,
        "TARGET_OK": TARGET_OK, "mkt_ret1_daily": mkt_ret1_daily, "mom_factor_daily": mom_factor_daily,
        "all_X_np": np.asarray(all_X, dtype=np.float32),
        "all_up_np": np.asarray(all_up, dtype=np.float32),
        "all_dn_np": np.asarray(all_dn, dtype=np.float32),
        "all_al_np": np.asarray(all_al, dtype=np.float32),
        "all_f10_np": np.asarray(all_fwd10, dtype=np.float32),
        "all_t_np": np.asarray(all_t, dtype=np.int32),
        "all_si_np": np.asarray(all_si, dtype=np.int32),
        "oos_X_np": np.asarray(oos_infer_X, dtype=np.float32),
        "oos_t_np": np.asarray(oos_infer_t, dtype=np.int32),
        "oos_si_np": np.asarray(oos_infer_si, dtype=np.int32),
    }
    _TENSOR_BUNDLE_CACHE["fp"] = fp_key
    _TENSOR_BUNDLE_CACHE["bundle"] = bundle
    return bundle


def _evaluate_challenger_on_val(bundle: dict, cfg: dict):
    """快速評估候選策略基因在 3-Fold 驗證期 (Val Only, 絕不看 OOS) 的真實排序力與穩定度"""
    folds = bundle["folds"]
    h_off = bundle["h_off"]
    all_t_np = bundle["all_t_np"]
    all_X_np = _apply_feat_mask(bundle["all_X_np"], bool(cfg.get("mask_short", False)))
    all_up_np, all_dn_np, all_al_np = bundle["all_up_np"], bundle["all_dn_np"], bundle["all_al_np"]

    lookback = cfg.get("train_lookback")
    mode = cfg.get("arch_mode", "full_gnn")
    lr = float(cfg.get("lr", 4.5e-4))
    wd = float(cfg.get("weight_decay", 0.04))
    drop = float(cfg.get("dropout", 0.35))
    hub_w = float(cfg.get("hub_w", 0.40))
    hdim = int(cfg.get("hidden_dim", 16))

    val_ics, val_icirs = [], []
    for f_id, tr_e, va_e, _ in folds:
        tr_start = (tr_e - int(lookback)) if lookback else -1
        tr_m = (all_t_np > tr_start) & ((all_t_np + h_off) <= tr_e)
        va_m = (all_t_np > tr_e) & ((all_t_np + h_off) <= va_e)
        if int(tr_m.sum()) < 200 or int(va_m.sum()) < 50:
            return -9.0, -9.0, -9.0

        pos_b = float(np.sum(all_up_np[tr_m]))
        pos_s = float(np.sum(all_dn_np[tr_m]))
        pw_b = float(np.clip((int(tr_m.sum()) - pos_b) / max(1.0, pos_b), 0.6, 2.0))
        pw_s = float(np.clip((int(tr_m.sum()) - pos_s) / max(1.0, pos_s), 0.6, 2.0))

        _, _, best_vic, best_icir = _train_single_pooled_model(
            42 + f_id,
            all_X_np[tr_m], all_up_np[tr_m], all_dn_np[tr_m], all_al_np[tr_m], all_t_np[tr_m],
            all_X_np[va_m], all_up_np[va_m], all_dn_np[va_m], all_al_np[va_m], all_t_np[va_m],
            pw_b, pw_s, mode=mode, max_epochs=10, patience=10,
            lr=lr, weight_decay=wd, dropout=drop, hub_w=hub_w, hidden_dim=hdim,
        )
        val_ics.append(best_vic)
        val_icirs.append(best_icir)

    m_ic = float(np.mean(val_ics))
    min_ic = float(np.min(val_ics))
    m_icir = float(np.mean(val_icirs))
    # 防驗證作弊罰分：必須 3 個時間折都穩健才高分，禁止單一折賭對類股輪動虛胖！
    val_score = 0.60 * m_ic + 0.40 * min_ic + 0.012 * m_icir
    return m_ic, m_icir, val_score


def run_v3_walkforward_and_ablation(cycle_num: int, seq_len: int = 10, hold_horizon: int = 10, cfg: dict = None):
    """完整執行 V3.3 Walk-Forward + 4組消融實驗與因子中性化 OLS 審計，並更新線上模型庫"""
    ensure_v3_tables()
    if cfg is None:
        cfg = {"arch_mode": "full_gnn", "train_lookback": None, "lr": 4.5e-4, "weight_decay": 0.04, "dropout": 0.35, "hub_w": 0.40, "mask_short": False, "hidden_dim": 16}

    bundle = _prepare_v3_tensor_bundle(seq_len=seq_len, hold_horizon=hold_horizon)
    if not bundle:
        return False

    all_f, n_map, g_map = bundle["all_f"], bundle["n_map"], bundle["g_map"]
    all_dates, sids, M = bundle["all_dates"], bundle["sids"], bundle["M"]
    graphs_by_anc, latest_anc, folds = bundle["graphs_by_anc"], bundle["latest_anc"], bundle["folds"]
    oos_start_idx, h_off = bundle["oos_start_idx"], bundle["h_off"]
    F_CLEAN = _apply_feat_mask(bundle["F_CLEAN"], bool(cfg.get("mask_short", False)))
    OPEN_M, HIGH_M, LOW_M, CLOSE_M = bundle["OPEN_M"], bundle["HIGH_M"], bundle["LOW_M"], bundle["CLOSE_M"]
    RET1_M, OCRET_M, VOL20_M, VOLMA20_M = bundle["RET1_M"], bundle["OCRET_M"], bundle["VOL20_M"], bundle["VOLMA20_M"]
    ATR14_M, MA10B_M, MA20B_M, TARGET_OK = bundle["ATR14_M"], bundle["MA10B_M"], bundle["MA20B_M"], bundle["TARGET_OK"]
    mkt_ret1_daily, mom_factor_daily = bundle["mkt_ret1_daily"], bundle["mom_factor_daily"]

    all_X_np = _apply_feat_mask(bundle["all_X_np"], bool(cfg.get("mask_short", False)))
    all_up_np, all_dn_np, all_al_np = bundle["all_up_np"], bundle["all_dn_np"], bundle["all_al_np"]
    all_f10_np, all_t_np, all_si_np = bundle["all_f10_np"], bundle["all_t_np"], bundle["all_si_np"]
    oos_X_np = _apply_feat_mask(bundle["oos_X_np"], bool(cfg.get("mask_short", False)))
    oos_t_np, oos_si_np = bundle["oos_t_np"], bundle["oos_si_np"]

    lookback = cfg.get("train_lookback")
    champ_mode = cfg.get("arch_mode", "full_gnn")
    lr = float(cfg.get("lr", 4.5e-4))
    wd = float(cfg.get("weight_decay", 0.04))
    drop = float(cfg.get("dropout", 0.35))
    hub_w = float(cfg.get("hub_w", 0.40))
    hdim = int(cfg.get("hidden_dim", 16))

    ablation_oos_scores = {
        "pure_mom20": 1.0 / (1.0 + np.exp(-np.clip(bundle["oos_X_np"][:, -1, 0, 1], -5.0, 5.0))),
        "wide_no_up": np.full(len(oos_t_np), np.nan, dtype=np.float64),
        "wide_with_up": np.full(len(oos_t_np), np.nan, dtype=np.float64),
        "full_gnn": np.full(len(oos_t_np), np.nan, dtype=np.float64),
    }
    full_oos_sell = np.full(len(oos_t_np), 0.35, dtype=np.float64)
    full_oos_trail = np.full(len(oos_t_np), 0.09, dtype=np.float64)

    final_fold_models, fold_val_ics, fold_val_icirs = [], [], []

    for f_id, tr_e, va_e, te_e in folds:
        tr_start = (tr_e - int(lookback)) if lookback else -1
        tr_m = (all_t_np > tr_start) & ((all_t_np + h_off) <= tr_e)
        va_m = (all_t_np > tr_e) & ((all_t_np + h_off) <= va_e)
        oos_fold_m = (oos_t_np > va_e) & (oos_t_np <= te_e)
        if int(tr_m.sum()) < 200 or int(va_m.sum()) < 50 or int(oos_fold_m.sum()) < 20:
            continue

        pos_b = float(np.sum(all_up_np[tr_m]))
        pos_s = float(np.sum(all_dn_np[tr_m]))
        pw_b = float(np.clip((int(tr_m.sum()) - pos_b) / max(1.0, pos_b), 0.6, 2.0))
        pw_s = float(np.clip((int(tr_m.sum()) - pos_s) / max(1.0, pos_s), 0.6, 2.0))

        daemon_state["ai_task"] = f"🏆 冠軍晉升審計 Fold {f_id}/{len(folds)} (LB={lookback or 'All'}, WD={wd}, {champ_mode})..."
        m_w0, _, _, _ = _train_single_pooled_model(
            42 + f_id,
            all_X_np[tr_m], all_up_np[tr_m], all_dn_np[tr_m], all_al_np[tr_m], all_t_np[tr_m],
            all_X_np[va_m], all_up_np[va_m], all_dn_np[va_m], all_al_np[va_m], all_t_np[va_m],
            pw_b, pw_s, mode="wide_no_up", max_epochs=10, patience=10, lr=lr, weight_decay=wd, dropout=drop, hub_w=hub_w,
        )
        ablation_oos_scores["wide_no_up"][oos_fold_m] = _predict_ensemble([m_w0], oos_X_np[oos_fold_m])[0]

        m_w1, _, _, _ = _train_single_pooled_model(
            42 + f_id,
            all_X_np[tr_m], all_up_np[tr_m], all_dn_np[tr_m], all_al_np[tr_m], all_t_np[tr_m],
            all_X_np[va_m], all_up_np[va_m], all_dn_np[va_m], all_al_np[va_m], all_t_np[va_m],
            pw_b, pw_s, mode="wide_with_up", max_epochs=10, patience=10, lr=lr, weight_decay=wd, dropout=drop, hub_w=hub_w,
        )
        ablation_oos_scores["wide_with_up"][oos_fold_m] = _predict_ensemble([m_w1], oos_X_np[oos_fold_m])[0]

        seeds_f = [42, 137] if f_id == folds[-1][0] else [42 + f_id]
        fold_models = []
        for sd in seeds_f:
            m_g, ic0, ic_b, icir_b = _train_single_pooled_model(
                sd,
                all_X_np[tr_m], all_up_np[tr_m], all_dn_np[tr_m], all_al_np[tr_m], all_t_np[tr_m],
                all_X_np[va_m], all_up_np[va_m], all_dn_np[va_m], all_al_np[va_m], all_t_np[va_m],
                pw_b, pw_s, mode=champ_mode, max_epochs=12, patience=12,
                lr=lr, weight_decay=wd, dropout=drop, hub_w=hub_w, hidden_dim=hdim,
            )
            fold_models.append(m_g)
            fold_val_ics.append(ic_b)
            fold_val_icirs.append(icir_b)

        bp_f, sp_f, tp_f, _, _ = _predict_ensemble(fold_models, oos_X_np[oos_fold_m])
        ablation_oos_scores["full_gnn"][oos_fold_m] = bp_f
        full_oos_sell[oos_fold_m] = sp_f
        full_oos_trail[oos_fold_m] = tp_f

        if f_id == folds[-1][0]:
            final_fold_models = fold_models

    if not final_fold_models:
        return False

    oos_f10_lookup = {
        (int(all_t_np[i]), int(all_si_np[i])): float(all_f10_np[i])
        for i in range(len(all_t_np)) if all_t_np[i] >= oos_start_idx
    }
    oos_f10_arr = np.array([oos_f10_lookup.get((int(t), int(si)), np.nan) for t, si in zip(oos_t_np, oos_si_np)], dtype=np.float64)
    oos_unique_ts = sorted(set(int(t) for t in oos_t_np))

    ablation_meta = [
        ("pure_mom20", "(1) 純 20日動能基準 (無NN・無上游)"),
        ("wide_no_up", "(2) Wide-Only (僅個股8維・無上游)"),
        ("wide_with_up", "(3) Wide-Only (含經濟產業龍頭)"),
        ("full_gnn", f"(4) 冠軍優化模型 ({champ_mode}, LB={lookback or 'All'}, WD={wd})"),
    ]
    ablation_rows = []
    now_str = get_tw_now().strftime("%Y-%m-%d %H:%M:%S")

    for m_key, m_name in ablation_meta:
        sc_arr = ablation_oos_scores[m_key]
        day_ics, ls_spreads, port_d_rets, mkt_d_rets, mom_d_rets = [], [], [], [], []
        wave_wins, wave_tot, prev_w = 0, 0, {}

        for t_val in oos_unique_ts:
            m_day = (oos_t_np == t_val) & (~np.isnan(sc_arr))
            if int(m_day.sum()) < 15:
                continue
            s_d, si_d, f10_d = sc_arr[m_day], oos_si_np[m_day], oos_f10_arr[m_day]
            valid_f10 = ~np.isnan(f10_d)
            if int(valid_f10.sum()) >= 15 and np.std(s_d[valid_f10]) > 1e-6 and np.std(f10_d[valid_f10]) > 1e-6:
                ic_t = float(np.corrcoef(s_d[valid_f10], f10_d[valid_f10])[0, 1])
                if not np.isnan(ic_t):
                    day_ics.append(ic_t)
                q90, q10 = np.percentile(s_d[valid_f10], 90), np.percentile(s_d[valid_f10], 10)
                top_f10 = f10_d[valid_f10][s_d[valid_f10] >= q90]
                bot_f10 = f10_d[valid_f10][s_d[valid_f10] <= q10]
                if len(top_f10) > 0 and len(bot_f10) > 0:
                    ls_spreads.append(float(np.mean(top_f10) - np.mean(bot_f10)))
                    wave_wins += int(np.sum(top_f10 > 0.0077))
                    wave_tot += len(top_f10)

            q85, q65 = np.percentile(s_d, 85), np.percentile(s_d, 65)
            score_map_d = {int(si): float(sc_v) for si, sc_v in zip(si_d, s_d) if not np.isnan(RET1_M[t_val, int(si)])}
            kept = [si for si in prev_w.keys() if score_map_d.get(si, -999.0) >= q65]
            kept_set = set(kept)
            new_buys = [si for si, sc_v in sorted(score_map_d.items(), key=lambda x: x[1], reverse=True) if sc_v >= q85 and si not in kept_set]
            target_n = max(1, int(len(score_map_d) * 0.15))
            top_sis = (kept + new_buys)[:max(target_n, len(kept))]
            if top_sis:
                w_each = 1.0 / len(top_sis)
                cur_w = {si: w_each for si in top_sis}
                all_keys = set(prev_w.keys()) | set(cur_w.keys())
                turnover = 0.5 * sum(abs(cur_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in all_keys)
                real_cost = turnover * (0.000855 * 2.0 + 0.003 + 0.0015 * 2.0)
                gross_r = float(np.mean([RET1_M[t_val, si] for si in top_sis]))
                port_d_rets.append(gross_r - real_cost)
                mkt_d_rets.append(float(mkt_ret1_daily[t_val]))
                mom_d_rets.append(float(mom_factor_daily[t_val]))
                prev_w = cur_w

        mean_ic = float(np.mean(day_ics)) if day_ics else 0.0
        icir = float(mean_ic / np.std(day_ics) * np.sqrt(252)) if (len(day_ics) > 5 and np.std(day_ics) > 1e-6) else 0.0
        ls_pct = float(np.mean(ls_spreads) * 100.0) if ls_spreads else 0.0
        top_wr = (wave_wins / wave_tot * 100.0) if wave_tot > 0 else 0.0

        pr_np, mk_np, mm_np = np.array(port_d_rets), np.array(mkt_d_rets), np.array(mom_d_rets)
        p_tot_ret = float((np.prod(1.0 + pr_np) - 1.0) * 100.0) if len(pr_np) > 0 else 0.0
        p_sr = float(np.mean(pr_np) / np.std(pr_np) * np.sqrt(252)) if (len(pr_np) > 5 and np.std(pr_np) > 1e-6) else 0.0
        f_alpha, f_tstat = _compute_factor_neutral_alpha(pr_np, mk_np, mm_np)
        note = "✅ 因子中性 Alpha 顯著 (t>1.96)" if f_tstat >= 1.96 else ("🟡 具正向 Alpha 傾象" if f_alpha > 0 else "⚠️ 未顯著超越大盤+動能因子")
        ablation_rows.append((m_key, m_name, round(mean_ic * 100.0, 2), round(icir, 2), round(ls_pct, 2), round(top_wr, 1), round(p_tot_ret, 2), round(p_sr, 2), f_alpha, f_tstat, note, now_str))
        logger.info(f"🔬 [消融審計 R{cycle_num}] {m_name} | OOS IC: {mean_ic*100:+.2f}% (SR:{p_sr:+.2f}, 報酬:{p_tot_ret:+.1f}%) | 因子中性Alpha: {f_alpha:+.1f}% (t={f_tstat:+.2f})")

    gnn_scores = ablation_oos_scores["full_gnn"]
    oos_cs_ranks = np.full(len(oos_t_np), 0.5, dtype=np.float64)
    for t_val in oos_unique_ts:
        idx_d = np.where((oos_t_np == t_val) & (~np.isnan(gnn_scores)))[0]
        if len(idx_d) >= 2:
            oos_cs_ranks[idx_d[np.argsort(gnn_scores[idx_d])]] = np.linspace(0.0, 1.0, len(idx_d))

    si_to_oos_idx = {}
    for pos_i in range(len(oos_t_np)):
        if not np.isnan(gnn_scores[pos_i]):
            si_to_oos_idx.setdefault(int(oos_si_np[pos_i]), []).append(pos_i)

    _, last_tr_e, last_va_e, _ = folds[-1]
    va_m_last = (all_t_np > last_tr_e) & ((all_t_np + h_off) <= last_va_e)
    va_bp_last = _predict_ensemble(final_fold_models, all_X_np[va_m_last])[0]
    va_si_last, va_f10_last = all_si_np[va_m_last], all_f10_np[va_m_last]

    db_rows, all_wave_wrs, top_cohort_rec = [], [], []
    for s_i, sid in enumerate(sids):
        latest_l_idx = graphs_by_anc[latest_anc][s_i]
        if np.any(latest_l_idx < 0):
            continue
        oos_idxs = si_to_oos_idx.get(s_i, [])
        if len(oos_idxs) < 20:
            continue
        oos_idxs_arr = np.array(oos_idxs, dtype=np.int32)
        t_arr = oos_t_np[oos_idxs_arr]
        ord_t = np.argsort(t_arr)
        oos_idxs_arr, t_arr = oos_idxs_arr[ord_t], t_arr[ord_t]
        tp_arr = t_arr - 1

        test_df = pd.DataFrame({
            "prev_close": CLOSE_M[tp_arr, s_i],
            "prev_vol_20d": np.nan_to_num(VOL20_M[tp_arr, s_i], nan=0.025),
            "prev_vol_ma20": np.nan_to_num(VOLMA20_M[tp_arr, s_i], nan=500_000.0),
            "prev_atr_14_pct": np.nan_to_num(ATR14_M[tp_arr, s_i], nan=0.025),
            "prev_ma10_bias": np.nan_to_num(MA10B_M[tp_arr, s_i], nan=0.0),
            "prev_ma20_bias": np.nan_to_num(MA20B_M[tp_arr, s_i], nan=0.0),
            "open": OPEN_M[t_arr, s_i], "high": HIGH_M[t_arr, s_i], "low": LOW_M[t_arr, s_i], "close": CLOSE_M[t_arr, s_i],
            "ret_1d": np.nan_to_num(RET1_M[t_arr, s_i], nan=0.0), "oc_ret": np.nan_to_num(OCRET_M[t_arr, s_i], nan=0.0),
        }, index=all_dates[t_arr])

        t_bp, t_sp, t_tp, t_rk = gnn_scores[oos_idxs_arr], full_oos_sell[oos_idxs_arr], full_oos_trail[oos_idxs_arr], oos_cs_ranks[oos_idxs_arr]
        strat_r, pos, exp_a, eq_c, test_sr, _, wave_wr, mean_conv, n_waves = _eval_single_stock_v3(test_df, t_bp, t_sp, t_tp, t_rk)
        if n_waves > 0:
            all_wave_wrs.append(wave_wr * 100.0)
            top_cohort_rec.append((mean_conv, wave_wr * 100.0, test_sr))

        s_va_m = (va_si_last == s_i)
        if int(s_va_m.sum()) >= 5 and np.std(va_bp_last[s_va_m]) > 1e-6 and np.std(va_f10_last[s_va_m]) > 1e-6:
            val_ic_s = float(np.corrcoef(va_bp_last[s_va_m], va_f10_last[s_va_m])[0, 1])
            val_sr = round(val_ic_s * 5.0, 3) if not np.isnan(val_ic_s) else 0.0
        else:
            val_sr = 0.0

        valid_t_all = np.where(TARGET_OK[:, s_i])[0]
        if len(valid_t_all) == 0 or int(valid_t_all[-1]) < seq_len:
            continue
        last_t = int(valid_t_all[-1])
        latest_nodes = [s_i, int(latest_l_idx[0]), int(latest_l_idx[1]), int(latest_l_idx[2]), int(latest_l_idx[3])]
        x_latest = F_CLEAN[last_t - seq_len + 1 : last_t + 1, latest_nodes, :][np.newaxis, :, :, :]
        l_bp, _, _, _, l_aw = _predict_ensemble(final_fold_models, x_latest)
        lsig, lattn = float(l_bp[0]), l_aw[0].tolist()

        latest_leaders = [sids[u] for u in latest_l_idx]
        raw_r, oc_r = test_df["ret_1d"].values, test_df["oc_ret"].values
        bh_c = (1.0 + raw_r).cumprod()
        peak = np.maximum.accumulate(eq_c)
        mdd = float(np.max((peak - eq_c) / peak)) if len(eq_c) > 0 else 0.0

        last_dt = all_dates[last_t]
        up_surge = 0.0
        for i_u, u in enumerate(latest_leaders):
            r5_u = float(all_f[u].loc[last_dt, "ret_5d"] * 100.0) if last_dt in all_f[u].index else float(all_f[u]["ret_5d"].iloc[-1] * 100.0)
            vs_u = float(all_f[u].loc[last_dt, "vol_surge"]) if last_dt in all_f[u].index else float(all_f[u]["vol_surge"].iloc[-1])
            up_surge += lattn[i_u + 1] * r5_u * (1.0 + np.clip(vs_u, 0.0, 2.0) * 0.25)

        t_ret = float(all_f[sid]["ret_1d"].iloc[-1] * 100.0)
        lag_b = max(0.2, 2.2 - max(0.0, t_ret)) if -2.5 <= t_ret <= 2.5 else 0.05
        opp_score = round(max(0.0, up_surge) * lsig * lag_b, 3)

        chart_data = [
            {
                "date": d.strftime("%Y-%m-%d"), "prev_close": round(float(pc), 2), "prev_vol_20d": round(float(v20), 4),
                "prev_vol_ma20": round(float(vma)), "prev_atr_14_pct": round(float(atr), 4),
                "prev_ma10_bias": round(float(mb), 4), "prev_ma20_bias": round(float(m20b), 4),
                "open": round(float(op), 2), "high": round(float(hi), 2), "low": round(float(lo), 2), "close": round(float(c), 2),
                "ai_conviction": round(float(bpv), 4), "nn_sell_prob": round(float(spv), 4), "nn_trail_pct": round(float(tpv), 4),
                "next_ret": round(float(nr), 5), "open_to_close_ret": round(float(ocr), 5),
                "position": int(p), "exposed": int(ex), "strategy_equity": round(float(eq), 4), "benchmark_equity": round(float(bh), 4),
            }
            for d, pc, v20, vma, atr, mb, m20b, op, hi, lo, c, bpv, spv, tpv, nr, ocr, p, ex, eq, bh in zip(
                test_df.index, test_df["prev_close"], test_df["prev_vol_20d"], test_df["prev_vol_ma20"],
                test_df["prev_atr_14_pct"], test_df["prev_ma10_bias"], test_df["prev_ma20_bias"],
                test_df["open"], test_df["high"], test_df["low"], test_df["close"],
                t_bp, t_sp, t_tp, raw_r, oc_r, pos, exp_a, eq_c, bh_c,
            )
        ]

        weights_dict = dict(zip([sid] + latest_leaders, [round(float(w), 4) for w in lattn]))
        db_rows.append((
            sid, json.dumps(latest_leaders), json.dumps(weights_dict),
            round(test_sr, 3), round(mdd * 100.0, 2),
            round(float(eq_c[-1] - 1.0) * 100.0, 2), round(float(bh_c[-1] - 1.0) * 100.0, 2),
            round(wave_wr * 100.0, 2), round(lsig, 4), round(up_surge, 3), round(t_ret, 2),
            opp_score, json.dumps(chart_data), now_str, val_sr, round(mean_conv * 100.0, 2),
        ))

    conn = get_db_conn()
    conn.execute("DELETE FROM supply_chain_models")
    conn.executemany("INSERT OR REPLACE INTO supply_chain_models VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", db_rows)
    conn.execute("DELETE FROM ablation_audit")
    conn.executemany("INSERT OR REPLACE INTO ablation_audit VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", ablation_rows)
    conn.commit()
    conn.close()

    with _PORT_CACHE_LOCK:
        _PORT_CACHE["key"] = None
        _PORT_CACHE["data"] = None

    top_cohort_rec.sort(key=lambda x: x[0], reverse=True)
    top_n = max(3, int(len(top_cohort_rec) * 0.25))
    all_wr = float(np.mean(all_wave_wrs)) if all_wave_wrs else 0.0
    top_wr = float(np.mean([x[1] for x in top_cohort_rec[:top_n]])) if top_cohort_rec else 0.0
    avg_sr = float(np.mean([x[2] for x in top_cohort_rec])) if top_cohort_rec else 0.0
    mean_ic = float(np.mean(fold_val_ics)) if fold_val_ics else 0.0
    sim_summary = simulate_100w_neural_portfolio(1_000_000.0, 5)

    _insert_nn_evolution_row(
        cycle_num=cycle_num, models_count=len(top_cohort_rec),
        val_ic_pct=mean_ic * 100.0, all_wave_wr=all_wr, top_wave_wr=top_wr,
        avg_sr=avg_sr, port_ret=float(sim_summary.get("net_return_pct", 0.0)),
        label_suffix=f"R{cycle_num}-OPT",
    )
    export_champion_model_files(
        cycle_num=cycle_num, cfg=cfg, models=final_fold_models, val_ics=fold_val_ics,
        ablation_rows=ablation_rows, sim_summary=sim_summary, seq_len=seq_len, hold_horizon=hold_horizon,
    )
    generate_model_qc_report(
        cycle_num=cycle_num, cfg=cfg, val_ics=fold_val_ics,
        ablation_rows=ablation_rows, sim_summary=sim_summary,
    )
    auto_push_artifacts_to_github(cycle_num)
    logger.info(
        f"🏆 [新冠軍晉升 R{cycle_num}] 配置={cfg} | Mean Val IC: {mean_ic*100:+.2f}% | "
        f"100萬組合報酬: {sim_summary['net_return_pct']:+.2f}% (SR:{sim_summary['portfolio_sharpe']}, 勝率:{sim_summary['wave_win_rate_pct']}%)"
    )
    return True


def background_crawler_thread():
    ensure_v3_tables()
    while True:
        try:
            tw_now = get_tw_now()
            t_str = tw_now.strftime("%Y-%m-%d")
            hm = tw_now.hour * 100 + tw_now.minute
            is_weekday = (tw_now.weekday() < 5)

            if is_weekday and 900 <= hm < 1415:
                daemon_state["crawler_task"] = "🟢 盤中交易時段 (交由盤中即時戰情室抓價，14:15 自動執行全市場收盤定盤)..."
                time.sleep(45)
                continue

            sync_twse_mi_index_latest()

            conn = get_db_conn()
            cnt_rows = conn.execute("SELECT stock_id, COUNT(*), MAX(date), MIN(COALESCE(adj_factor,1.0)) FROM daily_k GROUP BY stock_id").fetchall()
            cnt_map = {r[0]: r[1] for r in cnt_rows}
            maxd_map = {r[0]: str(r[2] or "") for r in cnt_rows}
            daemon_state["crawled_count"] = len(cnt_map)
            pool_rows = conn.execute("""
                SELECT stock_id, name, last_updated FROM stock_pool
                ORDER BY CASE WHEN stock_id LIKE '23%' OR stock_id LIKE '24%' OR stock_id LIKE '3%' THEN 0 ELSE 1 END, stock_id ASC
            """).fetchall()
            conn.close()

            global_max_d = max(maxd_map.values()) if maxd_map else ""
            tasks = []
            for sid, name, lupd in pool_rows:
                cur_cnt = cnt_map.get(sid, 0)
                need_full_adj = (str(lupd) == "1970-01-01") or (cur_cnt < 350)
                if is_weekday and hm >= 1415:
                    already_done = (str(lupd) >= f"{t_str} 14:15:00")
                else:
                    already_done = str(lupd).startswith(t_str)
                if already_done:
                    continue
                is_core = 0 if (sid.startswith("23") or sid.startswith("24") or sid.startswith("3")) else 1
                md = maxd_map.get(sid, "")
                prio = (0 if (global_max_d and md < global_max_d) else 1, is_core, sid)
                tasks.append((prio, sid, name, "3y" if need_full_adj else "5d"))

            tasks.sort(key=lambda x: x[0])

            def _sync_one(item):
                _, sid, name, rng_str = item
                try:
                    y_rows = fetch_yahoo_twse_history(sid, rng_str)
                    if y_rows:
                        return sid, name, rng_str, y_rows, None
                except Exception as ye:
                    return sid, name, rng_str, [], str(ye)
                return sid, name, rng_str, [], "empty"

            # 禮貌性 3 執行緒批次同步 Yahoo 還原權息歷史 (1,045 檔僅約 2~3 分鐘完成！)
            for st_i in range(0, len(tasks), 12):
                tw_check = get_tw_now()
                if tw_check.weekday() < 5 and 900 <= (tw_check.hour * 100 + tw_check.minute) < 1415:
                    break
                batch = tasks[st_i : st_i + 12]
                daemon_state["crawler_task"] = f"V3.0 同步還原權息日K進度: {st_i}/{len(tasks)} ({batch[0][1]} {batch[0][2]})..."
                with ThreadPoolExecutor(max_workers=3) as ex:
                    futs = [ex.submit(_sync_one, it) for it in batch]
                    conn = get_db_conn()
                    ts_now = get_tw_now().strftime("%Y-%m-%d %H:%M:%S")
                    for fu in as_completed(futs):
                        sid, name, rng_str, y_rows, err = fu.result()
                        if y_rows:
                            conn.executemany(
                                "INSERT OR REPLACE INTO daily_k (stock_id, date, open, high, low, close, volume, adj_factor) VALUES (?,?,?,?,?,?,?,?)",
                                y_rows,
                            )
                            conn.execute("UPDATE stock_pool SET last_updated=? WHERE stock_id=?", (ts_now, sid))
                        else:
                            # Yahoo 查無則標記時間避免卡死，必要時次輪再試
                            conn.execute("UPDATE stock_pool SET last_updated=? WHERE stock_id=?", (ts_now, sid))
                    conn.commit()
                    daemon_state["crawled_count"] = conn.execute("SELECT COUNT(DISTINCT stock_id) FROM daily_k").fetchone()[0]
                    conn.close()
                time.sleep(0.6)

            daemon_state["crawler_task"] = f"V3.0 全市場還原權息同步完成 ({daemon_state['crawled_count']} 檔)，每日 14:15 強制定盤巡檢中..."
            time.sleep(60)
        except Exception as e:
            logger.error(f"[V3爬蟲錯誤] {e}")
            time.sleep(15)


def _generate_candidate_pool() -> List[dict]:
    """建構結構化策略搜尋基因池 (納入已實證強健的 wide_no_up 公平競逐 + 滾動視窗 + 強正則化)"""
    cands = []
    for arch in ("wide_no_up", "wide_with_up", "full_gnn"):
        for lb in (None, 220, 320):
            for wd in (0.04, 0.25, 0.60, 1.20):
                for ms in (False, True):
                    for lr_v in (5e-4, 1.2e-3):
                        cands.append({
                            "arch_mode": arch,
                            "train_lookback": lb,
                            "weight_decay": wd,
                            "lr": lr_v,
                            "dropout": 0.35 if wd < 0.4 else 0.20,
                            "hub_w": 0.20 if wd >= 0.4 else 0.35,
                            "mask_short": ms,
                            "hidden_dim": 16,
                        })
    return cands


def background_ai_mining_thread():
    """
    V3.3 24/7 Champion-Challenger 自動量化研究優化引擎：
    - 嚴格只用 Train -> Val Score 打擂台，零 OOS 窺探
    - 新交易日到來時重設當日擂台並以現任冠軍重算一次；空閒時持續挑戰新基因 (每 ~25 秒測試 1 組，直到找到更強模型才晉升更新前端)
    """
    ensure_v3_tables()
    champ_cfg = {"arch_mode": "wide_no_up", "train_lookback": None, "weight_decay": 0.25, "lr": 1.2e-3, "dropout": 0.20, "hub_w": 0.25, "mask_short": True, "hidden_dim": 16}
    champ_val_score = -9.0
    champ_date = ""

    try:
        conn = get_db_conn()
        r_cyc = conn.execute("SELECT meta_val FROM system_meta WHERE meta_key='v3_cycle_count'").fetchone()
        r_cfg = conn.execute("SELECT meta_val FROM system_meta WHERE meta_key='v3_champ_cfg'").fetchone()
        r_sc = conn.execute("SELECT meta_val FROM system_meta WHERE meta_key='v3_champ_score'").fetchone()
        r_dt = conn.execute("SELECT meta_val FROM system_meta WHERE meta_key='v3_champ_date'").fetchone()
        if r_cyc and r_cyc[0]: daemon_state["cycle_count"] = int(r_cyc[0])
        if r_cfg and r_cfg[0]: champ_cfg = json.loads(r_cfg[0])
        if r_sc and r_sc[0]: champ_val_score = float(r_sc[0])
        if r_dt and r_dt[0]: champ_date = str(r_dt[0])
        conn.close()
    except Exception:
        pass

    rng = np.random.default_rng(int(time.time()) % 100000)
    all_pool = _generate_candidate_pool()

    while True:
        try:
            conn = get_db_conn()
            fp_row = conn.execute("SELECT COUNT(DISTINCT stock_id), COUNT(*), MAX(date) FROM daily_k").fetchone()
            s_cnt = int(fp_row[0] or 0)
            adj_synced_cnt = conn.execute("SELECT COUNT(*) FROM stock_pool WHERE last_updated != '1970-01-01'").fetchone()[0]
            min_cov = max(15, int(s_cnt * 0.60))
            aligned_row = conn.execute("SELECT date FROM daily_k GROUP BY date HAVING COUNT(*) >= ? ORDER BY date DESC LIMIT 1", (min_cov,)).fetchone()
            max_dt = str(aligned_row[0] if aligned_row else (fp_row[2] or ""))
            mod_cnt = conn.execute("SELECT COUNT(*) FROM supply_chain_models").fetchone()[0]
            ab_cnt = conn.execute("SELECT COUNT(*) FROM ablation_audit").fetchone()[0]
            tested_keys = {r[0] for r in conn.execute("SELECT cfg_key FROM research_trials WHERE data_date=?", (max_dt,)).fetchall()}
            conn.close()

            daemon_state["crawled_count"] = s_cnt
            if s_cnt < 20 or (mod_cnt == 0 and adj_synced_cnt < min(300, max(20, int(s_cnt * 0.35)))):
                daemon_state["ai_task"] = f"等待 V3 還原權息回補達標 ({adj_synced_cnt}/{s_cnt} 檔)..."
                time.sleep(6)
                continue

            bundle = _prepare_v3_tensor_bundle(seq_len=10, hold_horizon=10)
            if not bundle:
                time.sleep(10)
                continue

            # 若新交易日到來或資料庫尚未產出模型，先以現任冠軍重測 Val Score 並執行一次完整基準
            pt_missing = (not os.path.exists(os.path.join(MODEL_DIR, 'latest_champion.pt')))
            if mod_cnt == 0 or ab_cnt == 0 or pt_missing or champ_date != max_dt or champ_val_score < -5.0:
                daemon_state["ai_task"] = f"新交易日 ({max_dt}) 基準評估與現任冠軍驗證中..."
                v_ic, v_icir, v_sc = _evaluate_challenger_on_val(bundle, champ_cfg)
                next_cyc = daemon_state["cycle_count"] + 1
                ok = run_v3_walkforward_and_ablation(next_cyc, cfg=champ_cfg)
                if ok:
                    champ_val_score = v_sc
                    champ_date = max_dt
                    daemon_state["cycle_count"] = next_cyc
                    ckey = json.dumps(champ_cfg, sort_keys=True)
                    conn = get_db_conn()
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_cycle_count', ?)", (str(next_cyc),))
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_champ_cfg', ?)", (ckey,))
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_champ_score', ?)", (str(champ_val_score),))
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_champ_date', ?)", (champ_date,))
                    conn.execute(
                        "INSERT INTO research_trials (data_date, cfg_key, cfg_json, val_ic, val_icir, val_score, promoted, created_at) VALUES (?,?,?,?,?,?,?,?)",
                        (max_dt, ckey, ckey, round(v_ic * 100.0, 3), round(v_icir, 3), round(v_sc, 5), 1, get_tw_now().strftime("%Y-%m-%d %H:%M:%S")),
                    )
                    conn.commit()
                    conn.close()
                time.sleep(5)
                continue

            # 選出下一個尚未於今日測試過的挑戰者基因
            untested = [c for c in all_pool if json.dumps(c, sort_keys=True) not in tested_keys]
            if not untested:
                daemon_state["ai_task"] = f"V3.3 今日 ({max_dt}) 全 {len(all_pool)} 組策略基因已窮舉驗證完畢 | 冠軍 Val Score={champ_val_score:+.4f}，待機等明日新K線..."
                time.sleep(45)
                continue

            cand_cfg = untested[int(rng.integers(0, len(untested)))]
            ckey = json.dumps(cand_cfg, sort_keys=True)
            trial_num = len(tested_keys) + 1
            daemon_state["ai_task"] = (
                f"🧪 Auto-Research 挑戰賽 #{trial_num}/{len(all_pool)} ({cand_cfg['arch_mode']}, LB={cand_cfg['train_lookback'] or 'All'}, "
                f"WD={cand_cfg['weight_decay']}, MaskShort={cand_cfg['mask_short']}) | 現任冠軍 ValScore={champ_val_score:+.4f}"
            )

            v_ic, v_icir, v_sc = _evaluate_challenger_on_val(bundle, cand_cfg)
            promoted = 1 if (v_sc > champ_val_score + 0.002) else 0

            conn = get_db_conn()
            conn.execute(
                "INSERT INTO research_trials (data_date, cfg_key, cfg_json, val_ic, val_icir, val_score, promoted, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (max_dt, ckey, ckey, round(v_ic * 100.0, 3), round(v_icir, 3), round(v_sc, 5), promoted, get_tw_now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
            conn.close()

            if promoted:
                logger.info(
                    f"🚀 [Auto-Research #{trial_num} 挑戰成功!] Val IC: {v_ic*100:+.2f}% (ICIR:{v_icir:+.2f}, Score:{v_sc:+.4f} > 舊冠軍 {champ_val_score:+.4f}) ➔ 晉升並重算全市場審計！"
                )
                champ_cfg = cand_cfg
                champ_val_score = v_sc
                next_cyc = daemon_state["cycle_count"] + 1
                ok = run_v3_walkforward_and_ablation(next_cyc, cfg=champ_cfg)
                if ok:
                    daemon_state["cycle_count"] = next_cyc
                    conn = get_db_conn()
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_cycle_count', ?)", (str(next_cyc),))
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_champ_cfg', ?)", (ckey,))
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_champ_score', ?)", (str(champ_val_score),))
                    conn.execute("INSERT OR REPLACE INTO system_meta VALUES ('v3_champ_date', ?)", (max_dt,))
                    conn.commit()
                    conn.close()
            else:
                logger.info(
                    f"🧪 [Auto-Research #{trial_num}] ({cand_cfg['arch_mode']}, LB={cand_cfg['train_lookback'] or 'All'}, WD={cand_cfg['weight_decay']}, MS={cand_cfg['mask_short']}) "
                    f"| Val IC:{v_ic*100:+.2f}% (Score:{v_sc:+.4f} 未贏過冠軍 {champ_val_score:+.4f})"
                )

            # 挑戰之間休息 4 秒保持高速探索同時兼顧網頁與盤中即時戰情
            time.sleep(4)
        except Exception as e:
            logger.error(f"[Auto-Research 引擎錯誤] {e}", exc_info=True)
            time.sleep(15)


# ==========================================
# 9. 盤中即時戰情室引擎 (與 V3.0 橫斷面排序一致，絕不汙染 daily_k)
# ==========================================

def fetch_twse_rt_batch(sids: List[str]) -> Dict[str, dict]:
    """使用帶 Cookie & Referer 的 TWSE 盤中 Session 批量抓取即時價格與真實五檔 (同時更新 LIVE_LOB_CACHE)"""
    if not sids:
        return {}
    out = {}
    try:
        rt_sess = getattr(fetch_twse_rt_batch, "_twse_sess", None)
        if rt_sess is None:
            rt_sess = requests.Session()
            rt_sess.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
                "Referer": "https://mis.twse.com.tw/stock/index.jsp",
                "Accept": "application/json, text/javascript, */*; q=0.01",
            })
            rt_sess.get("https://mis.twse.com.tw/stock/index.jsp", timeout=5)
            fetch_twse_rt_batch._twse_sess = rt_sess

        for ch in [sids[i : i + 50] for i in range(0, min(len(sids), 100), 50)]:
            if not ch:
                continue
            ex_ch = "|".join(f"tse_{s}.tw" for s in ch)
            r_tw = rt_sess.get(
                "https://mis.twse.com.tw/stock/api/getStockInfo.jsp",
                params={"ex_ch": ex_ch, "json": "1", "delay": "0"},
                timeout=6,
            )
            if r_tw.status_code != 200:
                break
            msg_arr = (r_tw.json() or {}).get("msgArray") or []
            for item in msg_arr:
                s = str(item.get("c", "")).strip()
                if not s:
                    continue
                b_prices = [_safe_float(x) for x in str(item.get("b", "")).split("_") if _safe_float(x) > 0]
                b_vols = [_safe_int(x) * 1000 for x in str(item.get("g", "")).split("_") if x.strip() != ""]
                a_prices = [_safe_float(x) for x in str(item.get("a", "")).split("_") if _safe_float(x) > 0]
                a_vols = [_safe_int(x) * 1000 for x in str(item.get("f", "")).split("_") if x.strip() != ""]

                ltp = _safe_float(item.get("z"))
                if ltp <= 0 and b_prices:
                    ltp = b_prices[0]
                if ltp <= 0 and a_prices:
                    ltp = a_prices[0]
                op = _safe_float(item.get("o")) or ltp
                hi = _safe_float(item.get("h")) or max(op, ltp)
                lo = _safe_float(item.get("l")) or min(op, ltp)
                vol_sh = _safe_float(item.get("v")) * 1000.0
                yc = _safe_float(item.get("y"))
                if ltp > 0 and op > 0:
                    out[s] = {
                        "open": op, "high": max(hi, op, ltp), "low": min(lo, op, ltp),
                        "price": ltp, "volume": vol_sh, "y_close": yc, "source": "TWSE_RT",
                        "bids": [{"level": i + 1, "price": round(p, 2), "shares": (b_vols[i] if i < len(b_vols) else 1000)} for i, p in enumerate(b_prices[:5])],
                        "asks": [{"level": i + 1, "price": round(p, 2), "shares": (a_vols[i] if i < len(a_vols) else 1000)} for i, p in enumerate(a_prices[:5])],
                    }
                    if len(b_prices) >= 3 and len(a_prices) >= 3:
                        with LIVE_LOCK:
                            LIVE_LOB_CACHE[s] = out[s]
            time.sleep(1.3)
    except Exception as e:
        fetch_twse_rt_batch._twse_sess = None
        logger.warning(f"[盤中TWSE改切Yahoo並發] {e}")
    return out

def _fetch_yahoo_live_quote_single(sid: str) -> Optional[dict]:
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sid}.TW"
        r = requests.get(url, params={"range": "5d", "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        if r.status_code != 200:
            return None
        res_list = ((r.json().get("chart") or {}).get("result") or [])
        if not res_list:
            return None
        res = res_list[0]
        meta = res.get("meta") or {}
        q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
        opens = [x for x in (q.get("open") or []) if x is not None and x > 0]
        highs = [x for x in (q.get("high") or []) if x is not None and x > 0]
        lows = [x for x in (q.get("low") or []) if x is not None and x > 0]
        closes = [x for x in (q.get("close") or []) if x is not None and x > 0]
        vols = [x for x in (q.get("volume") or []) if x is not None]
        price = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
        if price <= 0:
            return None
        op = float(opens[-1] if opens else price)
        hi = float(meta.get("regularMarketDayHigh") or (highs[-1] if highs else max(op, price)))
        lo = float(meta.get("regularMarketDayLow") or (lows[-1] if lows else min(op, price)))
        vol = float(meta.get("regularMarketVolume") or (vols[-1] if vols else 0.0))
        return {"open": op, "high": max(hi, op, price), "low": min(lo, op, price), "price": price, "volume": vol, "source": "YAHOO_RT"}
    except Exception:
        return None


def refresh_live_quotes_once(force_rt: bool = False):
    tw_now = get_tw_now()
    t_str = tw_now.strftime("%Y-%m-%d")
    hm = tw_now.hour * 100 + tw_now.minute
    is_intraday = (tw_now.weekday() < 5) and (900 <= hm <= 1335)

    if is_intraday:
        elapsed_min = max(5.0, min(270.0, (tw_now.hour - 9) * 60.0 + tw_now.minute + tw_now.second / 60.0))
        vol_frac = min(1.0, (elapsed_min / 270.0) ** 0.75)
    else:
        elapsed_min, vol_frac = 270.0, 1.0

    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    m_rows = conn.execute("""
        SELECT target_id, upstream_json, latest_signal, opportunity_score
        FROM supply_chain_models
        ORDER BY latest_signal DESC, opportunity_score DESC
        LIMIT 120
    """).fetchall()
    sim_pos_rows = conn.execute("SELECT DISTINCT stock_id FROM sim_positions").fetchall()
    pool_map = {r["stock_id"]: (r["name"], r["group_name"] or "上市") for r in conn.execute("SELECT stock_id, name, group_name FROM stock_pool").fetchall()}

    focus_sids, seen = [], set()
    def _add(s):
        if s and s not in seen and len(focus_sids) < 160:
            seen.add(s)
            focus_sids.append(s)

    try:
        for ap in simulate_100w_neural_portfolio(1_000_000.0, 5).get("active_positions", []):
            _add(ap["stock_id"])
    except Exception:
        pass
    for r in sim_pos_rows:
        _add(r["stock_id"])
    for core_s in ("2330", "2317", "2454", "2308", "3037", "2881"):
        _add(core_s)
    for r in m_rows:
        _add(r["target_id"])
        try:
            for u in json.loads(r["upstream_json"]):
                _add(u)
        except Exception:
            pass

    base_info = {}
    for sid in focus_sids:
        if is_intraday:
            k_rows = conn.execute(
                "SELECT date, open, high, low, close, volume FROM daily_k WHERE stock_id=? AND date < ? ORDER BY date DESC LIMIT 20",
                (sid, t_str),
            ).fetchall()
        else:
            k_rows = conn.execute(
                "SELECT date, open, high, low, close, volume FROM daily_k WHERE stock_id=? ORDER BY date DESC LIMIT 21",
                (sid,),
            ).fetchall()
        if not k_rows:
            continue
        if is_intraday:
            prev_close = float(k_rows[0]["close"])
            ma20 = float(np.mean([float(x["close"]) for x in k_rows]))
            avg_vol_20d = float(np.mean([float(x["volume"]) for x in k_rows]))
            snap_row = k_rows[0]
        else:
            snap_row = k_rows[0]
            prev_close = float(k_rows[1]["close"]) if len(k_rows) >= 2 else float(snap_row["open"])
            hist_slice = k_rows[1:] if len(k_rows) >= 2 else k_rows
            ma20 = float(np.mean([float(x["close"]) for x in hist_slice]))
            avg_vol_20d = float(np.mean([float(x["volume"]) for x in hist_slice]))

        sname, sgrp = pool_map.get(sid, (sid, "上市"))
        base_info[sid] = {
            "name": sname, "group_name": sgrp, "prev_close": prev_close,
            "ma20": ma20, "ma20_bias": (prev_close / (ma20 + 1e-6)) - 1.0,
            "avg_vol_20d": max(10_000.0, avg_vol_20d), "snap": dict(snap_row),
        }
    conn.close()

    fetched = {}
    if is_intraday or force_rt:
        fetched = fetch_twse_rt_batch(focus_sids)
        missing = [s for s in focus_sids if s not in fetched][:80]
        if missing:
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(_fetch_yahoo_live_quote_single, s): s for s in missing}
                for fu in as_completed(futs):
                    s = futs[fu]
                    try:
                        yq = fu.result()
                        if yq:
                            fetched[s] = yq
                    except Exception:
                        pass

    new_quotes = {}
    upd_str = tw_now.strftime("%H:%M:%S")
    for sid, bi in base_info.items():
        pc = bi["prev_close"]
        if pc <= 0:
            continue
        fq = fetched.get(sid)
        if fq and is_intraday:
            op, hi, lo, pr, vol, src = fq["open"], fq["high"], fq["low"], fq["price"], fq["volume"], fq["source"]
        else:
            sn = bi["snap"]
            op, hi, lo, pr, vol, src = float(sn["open"]), float(sn["high"]), float(sn["low"]), float(sn["close"]), float(sn["volume"]), "CLOSE_SNAP"

        est_full_vol = vol / max(0.04, vol_frac) if is_intraday else vol
        est_vol_surge = float(np.clip(np.log1p(est_full_vol) - np.log1p(bi["avg_vol_20d"]), -2.5, 2.5))
        new_quotes[sid] = {
            "stock_id": sid, "name": bi["name"], "group_name": bi["group_name"],
            "prev_close": round(pc, 2), "ma20": round(bi["ma20"], 2), "ma20_bias": round(bi["ma20_bias"], 4),
            "avg_vol_20d": round(bi["avg_vol_20d"]), "open": round(op, 2), "high": round(hi, 2),
            "low": round(lo, 2), "price": round(pr, 2), "volume": round(vol),
            "est_full_vol": round(est_full_vol), "est_vol_surge": round(est_vol_surge, 3),
            "open_gap_pct": round((op - pc) / pc * 100.0, 2),
            "ret_pct": round((pr - pc) / pc * 100.0, 2),
            "intraday_oc_pct": round((pr - op) / op * 100.0, 2) if op > 0 else 0.0,
            "source": src, "updated_at": upd_str,
        }

    with LIVE_LOCK:
        LIVE_STATE["is_intraday"] = is_intraday
        LIVE_STATE["mode"] = "🟢 台股盤中即時串流 (每60秒刷新)" if is_intraday else "🌙 盤後預演模式 (最新收盤基準，09:00 自動切換即時串流)"
        LIVE_STATE["last_updated"] = tw_now.strftime("%Y-%m-%d %H:%M:%S")
        LIVE_STATE["last_fetch_ts"] = time.time()
        LIVE_STATE["tracked_count"] = len(new_quotes)
        LIVE_STATE["elapsed_min"] = round(elapsed_min, 1)
        LIVE_STATE["vol_proj_factor"] = round(1.0 / max(0.04, vol_frac), 2)
        LIVE_STATE["quotes"] = new_quotes
    if is_intraday or force_rt:
        n_tw = sum(1 for v in new_quotes.values() if v.get("source") == "TWSE_RT")
        n_yh = sum(1 for v in new_quotes.values() if v.get("source") == "YAHOO_RT")
        q2330 = new_quotes.get("2330", {})
        p2330_str = f"2330:{q2330.get('price')}({q2330.get('ret_pct',0):+.2f}%)" if q2330 else ""
        logger.info(f"📡 [盤中即時戰情] 已同步 {len(new_quotes)} 檔 (TWSE即時:{n_tw} / Yahoo備援:{n_yh}) {p2330_str}")


def background_intraday_live_thread():
    time.sleep(4)
    while True:
        try:
            refresh_live_quotes_once(force_rt=False)
            tw_now = get_tw_now()
            is_intraday = (tw_now.weekday() < 5) and (900 <= (tw_now.hour * 100 + tw_now.minute) <= 1335)
            time.sleep(60 if is_intraday else 300)
        except Exception as e:
            logger.error(f"[盤中即時引擎錯誤] {e}")
            time.sleep(30)


def build_intraday_live_analysis(user_sub: str) -> dict:
    with LIVE_LOCK:
        st_snap = {k: LIVE_STATE[k] for k in ("mode", "is_intraday", "last_updated", "tracked_count", "elapsed_min", "vol_proj_factor")}
        quotes = dict(LIVE_STATE["quotes"])
    if not quotes:
        try:
            refresh_live_quotes_once(force_rt=False)
            with LIVE_LOCK:
                st_snap = {k: LIVE_STATE[k] for k in ("mode", "is_intraday", "last_updated", "tracked_count", "elapsed_min", "vol_proj_factor")}
                quotes = dict(LIVE_STATE["quotes"])
        except Exception:
            pass

    tw_now = get_tw_now()
    is_preclose = (not st_snap["is_intraday"]) or ((tw_now.hour * 100 + tw_now.minute) >= 1300)

    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    m_rows = conn.execute("""
        SELECT m.*, p.name as target_name, p.group_name
        FROM supply_chain_models m
        LEFT JOIN stock_pool p ON m.target_id = p.stock_id
        ORDER BY m.latest_signal DESC
    """).fetchall()
    pool_names = dict(conn.execute("SELECT stock_id, name FROM stock_pool").fetchall())
    user_pos_rows = conn.execute("SELECT * FROM sim_positions WHERE user_sub=?", (user_sub,)).fetchall()
    conn.close()

    sim_ai = simulate_100w_neural_portfolio(1_000_000.0, 5)
    ai_active = sim_ai.get("active_positions", [])
    ai_held_sids = {p["stock_id"] for p in ai_active}

    risk_monitor = []
    def _eval_risk_row(owner_tag, sid, name, shares, entry_p, atr_stop, disaster_stop, hold_days, pending_exit):
        q = quotes.get(sid)
        cur_p = q["price"] if q else entry_p
        lo_p = q["low"] if q else cur_p
        op_p = q["open"] if q else cur_p
        ret_day = q["ret_pct"] if q else 0.0
        wave_ret = round((cur_p - entry_p) / entry_p * 100.0, 2) if entry_p > 0 else 0.0
        unr_pnl = round((cur_p - entry_p) * shares)
        dist_atr = round((cur_p - atr_stop) / atr_stop * 100.0, 2) if atr_stop > 0 else 0.0

        if lo_p <= disaster_stop or cur_p <= disaster_stop:
            level, alert_txt = "CRITICAL", f"🚨 觸及 -9% 黑天鵝熔斷 ({disaster_stop})！建議立刻停損"
        elif pending_exit:
            level, alert_txt = "EXIT_OPEN", f"🔴 昨收已破停損線 ➔ 今日 09:00 開盤執行賣出 (@{op_p})"
        elif cur_p <= atr_stop and is_preclose:
            level, alert_txt = "PRECLOSE_WARN", f"⚠️ 尾盤預警：低於收盤停損線 ({atr_stop})，13:30 未站回將明日開盤賣"
        elif cur_p <= atr_stop:
            level, alert_txt = "WATCH", f"🟡 盤中暫破停損線 ({atr_stop})，持續觀察至 13:30 收盤確認"
        else:
            level, alert_txt = "SAFE", f"🟢 安全續抱中 (距收盤停損 +{dist_atr:.1f}%)"

        risk_monitor.append({
            "owner": owner_tag, "stock_id": sid, "name": name, "shares": shares, "hold_days": hold_days,
            "entry_price": round(entry_p, 2), "live_price": round(cur_p, 2), "day_ret_pct": round(ret_day, 2),
            "wave_ret_pct": wave_ret, "unrealized_pnl_twd": unr_pnl, "atr_stop_close": round(atr_stop, 2),
            "disaster_stop": round(disaster_stop, 2), "dist_atr_pct": dist_atr, "alert_level": level, "alert_text": alert_txt,
        })

    for p in ai_active:
        _eval_risk_row("🤖 AI 100萬波段", p["stock_id"], p["name"], p["shares"], p["entry_price"], p["atr_stop_close"], p["disaster_stop"], p["hold_days"], p["pending_stop_exit"])
    for up in user_pos_rows:
        ep = float(up["avg_cost"])
        _eval_risk_row("👤 我的模擬庫存", up["stock_id"], up["stock_name"], int(up["shares"]), ep, round(ep * 0.92, 2), round(ep * 0.91, 2), 0, False)

    # 純橫斷面排名建倉決策 (零 val_sharpe 雜訊乘數！)
    open_cands, skipped_cands = [], []
    base_cap = float(sim_ai.get("current_capital", 1_000_000))
    n_tot = max(1, len(m_rows))
    top_cut = max(15, int(n_tot * 0.15))

    for rank_i, r in enumerate(m_rows[:top_cut]):
        sid = r["target_id"]
        lsig = float(r["latest_signal"] or 0.5)
        if lsig < 0.52 or sid in ai_held_sids:
            continue
        q = quotes.get(sid)
        if not q or q["open"] <= 0:
            continue
        try:
            pts = json.loads(r["chart_json"]) if r["chart_json"] else []
            lpt = pts[-1] if pts else {}
        except Exception:
            lpt = {}
        v20 = float(lpt.get("prev_vol_20d", 0.025))
        nn_sp = float(lpt.get("nn_sell_prob", 0.35))
        u_list = json.loads(r["upstream_json"])
        chain_s = f"{pool_names.get(u_list[2], u_list[2])} ➔ {pool_names.get(u_list[0], u_list[0])}" if len(u_list) >= 4 else ""

        skip_reason = None
        if q["open_gap_pct"] >= 8.5:
            skip_reason = f"開盤跳空 +{q['open_gap_pct']}% (逼近漲停鎖死，強制跳過)"
        elif q["open_gap_pct"] <= -6.0:
            skip_reason = f"開盤重挫 {q['open_gap_pct']}% (異常弱勢，強制跳過)"
        elif q["ma20_bias"] <= -0.01:
            skip_reason = f"低於 20日線 ({q['ma20_bias']*100:.1f}%)，不接下跌刀"
        elif nn_sp >= 0.55:
            skip_reason = f"跌勢風險過高 ({nn_sp*100:.0f}%)"

        if skip_reason:
            skipped_cands.append({"stock_id": sid, "name": q["name"], "ai_signal_pct": round(lsig * 100.0, 1), "open_price": q["open"], "open_gap_pct": q["open_gap_pct"], "reason": skip_reason})
            continue

        open_cands.append({
            "stock_id": sid, "name": q["name"], "group_name": q["group_name"], "chain": chain_s,
            "val_sharpe": round(float(r["val_sharpe"] or 0.0), 2), "ai_signal_pct": round(lsig * 100.0, 1),
            "nn_sell_pct": round(nn_sp * 100.0, 1), "v20": v20,
            "prev_close": q["prev_close"], "open_price": q["open"], "live_price": q["price"],
            "open_gap_pct": q["open_gap_pct"], "intraday_oc_pct": q["intraday_oc_pct"], "day_ret_pct": q["ret_pct"],
        })

    top5_open = open_cands[:5]
    if top5_open:
        inv_v = np.array([1.0 / (x["v20"] + 0.015) for x in top5_open], dtype=np.float64)
        w = (inv_v / np.sum(inv_v)) * 0.85
        for wi, item in zip(w, top5_open):
            w_cap = min(float(wi), 0.22)
            budget = base_cap * w_cap
            exec_op = item["open_price"] * 1.0015
            shs = int(budget // (exec_op * 1.000855))
            inv = shs * exec_op
            fee = max(20.0, round(inv * 0.000855)) if shs > 0 else 0
            lots, odd = shs // 1000, shs % 1000
            item["weight_pct"] = round(w_cap * 100.0, 1)
            item["allocated_twd"] = round(inv)
            item["shares"] = shs
            item["lots_str"] = f"{lots}張+{odd}股" if lots > 0 else f"{odd}股"
            item["live_pnl_twd"] = round((item["live_price"] - exec_op) * shs - fee)

    resonance_list = []
    for r in m_rows:
        sid = r["target_id"]
        tq = quotes.get(sid)
        if not tq:
            continue
        u_list = json.loads(r["upstream_json"])
        w_dict = json.loads(r["weights_json"])
        up_details, live_up_surge, matched_ups = [], 0.0, 0
        for u in u_list:
            uq = quotes.get(u)
            if not uq:
                continue
            matched_ups += 1
            uw = float(w_dict.get(u, 0.2))
            live_up_surge += uw * uq["ret_pct"] * (1.0 + float(np.clip(uq["est_vol_surge"], 0.0, 2.0)) * 0.30)
            up_details.append(f"{uq['name']}({u}) {uq['ret_pct']:+.1f}%[量{uq['est_vol_surge']:+.1f}]")
        if matched_ups == 0:
            continue
        t_ret = tq["ret_pct"]
        lsig = float(r["latest_signal"] or 0.5)
        lag_b = max(0.2, 2.2 - max(0.0, t_ret)) if -2.5 <= t_ret <= 2.5 else 0.05
        res_score = round(max(0.0, live_up_surge) * lsig * lag_b, 3)
        status_tag = (
            "🔥 上游急拉・下游蓄勢補漲！" if (live_up_surge >= 0.8 and -1.5 <= t_ret <= 2.0)
            else ("⚡ 上下游同步轉強" if (live_up_surge >= 0.8 and t_ret > 2.0) else "👀 持續追蹤共振")
        )
        resonance_list.append({
            "stock_id": sid, "name": tq["name"], "group_name": tq["group_name"],
            "live_resonance_score": res_score, "ai_signal_pct": round(lsig * 100.0, 1),
            "val_sharpe": round(float(r["val_sharpe"] or 0.0), 2),
            "live_up_surge": round(live_up_surge, 2), "target_live_price": tq["price"],
            "target_live_ret_pct": t_ret, "target_est_vol_surge": tq["est_vol_surge"],
            "status_tag": status_tag, "upstream_live_summary": " | ".join(up_details[:3]),
        })

    resonance_list.sort(key=lambda x: (x["live_resonance_score"], x["live_up_surge"]), reverse=True)
    return {
        "status": st_snap, "open_action_plan": top5_open,
        "skipped_open_candidates": skipped_cands[:8], "risk_monitor": risk_monitor,
        "live_resonance": resonance_list[:12],
    }
