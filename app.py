import os, socket, re, time, json, hmac, base64, hashlib, secrets, shutil, sqlite3, logging, threading, urllib.parse
from logging.handlers import TimedRotatingFileHandler
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional
from contextlib import asynccontextmanager

_orig_getaddrinfo = socket.getaddrinfo
_dns_cache = {}
_DNS_TTL = 300.0
def _cached_getaddrinfo(*args, **kwargs):
    now_t = time.time()
    cached = _dns_cache.get(args)
    if cached and (now_t - cached[1] < _DNS_TTL):
        return cached[0]
    res = _orig_getaddrinfo(*args, **kwargs)
    _dns_cache[args] = (res, now_t)
    return res
socket.getaddrinfo = _cached_getaddrinfo

import requests, ssl
from requests.adapters import HTTPAdapter

def _load_local_env():
    env_f = "/home/math/stock/.env"
    if os.path.exists(env_f):
        with open(env_f, "r", encoding="utf-8") as ef:
            for line in ef:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_local_env()
PINNED_SSO_SHA256 = "2dace6735a2b3e09ee10c4db5f88f17588ddf41456b3fd9c6128eee987a5cd2b"
SSO_USE_SYSTEM_CA = False

class _PinnedHTTPSAdapter(HTTPAdapter):
    """TLS 握手層 inline 憑證 SHA-256 指紋釘扎，徹底消除 TOCTOU 與 verify=False 漏洞"""
    def init_poolmanager(self, *args, **kwargs):
        if PINNED_SSO_SHA256:
            kwargs["assert_fingerprint"] = PINNED_SSO_SHA256
        return super().init_poolmanager(*args, **kwargs)

_sso_session = requests.Session()
if not SSO_USE_SYSTEM_CA:
    _sso_session.mount("https://sso.on4g.org", _PinnedHTTPSAdapter())
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import twstock
from twstock.stock import DATATUPLE, TWSEFetcher, TPEXFetcher
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse, StreamingResponse
import io, zipfile
from fastapi.middleware.cors import CORSMiddleware

# ==========================================
# 0. 修補 twstock 除息 / 除權 / note 欄位 Bug
# ==========================================
def _safe_float(val):
    if val is None: return 0.0
    s = str(val).replace(',', '').strip()
    if s in ('--', '---', '', '除息', '除權', '除權息'): return 0.0
    m = re.search(r'[-+]?\d*\.?\d+', s)
    return float(m.group(0)) if m and m.group(0) not in ('', '-', '+', '.') else 0.0

def _safe_int(val):
    return int(_safe_float(val))

def _patched_twse_convert(self, datum):
    date = datetime.strptime(self._convert_date(datum[0]), '%Y/%m/%d')
    fields = [date, _safe_int(datum[1]), _safe_int(datum[2]), _safe_float(datum[3]), _safe_float(datum[4]),
              _safe_float(datum[5]), _safe_float(datum[6]), _safe_float(datum[7]), _safe_int(datum[8]), ""]
    return DATATUPLE(*fields[:len(DATATUPLE._fields)])

def _patched_tpex_convert(self, datum):
    date = datetime.strptime(self._convert_date(datum[0]), '%Y/%m/%d')
    fields = [date, _safe_int(datum[1])*1000, _safe_int(datum[2])*1000, _safe_float(datum[3]), _safe_float(datum[4]),
              _safe_float(datum[5]), _safe_float(datum[6]), _safe_float(datum[7]), _safe_int(datum[8]), ""]
    return DATATUPLE(*fields[:len(DATATUPLE._fields)])

TWSEFetcher._make_datatuple = TWSEFetcher._convert_datum = _patched_twse_convert
TPEXFetcher._make_datatuple = TPEXFetcher._convert_datum = _patched_tpex_convert

# ==========================================
# 1. ON4G OAuth 2.0 / OIDC (PKCE S256 + 1m0s Cache)
# ==========================================
SSO_CONFIG = {
    "client_id": os.environ.get("ON4G_CLIENT_ID", "on4g_a6d611b6a5834024"),
    "client_secret": os.environ.get("ON4G_CLIENT_SECRET", ""),
    "discovery_url": "https://sso.on4g.org/.well-known/openid-configuration",
    "authorization_endpoint": "https://sso.on4g.org/oauth/authorize",
    "token_endpoint": "https://sso.on4g.org/oauth/token",
    "userinfo_endpoint": "https://sso.on4g.org/oauth/userinfo",
    "scopes": "openid profile email",
    "cache_ttl": 60.0
}

_oidc_cache = {"data": None, "fetched_at": 0.0}
_pkce_store = {}
SESSION_SECRET = hashlib.sha256(SSO_CONFIG["client_secret"].encode()).hexdigest()

def get_oidc_endpoints() -> Dict[str, str]:
    now = time.time()
    if _oidc_cache["data"] and (now - _oidc_cache["fetched_at"] < SSO_CONFIG["cache_ttl"]):
        return _oidc_cache["data"]
    try:
        r = _sso_session.get(SSO_CONFIG["discovery_url"], timeout=5, verify=SSO_USE_SYSTEM_CA)
        if r.status_code == 200:
            d = r.json()
            ep = {
                "authorization_endpoint": d.get("authorization_endpoint", SSO_CONFIG["authorization_endpoint"]),
                "token_endpoint": d.get("token_endpoint", SSO_CONFIG["token_endpoint"]),
                "userinfo_endpoint": d.get("userinfo_endpoint", SSO_CONFIG["userinfo_endpoint"])
            }
            _oidc_cache["data"] = ep
            _oidc_cache["fetched_at"] = now
            return ep
    except Exception:
        pass
    return SSO_CONFIG

def create_session_token(user_info: dict) -> str:
    payload = base64.urlsafe_b64encode(json.dumps(user_info).encode("utf-8")).decode("ascii")
    sig = hmac.new(SESSION_SECRET.encode("ascii"), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"

def get_current_user(request: Request) -> Optional[dict]:
    token = request.cookies.get("on4g_sso_session")
    if not token or "." not in token:
        return None
    try:
        payload, sig = token.rsplit(".", 1)
        expected = hmac.new(SESSION_SECRET.encode("ascii"), payload.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")).decode("utf-8"))
        return data if data.get("exp", 0) > time.time() else None
    except Exception:
        return None

def build_redirect_uri(request: Request, path: str = "/auth/callback") -> str:
    if os.environ.get("SSO_REDIRECT_URI"):
        return os.environ["SSO_REDIRECT_URI"]
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    host = request.headers.get("x-forwarded-host", request.headers.get("host", request.url.netloc))
    return f"{proto}://{host}{path}"

def start_oauth_redirect(request: Request, cb_path: str = "/auth/callback"):
    ep = get_oidc_endpoints()
    state = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    redirect_uri = build_redirect_uri(request, cb_path)

    _pkce_store[state] = {"verifier": verifier, "redirect_uri": redirect_uri, "ts": time.time()}
    for k in list(_pkce_store.keys()):
        if time.time() - _pkce_store[k]["ts"] > 600:
            _pkce_store.pop(k, None)

    params = {
        "response_type": "code",
        "client_id": SSO_CONFIG["client_id"],
        "redirect_uri": redirect_uri,
        "scope": SSO_CONFIG["scopes"],
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256"
    }
    logger.debug(f"[OAuth] 自動導向 ON4G SSO 驗證 (redirect_uri: {redirect_uri})")
    return RedirectResponse(f"{ep['authorization_endpoint']}?{urllib.parse.urlencode(params)}")

def complete_oauth_callback(request: Request, code: str, state: str):
    pkce = _pkce_store.pop(state, None) if state else None
    if pkce is None or (time.time() - pkce.get("ts", 0) > 600):
        logger.warning(f"🚨 [OAuth CSRF 攔截] 無效或已過期之 state 參數，已拒絕登入！")
        return HTMLResponse("<h3>安全驗證失敗 (OAuth State 無效或已過期，請重新登入)</h3><a href='/login'>重新登入</a>", status_code=400)
    redirect_uri = pkce["redirect_uri"]
    verifier = pkce["verifier"]
    ep = get_oidc_endpoints()

    try:
        payload = {
            "grant_type": "authorization_code",
            "client_id": SSO_CONFIG["client_id"],
            "client_secret": SSO_CONFIG["client_secret"],
            "code": code,
            "redirect_uri": redirect_uri
        }
        if verifier:
            payload["code_verifier"] = verifier

        tr = _sso_session.post(ep["token_endpoint"], data=payload, timeout=10, verify=SSO_USE_SYSTEM_CA)
        if tr.status_code != 200:
            # 備援：部分 OIDC 伺服器要求透過 HTTP Basic Auth 傳遞 client_id / client_secret
            tr = _sso_session.post(
                ep["token_endpoint"], data=payload,
                auth=(SSO_CONFIG["client_id"], SSO_CONFIG["client_secret"]), timeout=10, verify=SSO_USE_SYSTEM_CA
            )
        if tr.status_code != 200:
            return HTMLResponse(f"<h3>OAuth Token 交換失敗 ({tr.status_code})</h3><pre>{tr.text}</pre><a href='/login'>重試</a>", status_code=400)

        tdata = tr.json()
        access_token = tdata.get("access_token")
        user_info = {"sub": "on4g_user", "name": "ON4G 授權使用者", "email": ""}
        if access_token:
            ur = _sso_session.get(ep["userinfo_endpoint"], headers={"Authorization": f"Bearer {access_token}"}, timeout=8, verify=SSO_USE_SYSTEM_CA)
            if ur.status_code == 200:
                uj = ur.json()
                user_info["sub"] = uj.get("sub", "on4g_user")
                user_info["name"] = uj.get("name") or uj.get("preferred_username") or uj.get("email") or "ON4G 使用者"
                user_info["email"] = uj.get("email", "")

        user_info["exp"] = time.time() + 86400 * 7
        resp = RedirectResponse(url="/")
        resp.set_cookie(key="on4g_sso_session", value=create_session_token(user_info), httponly=True, max_age=86400*7, samesite="lax")
        logger.info(f"🔐 [OAuth登入成功] 使用者: {user_info['name']}")
        return resp
    except Exception as e:
        return HTMLResponse(f"<h3>OAuth 處理例外</h3><pre>{e}</pre><a href='/login'>重試</a>", status_code=400)

# ==========================================
# 2. 每日自動歸檔日誌與 SQLite 資料庫
# ==========================================
BASE_DIR = "/home/math/stock"
ARCHIVE_DIR = os.path.join(BASE_DIR, "archive")
os.makedirs(ARCHIVE_DIR, exist_ok=True)
DB_PATH = os.path.join(BASE_DIR, "stock.db")
LOG_PATH = os.path.join(BASE_DIR, "system.log")

def get_db_conn():
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def _archive_namer(default_name):
    return os.path.join(ARCHIVE_DIR, f"system_{default_name.split('.')[-1]}.log")

def _archive_rotator(source, dest):
    if os.path.exists(source):
        shutil.move(source, dest)
        try: os.chmod(dest, 0o777)
        except Exception: pass

log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
daily_handler = TimedRotatingFileHandler(LOG_PATH, when="midnight", interval=1, backupCount=365, encoding="utf-8")
daily_handler.suffix = "%Y-%m-%d"
daily_handler.namer = _archive_namer
daily_handler.rotator = _archive_rotator
daily_handler.setFormatter(log_formatter)

stream_handler = logging.StreamHandler()
stream_handler.setFormatter(log_formatter)
logging.basicConfig(level=logging.INFO, handlers=[daily_handler, stream_handler], force=True)
logger = logging.getLogger("StockAI")

def init_db():
    conn = get_db_conn()
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS stock_pool (stock_id TEXT PRIMARY KEY, name TEXT, group_name TEXT, last_updated TEXT)")
    try: c.execute("ALTER TABLE stock_pool ADD COLUMN group_name TEXT DEFAULT '上市'")
    except Exception: pass
    try: c.execute("ALTER TABLE supply_chain_models ADD COLUMN val_sharpe REAL DEFAULT 0.0")
    except Exception: pass
    try: c.execute("ALTER TABLE supply_chain_models ADD COLUMN nn_gain REAL DEFAULT 0.0")
    except Exception: pass
    c.execute("""CREATE TABLE IF NOT EXISTS nn_evolution_log (id INTEGER PRIMARY KEY AUTOINCREMENT, logged_at TEXT, cycle_num INTEGER, models_count INTEGER, avg_nn_gain REAL, avg_blind_win_rate REAL, sell_net_win_rate REAL, avg_blind_sharpe REAL, port_100w_ret REAL)""")
    c.execute("CREATE TABLE IF NOT EXISTS daily_k (stock_id TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL, PRIMARY KEY (stock_id, date))")
    c.execute("""CREATE TABLE IF NOT EXISTS supply_chain_models (
                    target_id TEXT PRIMARY KEY, upstream_json TEXT, weights_json TEXT,
                    sharpe REAL, mdd REAL, total_return REAL, bh_return REAL, win_rate REAL,
                    latest_signal REAL, upstream_surge REAL, target_today_ret REAL,
                    opportunity_score REAL, chart_json TEXT, updated_at TEXT, val_sharpe REAL DEFAULT 0.0, nn_gain REAL DEFAULT 0.0)""")
    twse_stocks = [
        (code, info.name, getattr(info, "group", "上市公司"), "1970-01-01")
        for code, info in twstock.codes.items()
        if info.market == "上市" and info.type == "股票" and len(code) == 4
    ]
    c.executemany("INSERT OR IGNORE INTO stock_pool (stock_id, name, group_name, last_updated) VALUES (?, ?, ?, ?)", twse_stocks)
    conn.commit()
    conn.close()

def get_stock_df(stock_id: str) -> pd.DataFrame:
    conn = get_db_conn()
    df = pd.read_sql_query("SELECT date, open, high, low, close, volume FROM daily_k WHERE stock_id = ? ORDER BY date ASC", conn, params=(stock_id,))
    conn.close()
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df.set_index("date", inplace=True)
    return df

# ==========================================
# 3~5. 匯入獨立模組化 V3.0 機構級量化引擎 (/home/math/stock/quant_engine.py)
# ==========================================
import quant_engine as qe
from quant_engine import (
    TW_TZ, get_tw_now, get_stock_df, daemon_state,
    LIVE_LOCK, LIVE_STATE, refresh_live_quotes_once,
    build_intraday_live_analysis, simulate_100w_neural_portfolio,
    background_crawler_thread, background_ai_mining_thread,
    background_intraday_live_thread, ensure_v3_tables,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    ensure_v3_tables()
    threading.Thread(target=background_crawler_thread, daemon=True).start()
    threading.Thread(target=background_ai_mining_thread, daemon=True).start()
    threading.Thread(target=background_intraday_live_thread, daemon=True).start()
    logger.info("🚀 24/7 全市場上市股雙引擎 (純 OAuth 自動登入 + 100萬本金開盤模擬) 已正式啟動！")
    yield

app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ==========================================
# 7. 嚴謹限價委託簿 (LOB) 佇列排隊等待與撮合模擬引擎
# ==========================================
def get_twse_tick_size(price: float) -> float:
    """台股法定升降單位 (Tick Size)"""
    if price < 10: return 0.01
    if price < 50: return 0.05
    if price < 100: return 0.1
    if price < 500: return 0.5
    if price < 1000: return 1.0
    return 5.0

def init_sim_tables():
    conn = get_db_conn()
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS sim_accounts (
                    user_sub TEXT PRIMARY KEY,
                    cash_twd REAL,
                    realized_pnl_twd REAL,
                    updated_at TEXT,
                    user_name TEXT DEFAULT 'ON4G交易員'
                )""")
    c.execute("""CREATE TABLE IF NOT EXISTS sim_positions (
                    user_sub TEXT,
                    stock_id TEXT,
                    stock_name TEXT,
                    shares INTEGER,
                    avg_cost REAL,
                    PRIMARY KEY (user_sub, stock_id)
                )""")
    c.execute("""CREATE TABLE IF NOT EXISTS sim_orders (
                    order_id TEXT PRIMARY KEY,
                    user_sub TEXT,
                    stock_id TEXT,
                    stock_name TEXT,
                    side TEXT,
                    order_type TEXT,
                    order_price REAL,
                    order_shares INTEGER,
                    filled_shares INTEGER,
                    avg_fill_price REAL,
                    initial_queue_shares INTEGER,
                    rem_queue_shares INTEGER,
                    outflow_rate_per_sec REAL,
                    elapsed_sec INTEGER,
                    est_rem_sec INTEGER,
                    slippage_bps REAL,
                    fee_tax_twd REAL,
                    status TEXT,
                    note TEXT,
                    created_at TEXT
                )""")
    conn.commit()
    conn.close()

init_sim_tables()

def get_stock_lob_5levels(stock_id: str) -> dict:
    """取得台股五檔委託簿 (優先讀取 twstock.realtime 真實五檔佇列量，盤後或無資料時依 20 日均量與法定 Tick Size 重建微觀佇列)"""
    conn = get_db_conn()
    row = conn.execute("SELECT name FROM stock_pool WHERE stock_id=?", (stock_id,)).fetchone()
    sname = row[0] if row else stock_id
    k_rows = conn.execute("SELECT close, volume FROM daily_k WHERE stock_id=? ORDER BY date DESC LIMIT 20", (stock_id,)).fetchall()
    conn.close()

    last_close = float(k_rows[0][0]) if k_rows else 100.0
    avg_daily_vol_shares = float(np.mean([r[1] for r in k_rows])) if k_rows else 2_000_000.0
    tick = get_twse_tick_size(last_close)

    # 優先使用即時 TWSE 五檔快取或現抓即時五檔 (淘汰易被 104 斷線的 twstock.realtime.get)
    try:
        tw_now = get_tw_now()
        is_rt_hrs = (tw_now.weekday() < 5) and (900 <= (tw_now.hour * 100 + tw_now.minute) <= 1335)
        with LIVE_LOCK:
            cached_lob = qe.LIVE_LOB_CACHE.get(stock_id)
        if is_rt_hrs and not cached_lob:
            res_map = qe.fetch_twse_rt_batch([stock_id])
            cached_lob = res_map.get(stock_id)
        if cached_lob and len(cached_lob.get("bids", [])) >= 3 and len(cached_lob.get("asks", [])) >= 3:
            ltp = float(cached_lob["price"])
            return {
                "stock_id": stock_id, "name": sname, "last_price": ltp,
                "tick_size": get_twse_tick_size(ltp),
                "avg_sec_outflow": max(100.0, avg_daily_vol_shares / 16200.0),
                "bids": cached_lob["bids"],
                "asks": cached_lob["asks"],
            }
    except Exception:
        pass

    # 依微觀結構理論建立寫實五檔佇列深度 (每檔佇列量約為日均量之 0.6% ~ 1.8%)
    base_q = max(2000, int((avg_daily_vol_shares * 0.008) // 1000 * 1000))
    bids, asks = [], []
    for lv in range(1, 6):
        bp = round(last_close - (lv - 1) * tick, 2)
        ap = round(last_close + lv * tick, 2)
        # 佇列深度隨檔位呈 Gamma 分佈
        q_b = int(base_q * (1.0 + 0.35 * lv + 0.1 * ((int(last_close * 100) + lv) % 5)))
        q_a = int(base_q * (1.0 + 0.35 * lv + 0.1 * ((int(last_close * 100) + lv * 2) % 5)))
        bids.append({"level": lv, "price": bp, "shares": q_b})
        asks.append({"level": lv, "price": ap, "shares": q_a})

    return {
        "stock_id": stock_id, "name": sname, "last_price": last_close, "tick_size": tick,
        "avg_sec_outflow": max(150.0, avg_daily_vol_shares / 16200.0),
        "bids": bids, "asks": asks
    }

def ensure_user_account(user_sub: str, user_name: str = 'ON4G交易員'):
    conn = get_db_conn()
    row = conn.execute("SELECT cash_twd FROM sim_accounts WHERE user_sub=?", (user_sub,)).fetchone()
    if not row:
        try: conn.execute("ALTER TABLE sim_accounts ADD COLUMN user_name TEXT DEFAULT 'ON4G交易員'")
        except Exception: pass
        conn.execute("INSERT INTO sim_accounts (user_sub, cash_twd, realized_pnl_twd, updated_at, user_name) VALUES (?, ?, ?, ?, ?)",
                     (user_sub, 1_000_000.0, 0.0, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), user_name))
        conn.commit()
    conn.close()

def settle_filled_order(conn, o: dict, new_fill_shares: int, fill_price: float):
    """結算成交股數、更新持倉成本與扣除台股手續費 (0.1425%*0.6, 最低20元) 與賣出證交稅 (0.3%)"""
    u_sub = o["user_sub"]
    sid = o["stock_id"]
    sname = o["stock_name"]
    gross_twd = new_fill_shares * fill_price
    fee = max(20.0, round(gross_twd * 0.001425 * 0.6))
    tax = round(gross_twd * 0.003) if o["side"] == "SELL" else 0.0

    pos = conn.execute("SELECT shares, avg_cost FROM sim_positions WHERE user_sub=? AND stock_id=?", (u_sub, sid)).fetchone()
    curr_shares = int(pos[0]) if pos else 0
    curr_cost = float(pos[1]) if pos else 0.0

    if o["side"] == "BUY":
        total_sh = curr_shares + new_fill_shares
        new_avg_cost = ((curr_shares * curr_cost) + gross_twd + fee) / total_sh
        conn.execute("INSERT OR REPLACE INTO sim_positions VALUES (?, ?, ?, ?, ?)",
                     (u_sub, sid, sname, total_sh, round(new_avg_cost, 2)))
    else:
        rem_sh = max(0, curr_shares - new_fill_shares)
        realized = (fill_price - curr_cost) * new_fill_shares - fee - tax
        conn.execute("UPDATE sim_accounts SET cash_twd = cash_twd + ?, realized_pnl_twd = realized_pnl_twd + ? WHERE user_sub=?",
                     (gross_twd - fee - tax, realized, u_sub))
        if rem_sh == 0:
            conn.execute("DELETE FROM sim_positions WHERE user_sub=? AND stock_id=?", (u_sub, sid))
        else:
            conn.execute("UPDATE sim_positions SET shares=? WHERE user_sub=? AND stock_id=?", (rem_sh, u_sub, sid))

LOB_SIM_MID = {}
LOB_LIVE_SYNC_TS = {}

def lob_queue_matching_daemon():
    """
    V3.9 買賣雙向嚴格價格優先 + 排隊熱點單「每 5 秒」真實盤中查價引擎：
    - 只要有 QUEUED/PARTIAL 掛單，盤中每 5 秒集中 1 次請求同步最新真實價格 (安全不撞 TWSE 限流)
    - BUY 限價 < sim_bid1 (買價偏低/漲上去) -> 0 成交，顯示買不到
    - SELL 限價 > sim_ask1 (賣太高沒人買) -> 0 成交，顯示掛賣太高沒人買
    """
    rng = np.random.default_rng()
    last_hot_poll = 0.0
    while True:
        try:
            conn = get_db_conn()
            conn.row_factory = sqlite3.Row
            active_orders = conn.execute(
                "SELECT * FROM sim_orders WHERE status IN ('QUEUED', 'PARTIAL')"
            ).fetchall()

            tw_now = get_tw_now()
            is_rt = (tw_now.weekday() < 5) and (900 <= (tw_now.hour * 100 + tw_now.minute) <= 1335)

            # 熱點 5 秒極速查價：僅針對目前正在排隊的 1~10 檔股票，每 5 秒向證交所抓 1 次最新真實價
            hot_sids = list(dict.fromkeys([r["stock_id"] for r in active_orders]))[:10]
            if is_rt and hot_sids and (time.time() - last_hot_poll >= 5.0):
                last_hot_poll = time.time()
                try:
                    rt_hot = qe.fetch_twse_rt_batch(hot_sids)
                    if rt_hot:
                        now_ts = time.time()
                        with LIVE_LOCK:
                            for hs, hq in rt_hot.items():
                                if hs in LIVE_STATE["quotes"]:
                                    LIVE_STATE["quotes"][hs]["price"] = hq["price"]
                                    LIVE_STATE["quotes"][hs]["open"] = hq["open"]
                                    LIVE_STATE["quotes"][hs]["high"] = hq["high"]
                                    LIVE_STATE["quotes"][hs]["low"] = hq["low"]
                                LIVE_STATE["last_fetch_ts"] = now_ts
                except Exception:
                    pass

            with LIVE_LOCK:
                live_quotes = dict(LIVE_STATE.get("quotes", {}))
                live_ts = float(LIVE_STATE.get("last_fetch_ts", 0.0))

            updated_mids = set()
            for r in active_orders:
                o = dict(r)
                sid = o["stock_id"]
                ord_p = float(o["avg_fill_price"])
                tick = get_twse_tick_size(ord_p)

                lq = live_quotes.get(sid)
                if sid not in LOB_SIM_MID:
                    if lq and float(lq.get("price", 0)) > 0:
                        LOB_SIM_MID[sid] = float(lq["price"])
                    else:
                        kr = conn.execute("SELECT close FROM daily_k WHERE stock_id=? ORDER BY date DESC LIMIT 1", (sid,)).fetchone()
                        LOB_SIM_MID[sid] = float(kr[0]) if kr else ord_p

                if sid not in updated_mids:
                    if is_rt and lq and float(lq.get("price", 0)) > 0 and LOB_LIVE_SYNC_TS.get(sid, 0.0) != live_ts:
                        LOB_SIM_MID[sid] = float(lq["price"])
                        LOB_LIVE_SYNC_TS[sid] = live_ts
                    elif not is_rt:
                        step_r = float(rng.normal(0.0, 0.0005))
                        LOB_SIM_MID[sid] = max(tick, round(LOB_SIM_MID[sid] * (1.0 + step_r), 2))
                    updated_mids.add(sid)

                sim_bid1 = LOB_SIM_MID[sid]
                sim_ask1 = round(sim_bid1 + get_twse_tick_size(sim_bid1), 2)
                elapsed = int(o["elapsed_sec"]) + 1
                rem_q = int(o["rem_queue_shares"])
                base_rate = float(o["outflow_rate_per_sec"])
                unfilled = int(o["order_shares"]) - int(o["filled_shares"])

                if o["order_type"] == "MARKET":
                    eff_rate = base_rate * 2.5
                    dist_ticks = 0.0
                    delta_outflow = int(rng.poisson(max(100.0, eff_rate)))
                    can_fill = True
                else:
                    # 買單對標 sim_bid1，賣單對標 sim_ask1：偏離 > 0.25 檔代表買太低或賣太高 -> 嚴格 0 成交！
                    if o["side"] == "BUY":
                        dist_ticks = (sim_bid1 - ord_p) / tick
                    else:
                        dist_ticks = (ord_p - sim_ask1) / tick

                    if dist_ticks > 0.25:
                        can_fill = False
                        eff_rate = 0.0
                        delta_outflow = 0
                    elif dist_ticks <= -0.25:
                        can_fill = True
                        eff_rate = base_rate * (2.2 + min(4.0, abs(dist_ticks)))
                        delta_outflow = int(rng.poisson(max(100.0, eff_rate)))
                    else:
                        can_fill = True
                        eff_rate = base_rate
                        delta_outflow = int(rng.poisson(max(20.0, eff_rate)))

                if (not can_fill) or (rem_q > delta_outflow):
                    new_rem_q = max(0, rem_q - delta_outflow)
                    if not can_fill:
                        est_sec = 999
                        if o["side"] == "BUY":
                            state_hint = f"⏸️ 市價漲至 {sim_bid1} (高於買價 +{dist_ticks:.1f}檔)，無法成交"
                        else:
                            state_hint = f"⏸️ 掛賣太高 (市價 {sim_ask1} 低於賣價 +{dist_ticks:.1f}檔)，沒人買"
                    else:
                        est_sec = max(1, int((new_rem_q + unfilled) / max(20.0, eff_rate)))
                        ref_disp = sim_bid1 if o["side"] == "BUY" else sim_ask1
                        state_hint = f"盤口 {ref_disp} 排隊中，前方剩 {new_rem_q:,} 股"
                    conn.execute(
                        "UPDATE sim_orders SET rem_queue_shares=?, elapsed_sec=?, est_rem_sec=?, note=? WHERE order_id=?",
                        (new_rem_q, elapsed, est_sec, state_hint, o["order_id"]),
                    )
                else:
                    excess_flow = delta_outflow - rem_q
                    new_rem_q = 0
                    fill_now = min(unfilled, max(1000, excess_flow)) if unfilled >= 1000 else unfilled
                    new_filled = int(o["filled_shares"]) + fill_now
                    new_unfilled = int(o["order_shares"]) - new_filled
                    new_status = "FILLED" if new_unfilled <= 0 else "PARTIAL"
                    est_sec = 0 if new_status == "FILLED" else max(1, int(new_unfilled / max(50.0, eff_rate)))
                    adv_tag = " [含逆向選擇穿價成交]" if (o["order_type"] == "LIMIT" and dist_ticks <= -0.25) else ""
                    note_str = f"排隊 {elapsed} 秒後完全成交 (@ {ord_p}){adv_tag}" if new_status == "FILLED" else f"部分成交 ({new_filled:,}/{o['order_shares']:,} 股)"

                    settle_filled_order(conn, o, fill_now, ord_p)
                    conn.execute(
                        "UPDATE sim_orders SET rem_queue_shares=?, filled_shares=?, elapsed_sec=?, est_rem_sec=?, status=?, note=? WHERE order_id=?",
                        (new_rem_q, new_filled, elapsed, est_sec, new_status, note_str, o["order_id"]),
                    )

            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"[LOB佇列撮合引擎錯誤] {e}")
        time.sleep(1.0)

threading.Thread(target=lob_queue_matching_daemon, daemon=True).start()

# ==========================================
# 6. 純 OAuth 自動跳轉與回呼路由 + API
# ==========================================
@app.get("/login")
def login_route(request: Request, cb_path: str = "/auth/callback"):
    return start_oauth_redirect(request, cb_path)

@app.get("/auth/callback")
def auth_cb_1(request: Request, code: Optional[str] = None, state: Optional[str] = None):
    if not code: return start_oauth_redirect(request, "/auth/callback")
    return complete_oauth_callback(request, code, state or "")

@app.get("/callback")
def auth_cb_2(request: Request, code: Optional[str] = None, state: Optional[str] = None):
    if not code: return start_oauth_redirect(request, "/callback")
    return complete_oauth_callback(request, code, state or "")

@app.get("/logout")
def logout_route():
    resp = RedirectResponse(url="/login")
    resp.delete_cookie("on4g_sso_session")
    return resp

def require_sso(request: Request):
    u = get_current_user(request)
    if not u: raise HTTPException(status_code=401, detail="Unauthorized")
    return u

@app.get("/api/status")
def api_status(request: Request):
    u = require_sso(request)
    now = get_tw_now()
    hm = now.hour * 100 + now.minute
    is_open = (now.weekday() < 5) and (900 <= hm <= 1330)
    mkt_status = "🟢 台股盤中即時交易時段 (09:00-13:30)" if is_open else "🌙 台股盤後 / 休市 (24/7 背景深度演化中)"

    conn = get_db_conn()
    pc = conn.execute("SELECT COUNT(*) FROM stock_pool").fetchone()[0]
    mc = conn.execute("SELECT COUNT(*) FROM supply_chain_models").fetchone()[0]
    k_range = conn.execute("SELECT MIN(date), MAX(date) FROM daily_k").fetchone()
    latest_m = conn.execute("SELECT chart_json, updated_at FROM supply_chain_models ORDER BY updated_at DESC LIMIT 1").fetchone()
    conn.close()

    k_min = k_range[0] if k_range and k_range[0] else "載入中"
    k_max = k_range[1] if k_range and k_range[1] else "載入中"
    bt_start, bt_end, last_mod_time = "計算中", "計算中", "尚無"
    if latest_m and latest_m[0]:
        try:
            c_data = json.loads(latest_m[0])
            if c_data:
                bt_start = c_data[0]["date"]
                bt_end = c_data[-1]["date"]
            last_mod_time = latest_m[1]
        except Exception:
            pass

    return {
        **daemon_state,
        "server_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "market_status": mkt_status,
        "k_min_date": k_min,
        "k_max_date": k_max,
        "bt_start_date": bt_start,
        "bt_end_date": bt_end,
        "last_model_updated_at": last_mod_time,
        "pool_size": pc,
        "trained_models": mc,
        "user": u
    }

@app.get("/api/portfolio/100w")
def api_100w(request: Request):
    require_sso(request)
    return simulate_100w_neural_portfolio(1_000_000.0, 5)

@app.get("/api/intraday/live")
def api_intraday_live(request: Request, force: int = 0):
    u = require_sso(request)
    if force == 1:
        with LIVE_LOCK:
            last_ts = LIVE_STATE.get("last_fetch_ts", 0.0)
        if time.time() - last_ts >= 15.0:
            refresh_live_quotes_once(force_rt=True)
    return build_intraday_live_analysis(u.get("sub", "on4g_user"))


@app.get("/api/opportunities")
def api_opps(request: Request, limit: int = 100):
    require_sso(request)
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT m.*, p.name as target_name, p.group_name FROM supply_chain_models m LEFT JOIN stock_pool p ON m.target_id=p.stock_id ORDER BY m.opportunity_score DESC, m.sharpe DESC LIMIT ?", (limit,)).fetchall()
    pnames = dict(conn.execute("SELECT stock_id, name FROM stock_pool").fetchall())
    conn.close()
    res = []
    for r in rows:
        uids, ws = json.loads(r["upstream_json"]), json.loads(r["weights_json"])
        res.append({
            "target_id": r["target_id"], "target_name": r["target_name"] or r["target_id"], "group_name": r["group_name"] or "上市",
            "opportunity_score": r["opportunity_score"], "latest_ai_signal": r["latest_signal"],
            "upstream_surge_index": r["upstream_surge"], "target_today_return_pct": r["target_today_ret"],
            "backtest_metrics": {"sharpe_ratio": r["sharpe"], "max_drawdown_pct": r["mdd"], "strategy_return_pct": r["total_return"], "benchmark_return_pct": r["bh_return"], "win_rate_pct": r["win_rate"]},
            "discovered_upstreams": [{"stock_id": u, "name": pnames.get(u, u), "attention_weight": ws.get(u, 0)} for u in uids]
        })
    return {"count": len(res), "opportunities": res}

@app.get("/api/backtest/{target_id}")
def api_bt_detail(target_id: str, request: Request):
    require_sso(request)
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    r = conn.execute("SELECT * FROM supply_chain_models WHERE target_id=?", (target_id,)).fetchone()
    pool_rows = conn.execute("SELECT stock_id, name, group_name FROM stock_pool").fetchall()
    pnames = {row["stock_id"]: row["name"] for row in pool_rows}
    pgroups = {row["stock_id"]: (row["group_name"] or "上市") for row in pool_rows}

    if not r:
        conn.close()
        raise HTTPException(status_code=404, detail="Not ready")

    up_ids = json.loads(r["upstream_json"])
    weights = json.loads(r["weights_json"])
    all_sids = [r["target_id"]] + up_ids

    # 查詢各節點最新收盤價與今日漲跌幅
    node_stats = {}
    for sid in all_sids:
        k2 = conn.execute("SELECT close, volume FROM daily_k WHERE stock_id=? ORDER BY date DESC LIMIT 2", (sid,)).fetchall()
        if len(k2) >= 2 and k2[1][0] > 0:
            ret_pct = round((k2[0][0] - k2[1][0]) / k2[1][0] * 100, 2)
            close_p = round(float(k2[0][0]), 2)
        elif len(k2) == 1:
            ret_pct, close_p = 0.0, round(float(k2[0][0]), 2)
        else:
            ret_pct, close_p = 0.0, 0.0
        node_stats[sid] = {
            "name": pnames.get(sid, sid),
            "group": pgroups.get(sid, "上市"),
            "close": close_p,
            "today_ret_pct": ret_pct,
            "weight": weights.get(sid, 0.0)
        }
    conn.close()

    c_data = json.loads(r["chart_json"])
    tot_ret = float(r["total_return"])
    bh_ret = float(r["bh_return"])
    mdd = float(r["mdd"])
    calmar = round(tot_ret / mdd, 2) if mdd > 0.1 else round(tot_ret, 2)
    hold_days = sum(1 for pt in c_data if pt.get("position", 0) > 0)

    return {
        "target_id": r["target_id"],
        "target_name": pnames.get(r["target_id"], r["target_id"]),
        "target_group": pgroups.get(r["target_id"], "上市"),
        "upstream_ids": up_ids,
        "upstream_weights": weights,
        "stock_names": pnames,
        "node_stats": node_stats,
        "metrics": {
            "sharpe": r["sharpe"],
            "mdd": mdd,
            "calmar": calmar,
            "total_return": tot_ret,
            "bh_return": bh_ret,
            "alpha": round(tot_ret - bh_ret, 2),
            "win_rate": r["win_rate"],
            "latest_signal": r["latest_signal"],
            "upstream_surge": r["upstream_surge"],
            "target_today_ret": r["target_today_ret"],
            "opportunity_score": r["opportunity_score"],
            "bt_days": len(c_data),
            "hold_days": hold_days,
            "bt_start": c_data[0]["date"] if c_data else "-",
            "bt_end": c_data[-1]["date"] if c_data else "-",
            "updated_at": r["updated_at"]
        },
        "chart_data": c_data
    }


from pydantic import BaseModel

class SimOrderRequest(BaseModel):
    stock_id: str
    side: str = "BUY"          # BUY or SELL
    order_type: str = "LIMIT"  # LIMIT (排隊限價單) or MARKET (穿透五檔市價單)
    price: float = 0.0
    shares: int = 1000

def enrich_lob_with_ai_and_micro(lob: dict, user_sub: str) -> dict:
    sid = lob["stock_id"]
    bids = lob.get("bids") or []
    asks = lob.get("asks") or []
    b1 = float(bids[0]["price"]) if bids else float(lob["last_price"])
    a1 = float(asks[0]["price"]) if asks else float(lob["last_price"])
    b1_v = float(bids[0]["shares"]) if bids else 1000.0
    a1_v = float(asks[0]["shares"]) if asks else 1000.0
    tot_b = float(sum(x["shares"] for x in bids))
    tot_a = float(sum(x["shares"] for x in asks))
    mid = 0.5 * (b1 + a1)
    spread_twd = round(max(0.0, a1 - b1), 2)
    spread_bps = round((spread_twd / mid * 10000.0), 1) if mid > 0 else 0.0
    # Micro-Price (Stoikov 2018 微觀公允價) & 5檔失衡度 OBI ∈ [-1, +1]
    micro_price = round((b1 * a1_v + a1 * b1_v) / max(1.0, b1_v + a1_v), 2)
    obi = round((tot_b - tot_a) / max(1.0, tot_b + tot_a), 3)

    lob["micro"] = {
        "mid_price": round(mid, 2),
        "micro_price": micro_price,
        "spread_twd": spread_twd,
        "spread_bps": spread_bps,
        "obi": obi,
        "total_bid_shares": int(tot_b),
        "total_ask_shares": int(tot_a),
    }

    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    m_row = conn.execute("SELECT * FROM supply_chain_models WHERE target_id=?", (sid,)).fetchone()
    all_sigs = [float(r[0] or 0.5) for r in conn.execute("SELECT latest_signal FROM supply_chain_models").fetchall()]
    pool_names = dict(conn.execute("SELECT stock_id, name FROM stock_pool").fetchall())
    acc_row = conn.execute("SELECT cash_twd FROM sim_accounts WHERE user_sub=?", (user_sub,)).fetchone()
    user_orders = [
        dict(r) for r in conn.execute(
            "SELECT order_id, side, avg_fill_price, order_shares, filled_shares, rem_queue_shares, status "
            "FROM sim_orders WHERE user_sub=? AND stock_id=? AND status IN ('QUEUED', 'PARTIAL')",
            (user_sub, sid),
        ).fetchall()
    ]
    conn.close()

    user_cash = float(acc_row[0]) if acc_row else 1_000_000.0
    lob["user_active_orders"] = user_orders

    if m_row:
        lsig = float(m_row["latest_signal"] or 0.5)
        rank_pct = round(sum(1 for x in all_sigs if x <= lsig) / max(1, len(all_sigs)) * 100.0, 1)
        u_list = json.loads(m_row["upstream_json"])
        chain_s = (
            f"源頭 {pool_names.get(u_list[2], u_list[2])}({u_list[2]}) ➔ 龍頭 {pool_names.get(u_list[0], u_list[0])}({u_list[0]})"
            if len(u_list) >= 4 else " ➔ ".join(pool_names.get(u, u) for u in u_list[:2])
        )
        try:
            pts = json.loads(m_row["chart_json"]) if m_row["chart_json"] else []
            lpt = pts[-1] if pts else {}
        except Exception:
            lpt = {}
        sell_risk = float(lpt.get("nn_sell_prob", 0.35))
        v20 = float(lpt.get("prev_vol_20d", 0.025))
        atr14 = float(lpt.get("prev_atr_14_pct", max(0.02, v20 * 1.25)))
        trail_pct = float(np.clip(atr14 * 3.2, 0.080, 0.135))
        ref_p = float(lob["last_price"])
        atr_stop = round(ref_p * (1.0 - trail_pct), 2)

        # 結合「AI 日線訊號」與「LOB 微觀失衡 OBI」產出執行建議
        if sell_risk >= 0.55 or rank_pct < 50.0:
            lvl = "AVOID"
            advice = f"⚠️ 跌勢風險 {sell_risk*100:.0f}% / 排名後段 (Top {100-rank_pct:.0f}%)，限價買單易遭逆向選擇，建議觀望或僅賣出！"
            rec_type, rec_p = "LIMIT", a1
        elif rank_pct >= 85.0 and lsig >= 0.54 and obi >= 0.25:
            lvl = "AGGRESSIVE"
            advice = f"🔥 AI 強看多 (全市場前 {100-rank_pct:.1f}%) 且盤口買氣強 (OBI {obi:+.2f})，掛委買一恐排不到踏空，建議直敲委賣一 ({a1}) 或市價單！"
            rec_type, rec_p = "LIMIT", a1
        elif rank_pct >= 70.0 and lsig >= 0.52:
            lvl = "PASSIVE_BUY"
            advice = f"✅ AI 偏多 (前 {100-rank_pct:.1f}%) 且盤口均衡 (價差 {spread_bps}bps)，可掛委買一 ({b1}) 排隊省滑價！"
            rec_type, rec_p = "LIMIT", b1
        else:
            lvl = "NEUTRAL"
            advice = f"👀 AI 訊號中性 (前 {100-rank_pct:.1f}%)，若欲小額試單建議掛委買一 ({b1}) 耐心排隊。"
            rec_type, rec_p = "LIMIT", b1

        # 風險平價建議部位 (單檔上限 20% 總現金，依 20日波動率反比縮放)
        risk_w = float(np.clip(0.18 * (0.025 / max(0.012, v20)), 0.08, 0.20))
        rec_budget = min(user_cash * risk_w, user_cash * 0.90)
        rec_shs = max(0, int((rec_budget // max(1.0, rec_p * 1.001)) // 100 * 100))
        if rec_shs == 0 and user_cash >= rec_p * 100:
            rec_shs = 100

        lob["nn_insight"] = {
            "has_model": True,
            "ai_signal_pct": round(lsig * 100.0, 1),
            "cs_rank_pct": rank_pct,
            "sell_risk_pct": round(sell_risk * 100.0, 1),
            "val_sharpe": round(float(m_row["val_sharpe"] or 0.0), 2),
            "blind_sharpe": round(float(m_row["sharpe"] or 0.0), 2),
            "upstream_surge": round(float(m_row["upstream_surge"] or 0.0), 2),
            "upstream_chain": chain_s,
            "atr_stop_suggest": atr_stop,
            "trail_pct": round(trail_pct * 100.0, 1),
            "exec_level": lvl,
            "exec_advice": advice,
            "rec_order_type": rec_type,
            "rec_price": rec_p,
            "rec_shares": rec_shs,
            "rec_weight_pct": round(risk_w * 100.0, 1),
        }
    else:
        lob["nn_insight"] = {
            "has_model": False,
            "exec_level": "NEUTRAL",
            "exec_advice": "ℹ️ 該股目前無 V3.2 主模型覆蓋 (流動性未達標或冷門股)，僅顯示盤口微觀深度。",
            "rec_order_type": "LIMIT",
            "rec_price": b1,
            "rec_shares": 1000,
            "rec_weight_pct": 0.0,
        }
    return lob



@app.get("/api/stock/kline/{stock_id}")
def api_stock_kline(stock_id: str, request: Request, days: int = 90):
    require_sso(request)
    days = max(30, min(180, int(days)))
    df = get_stock_df(stock_id, adjusted=True)
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    prow = conn.execute("SELECT name, group_name FROM stock_pool WHERE stock_id=?", (stock_id,)).fetchone()
    mrow = conn.execute("SELECT * FROM supply_chain_models WHERE target_id=?", (stock_id,)).fetchone()
    all_sigs = [float(r[0] or 0.5) for r in conn.execute("SELECT latest_signal FROM supply_chain_models").fetchall()]
    pnames = dict(conn.execute("SELECT stock_id, name FROM stock_pool").fetchall())
    conn.close()

    sname = prow["name"] if prow else stock_id
    sgrp = (prow["group_name"] or "上市") if prow else "上市"

    if df.empty:
        return {"stock_id": stock_id, "name": sname, "group_name": sgrp, "bars": [], "summary": {}}

    # 盤中時若 LIVE_STATE 有今日即時價，自動接上或更新今日即時 K 棒
    with LIVE_LOCK:
        lq = dict(LIVE_STATE.get("quotes", {})).get(stock_id)
        is_rt = bool(LIVE_STATE.get("is_intraday", False))
    tw_today = get_tw_now().strftime("%Y-%m-%d")
    if is_rt and lq and float(lq.get("price", 0)) > 0:
        dt_today = pd.to_datetime(tw_today)
        rt_row = pd.DataFrame(
            {"open": [lq["open"]], "high": [lq["high"]], "low": [lq["low"]], "close": [lq["price"]], "volume": [lq["volume"]], "adj_factor": [1.0]},
            index=[dt_today],
        )
        if dt_today in df.index:
            df.loc[dt_today, ["open", "high", "low", "close", "volume"]] = rt_row.iloc[0][["open", "high", "low", "close", "volume"]]
        else:
            df = pd.concat([df, rt_row]).sort_index()

    c = df["close"].astype(float)
    df["ma5"] = c.rolling(5, min_periods=1).mean()
    df["ma10"] = c.rolling(10, min_periods=1).mean()
    df["ma20"] = c.rolling(20, min_periods=1).mean()
    df["ma60"] = c.rolling(60, min_periods=1).mean()
    delta = c.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=5).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=5).mean()
    df["rsi14"] = 100.0 - (100.0 / (1.0 + gain / (loss + 1e-6)))

    ai_map = {}
    if mrow and mrow["chart_json"]:
        for pt in json.loads(mrow["chart_json"]):
            ai_map[pt["date"]] = pt

    tail_df = df.tail(days)
    bars = []
    for dt_idx, r in tail_df.iterrows():
        d_s = dt_idx.strftime("%Y-%m-%d")
        ap = ai_map.get(d_s, {})
        bars.append({
            "date": d_s,
            "open": round(float(r["open"]), 2),
            "close": round(float(r["close"]), 2),
            "low": round(float(r["low"]), 2),
            "high": round(float(r["high"]), 2),
            "volume": round(float(r["volume"]) / 1000.0, 1),  # 轉為張數
            "ma5": round(float(r["ma5"]), 2),
            "ma10": round(float(r["ma10"]), 2),
            "ma20": round(float(r["ma20"]), 2),
            "ma60": round(float(r["ma60"]), 2),
            "rsi14": round(float(r["rsi14"]), 1) if not np.isnan(r["rsi14"]) else 50.0,
            "ai_conv": round(float(ap["ai_conviction"]) * 100.0, 1) if "ai_conviction" in ap else None,
            "nn_sell": round(float(ap["nn_sell_prob"]) * 100.0, 1) if "nn_sell_prob" in ap else None,
            "pos": int(ap.get("position", 0)) if ap else 0,
        })

    last_b = bars[-1]
    prev_c = bars[-2]["close"] if len(bars) >= 2 else last_b["open"]
    day_ret = round((last_b["close"] - prev_c) / prev_c * 100.0, 2) if prev_c > 0 else 0.0
    ma_align = "🟢 多頭排列 (站上MA5/MA20)" if (last_b["close"] > last_b["ma5"] > last_b["ma20"]) else ("🔴 空頭弱勢 (破MA20)" if last_b["close"] < last_b["ma20"] else "🟡 均線震盪整理")

    summary = {"close": last_b["close"], "day_ret_pct": day_ret, "ma5": last_b["ma5"], "ma10": last_b["ma10"], "ma20": last_b["ma20"], "ma60": last_b["ma60"], "rsi14": last_b["rsi14"], "ma_align": ma_align, "has_model": bool(mrow), "is_live": bool(is_rt and lq)}
    if mrow:
        lsig = float(mrow["latest_signal"] or 0.5)
        rk = round(sum(1 for x in all_sigs if x <= lsig) / max(1, len(all_sigs)) * 100.0, 1)
        u_list = json.loads(mrow["upstream_json"])
        ch_s = f"{pnames.get(u_list[2], u_list[2])} ➔ {pnames.get(u_list[0], u_list[0])}" if len(u_list) >= 4 else ""
        l_pt = json.loads(mrow["chart_json"])[-1] if mrow["chart_json"] else {}
        srisk = float(l_pt.get("nn_sell_prob", 0.35)) * 100.0
        tr_pct = float(np.clip(float(l_pt.get("prev_atr_14_pct", 0.025)) * 3.2, 0.080, 0.135))
        verdict = "🟢 AI強看多・順勢偏多" if (rk >= 85 and lsig >= 0.53 and last_b["close"] >= last_b["ma20"] * 0.99) else ("🔴 高風險／偏弱觀望" if (srisk >= 55 or last_b["close"] < last_b["ma20"]) else "🟡 中性觀察・等候共振")
        summary.update({
            "ai_signal_pct": round(lsig * 100.0, 1), "rank_pct": rk, "sell_risk_pct": round(srisk, 1),
            "atr_stop": round(last_b["close"] * (1.0 - tr_pct), 2), "trail_pct": round(tr_pct * 100.0, 1),
            "upstream_chain": ch_s, "verdict": verdict,
        })
    return {"stock_id": stock_id, "name": sname, "group_name": sgrp, "bars": bars, "summary": summary}

@app.get("/api/sim/lob/{stock_id}")
def api_sim_lob(stock_id: str, request: Request):
    u = require_sso(request)
    lob = get_stock_lob_5levels(stock_id)
    return enrich_lob_with_ai_and_micro(lob, u.get("sub", "on4g_user"))

@app.get("/api/sim/account")
def api_sim_account(request: Request):
    u = require_sso(request)
    u_sub = u.get("sub", "on4g_user")
    ensure_user_account(u_sub, u.get("name", "ON4G交易員"))
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    acc = dict(conn.execute("SELECT * FROM sim_accounts WHERE user_sub=?", (u_sub,)).fetchone())
    positions = [dict(r) for r in conn.execute("SELECT * FROM sim_positions WHERE user_sub=?", (u_sub,)).fetchall()]
    orders = [dict(r) for r in conn.execute("SELECT * FROM sim_orders WHERE user_sub=? ORDER BY created_at DESC LIMIT 30", (u_sub,)).fetchall()]

    # 計算持倉即時市值與未實現損益
    pos_value = 0.0
    unrealized_pnl = 0.0
    with LIVE_LOCK:
        live_q_map = dict(LIVE_STATE.get("quotes", {}))
    for p in positions:
        lq = live_q_map.get(p["stock_id"])
        if lq and float(lq.get("price", 0)) > 0:
            cur_p = float(lq["price"])
        else:
            k_row = conn.execute("SELECT close FROM daily_k WHERE stock_id=? ORDER BY date DESC LIMIT 1", (p["stock_id"],)).fetchone()
            cur_p = float(k_row[0]) if k_row else float(p["avg_cost"])
        p["current_price"] = round(cur_p, 2)
        p["market_value"] = round(cur_p * p["shares"])
        p["unrealized_pnl"] = round((cur_p - p["avg_cost"]) * p["shares"])
        p["unrealized_ret_pct"] = round((cur_p - p["avg_cost"]) / p["avg_cost"] * 100, 2) if p["avg_cost"] > 0 else 0.0
        pos_value += p["market_value"]
        unrealized_pnl += p["unrealized_pnl"]

    # 計算排隊買單凍結中的交割款
    frozen_cash = 0.0
    for o in orders:
        if o["side"] == "BUY" and o["status"] in ("QUEUED", "PARTIAL"):
            unfilled = o["order_shares"] - o["filled_shares"]
            frozen_cash += unfilled * o["avg_fill_price"] * (1 + 0.001425 * 0.6)

    conn.close()
    total_equity = acc["cash_twd"] + frozen_cash + pos_value
    return {
        "cash_twd": round(acc["cash_twd"]),
        "frozen_cash_twd": round(frozen_cash),
        "position_value_twd": round(pos_value),
        "total_equity_twd": round(total_equity),
        "realized_pnl_twd": round(acc["realized_pnl_twd"]),
        "unrealized_pnl_twd": round(unrealized_pnl),
        "positions": positions,
        "orders": orders
    }

@app.post("/api/sim/order")
def api_place_sim_order(req: SimOrderRequest, request: Request):
    u = require_sso(request)
    u_sub = u.get("sub", "on4g_user")
    ensure_user_account(u_sub, u.get("name", "ON4G交易員"))
    if req.shares <= 0:
        raise HTTPException(status_code=400, detail="下單股數必須大於 0")

    lob = get_stock_lob_5levels(req.stock_id)
    best_ask = lob["asks"][0]["price"]
    best_bid = lob["bids"][0]["price"]
    tick = lob["tick_size"]
    base_flow = lob["avg_sec_outflow"]

    # 決定佇列排隊量 Q_k 與穿價滑價 (Cont & Kukanov Eq.52 + Almgren-Chriss Impact)
    if req.order_type == "MARKET" or (req.side == "BUY" and req.price >= best_ask) or (req.side == "SELL" and req.price <= best_bid and req.price > 0):
        # 主動穿透五檔委託簿 (Walking the LOB)
        book_side = lob["asks"] if req.side == "BUY" else lob["bids"]
        rem_to_fill = req.shares
        cost_sum = 0.0
        for lv in book_side:
            take = min(rem_to_fill, lv["shares"])
            cost_sum += take * lv["price"]
            rem_to_fill -= take
            if rem_to_fill <= 0:
                break
        if rem_to_fill > 0:
            # 超過五檔深度時產生 Almgren-Chriss 暫時性價格衝擊
            worst_p = book_side[-1]["price"] + (tick * 2 if req.side == "BUY" else -tick * 2)
            cost_sum += rem_to_fill * worst_p
        avg_exec_p = round(cost_sum / req.shares, 2)
        ref_p = best_ask if req.side == "BUY" else best_bid
        slippage_bps = round(abs(avg_exec_p - ref_p) / ref_p * 10000, 1)
        # 市價單僅有證交所撮合閘道網路序列延遲 (約 1~2 秒隊列)
        init_q = int(base_flow * 1.2)
        flow_rate = base_flow * 1.5
        order_p = avg_exec_p
    else:
        # 被動限價排隊單 (Passive Limit Order)：依價格時間優先排在該價位佇列 Q_k 最尾端
        order_p = round(req.price if req.price > 0 else (best_bid if req.side == "BUY" else best_ask), 2)
        slippage_bps = 0.0
        book_side = lob["bids"] if req.side == "BUY" else lob["asks"]
        matched_q = None
        dist_ticks = 0
        for lv in book_side:
            if abs(lv["price"] - order_p) < tick * 0.4:
                matched_q = lv["shares"]
                dist_ticks = lv["level"] - 1
                break
        if matched_q is None:
            dist_ticks = max(0, int(round(abs(order_p - (best_bid if req.side == "BUY" else best_ask)) / tick)))
            matched_q = int(book_side[min(4, dist_ticks)]["shares"] * (1.0 + 0.25 * dist_ticks))
        init_q = matched_q
        # Avellaneda-Stoikov (Eq. 48) 指數衰減成交到達率 lambda(\delta) = A * exp(-k * \delta)
        flow_rate = max(60.0, base_flow * np.exp(-0.45 * dist_ticks))

    gross_twd = req.shares * order_p
    fee = max(20.0, round(gross_twd * 0.001425 * 0.6))
    tax = round(gross_twd * 0.003) if req.side == "SELL" else 0.0

    conn = get_db_conn()
    if req.side == "BUY":
        cash = float(conn.execute("SELECT cash_twd FROM sim_accounts WHERE user_sub=?", (u_sub,)).fetchone()[0])
        need_cash = gross_twd + fee
        if cash < need_cash:
            conn.close()
            raise HTTPException(status_code=400, detail=f"可用現金不足！需 NT$ {need_cash:,.0f}，目前可用 NT$ {cash:,.0f}")
        # 先凍結交割款
        conn.execute("UPDATE sim_accounts SET cash_twd = cash_twd - ? WHERE user_sub=?", (need_cash, u_sub))
    else:
        pos = conn.execute("SELECT shares FROM sim_positions WHERE user_sub=? AND stock_id=?", (u_sub, req.stock_id)).fetchone()
        held_sh = int(pos[0]) if pos else 0
        frozen_sell = conn.execute(
            "SELECT COALESCE(SUM(order_shares - filled_shares), 0) FROM sim_orders WHERE user_sub=? AND stock_id=? AND side='SELL' AND status IN ('QUEUED', 'PARTIAL')",
            (u_sub, req.stock_id),
        ).fetchone()[0]
        avail_sh = held_sh - int(frozen_sell or 0)
        if avail_sh < req.shares:
            conn.close()
            raise HTTPException(status_code=400, detail=f"可用庫存不足！(總庫存 {held_sh:,} 股，排隊賣出凍結 {int(frozen_sell or 0):,} 股，可賣 {avail_sh:,} 股)")

    oid = "ORD-" + datetime.now().strftime("%H%M%S") + "-" + secrets.token_hex(2).upper()
    est_sec = max(1, int((init_q + req.shares) / max(80.0, flow_rate)))
    conn.execute("""INSERT INTO sim_orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (oid, u_sub, req.stock_id, lob["name"], req.side, req.order_type, order_p,
                  req.shares, 0, order_p, init_q, init_q, round(flow_rate, 1), 0, est_sec,
                  slippage_bps, fee + tax, "QUEUED",
                  f"已進入證交所撮合佇列：前方排隊 {init_q:,} 股",
                  datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()
    logger.info(f"[模擬下單] {u.get('name')} 送出 {req.side} {req.stock_id}({lob['name']}) {req.shares}股 @ {order_p} | 前方排隊佇列 Q_k={init_q:,}股 (預估等待 {est_sec}秒)")
    return {"status": "queued", "order_id": oid, "initial_queue_shares": init_q, "est_wait_sec": est_sec}

@app.post("/api/sim/cancel/{order_id}")
def api_cancel_sim_order(order_id: str, request: Request):
    u = require_sso(request)
    u_sub = u.get("sub", "on4g_user")
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM sim_orders WHERE order_id=? AND user_sub=?", (order_id, u_sub)).fetchone()
    if not row or row["status"] not in ("QUEUED", "PARTIAL"):
        conn.close()
        raise HTTPException(status_code=400, detail="該委託單已成交或無法取消")
    o = dict(row)
    unfilled = o["order_shares"] - o["filled_shares"]
    if o["side"] == "BUY" and unfilled > 0:
        refund = unfilled * o["avg_fill_price"] * (1 + 0.001425 * 0.6)
        conn.execute("UPDATE sim_accounts SET cash_twd = cash_twd + ? WHERE user_sub=?", (refund, u_sub))
    conn.execute("UPDATE sim_orders SET status='CANCELLED', rem_queue_shares=0, est_rem_sec=0, note='使用者主動撤單 (已退還未成交保留款)' WHERE order_id=?", (order_id,))
    conn.commit()
    conn.close()
    return {"status": "cancelled", "order_id": order_id}






@app.get("/api/models/files")
def api_models_files(request: Request):
    require_sso(request)
    mdir = "/home/math/stock/models"
    os.makedirs(mdir, exist_ok=True)
    pts = sorted([f for f in os.listdir(mdir) if f.endswith(".pt")], reverse=True)
    return {"files": pts[:30], "has_latest": os.path.exists(os.path.join(mdir, "latest_champion.pt"))}


@app.get("/api/models/download")
def api_models_download(request: Request, fmt: str = "zip"):
    require_sso(request)
    mdir = "/home/math/stock/models"
    pt_p = os.path.join(mdir, "latest_champion.pt")
    meta_p = os.path.join(mdir, "latest_champion_meta.json")
    qc_p = "/home/math/stock/report/latest_qc_report.md"
    if not os.path.exists(pt_p):
        raise HTTPException(status_code=404, detail="模型檔尚未匯出，請稍等約 1~2 分鐘完成本輪訓練")

    if fmt == "pt":
        return FileResponse(pt_p, media_type="application/octet-stream", filename="stockai_latest_champion.pt")

    infer_demo = (
        "# StockAI 離線載入與推論範例\n"
        "import torch, sys\n"
        "sys.path.insert(0, \"/home/math/stock\")\n"
        "import quant_engine as qe\n\n"
        "models, ckpt = qe.load_exported_model(\"stockai_latest_champion.pt\")\n"
        "print(\"載入模型版本:\", ckpt[\"version\"], \"輪次:\", ckpt[\"cycle_num\"], \"特徵:\", ckpt[\"feat_cols\"])\n"
        "x_dummy = torch.zeros(1, ckpt[\"seq_len\"], 5, len(ckpt[\"feat_cols\"]))\n"
        "conv, sell_p, trail_p, pred_ret, attn_w = qe._predict_ensemble(models, x_dummy.numpy())\n"
        "print(\"看多信心:\", conv[0], \"跌勢風險:\", sell_p[0], \"建議ATR停損寬度:\", trail_p[0])\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(pt_p, arcname="stockai_latest_champion.pt")
        if os.path.exists(meta_p):
            zf.write(meta_p, arcname="model_manifest.json")
        if os.path.exists(qc_p):
            zf.write(qc_p, arcname="latest_qc_report.md")
        zf.writestr("infer_example.py", infer_demo)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=stockai_champion_bundle.zip"},
    )

@app.get("/api/reports/latest")
def api_reports_latest(request: Request):
    require_sso(request)
    rep_dir = "/home/math/stock/report"
    os.makedirs(rep_dir, exist_ok=True)
    files = sorted([f for f in os.listdir(rep_dir) if f.startswith("qc_") and f.endswith(".md")], reverse=True)
    latest_p = os.path.join(rep_dir, "latest_qc_report.md")
    content = ""
    if os.path.exists(latest_p):
        with open(latest_p, "r", encoding="utf-8") as rf:
            content = rf.read()
    return {"files": files[:30], "latest_file": (files[0] if files else "-"), "content": content}

@app.get("/api/ablation")
def api_ablation(request: Request):
    require_sso(request)
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM ablation_audit ORDER BY model_key ASC").fetchall()]
    except Exception:
        rows = []
    conn.close()
    order_map = {"pure_mom20": 0, "wide_no_up": 1, "wide_with_up": 2, "full_gnn": 3}
    rows.sort(key=lambda x: order_map.get(x["model_key"], 9))
    return {"ablation": rows}

@app.get("/api/nn/evolution")
def api_nn_evolution(request: Request):
    require_sso(request)
    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    tl_rows = [dict(r) for r in conn.execute("SELECT * FROM nn_evolution_log ORDER BY id ASC LIMIT 120").fetchall()]
    m_rows = conn.execute("""
        SELECT m.target_id, p.name, m.nn_gain, m.win_rate, m.sharpe, m.total_return, m.chart_json
        FROM supply_chain_models m
        LEFT JOIN stock_pool p ON m.target_id = p.stock_id
        WHERE m.chart_json IS NOT NULL
    """).fetchall()
    conn.close()

    scatter = []
    xs, ys = [], []
    for r in m_rows:
        try:
            pts = json.loads(r["chart_json"]) if r["chart_json"] else []
            if not any(pt.get("exposed", pt.get("position", 0)) > 0 for pt in pts):
                continue
        except Exception:
            continue
        g = round(float(r["nn_gain"] or 0.0), 3)
        wr = round(float(r["win_rate"] or 0.0), 1)
        scatter.append({
            "stock_id": r["target_id"], "name": r["name"] or r["target_id"],
            "nn_gain": g, "win_rate": wr,
            "blind_sharpe": round(float(r["sharpe"]), 2),
            "total_return": round(float(r["total_return"]), 2)
        })
        xs.append(g)
        ys.append(wr)

    # 計算最小平方法回歸趨勢線與相關係數 r
    corr_r = 0.0
    trend_line = []
    if len(xs) >= 3 and np.std(xs) > 1e-6 and np.std(ys) > 1e-6:
        corr_r = round(float(np.corrcoef(xs, ys)[0, 1]), 3)
        slope, intercept = np.polyfit(xs, ys, 1)
        x_min, x_max = float(min(xs)), float(max(xs))
        trend_line = [
            [round(x_min, 3), round(float(slope * x_min + intercept), 2)],
            [round(x_max, 3), round(float(slope * x_max + intercept), 2)]
        ]

    return {
        "timeline": tl_rows,
        "scatter": scatter,
        "correlation_r": corr_r,
        "trend_line": trend_line
    }

@app.get("/api/leaderboard")
def api_leaderboard(request: Request):
    u = require_sso(request)
    cur_sub = u.get("sub", "on4g_user")
    ensure_user_account(cur_sub, u.get("name", "ON4G交易員"))

    conn = get_db_conn()
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("ALTER TABLE sim_accounts ADD COLUMN user_name TEXT DEFAULT 'ON4G交易員'")
    except Exception:
        pass
    # 更新當前登入者名稱
    conn.execute("UPDATE sim_accounts SET user_name=? WHERE user_sub=?", (u.get("name", "ON4G交易員"), cur_sub))
    conn.commit()

    # (A) 人機對決：100萬本金實戰績效排行榜 (AI波段基金 vs 大盤基準 vs 所有SSO模擬下單用戶)
    ai_sim = simulate_100w_neural_portfolio(1_000_000.0, 5)
    bh_end = ai_sim["daily_series"][-1]["benchmark_twd"] if ai_sim["daily_series"] else 1_000_000

    human_vs_ai = [
        {
            "id": "AI_NEURAL_FUND",
            "name": "🤖 AI 三階供應鏈神經網路 (100萬波段基金)",
            "role": "AI 系統",
            "is_me": False,
            "equity_twd": ai_sim["current_capital"],
            "net_pnl_twd": ai_sim["net_profit"],
            "return_pct": ai_sim["net_return_pct"],
            "sharpe_or_trades": f"盲測 SR: {ai_sim['portfolio_sharpe']} | 勝率 {ai_sim['win_days_pct']}%",
            "note": "100% 零結果論波段續抱 + 移動停損"
        },
        {
            "id": "TWSE_BENCHMARK",
            "name": "📈 台股上市等權重基準 (100萬 Buy & Hold)",
            "role": "大盤基準",
            "is_me": False,
            "equity_twd": round(bh_end),
            "net_pnl_twd": round(bh_end - 1_000_000),
            "return_pct": round((bh_end - 1_000_000) / 1_000_000 * 100, 2),
            "sharpe_or_trades": "被動持有不調倉",
            "note": "全市場基準線"
        }
    ]

    with LIVE_LOCK:
        live_q_map = dict(LIVE_STATE.get("quotes", {}))
    acc_rows = conn.execute("SELECT * FROM sim_accounts").fetchall()
    for a in acc_rows:
        asub = a["user_sub"]
        aname = a["user_name"] or asub
        pos_rows = conn.execute("SELECT stock_id, shares, avg_cost FROM sim_positions WHERE user_sub=?", (asub,)).fetchall()
        pos_val = 0.0
        for pr in pos_rows:
            sid_p = pr["stock_id"]
            lq = live_q_map.get(sid_p)
            if lq and float(lq.get("price", 0)) > 0:
                cp = float(lq["price"])
            else:
                kr = conn.execute("SELECT close FROM daily_k WHERE stock_id=? ORDER BY date DESC LIMIT 1", (sid_p,)).fetchone()
                cp = float(kr[0]) if kr else float(pr["avg_cost"])
            pos_val += cp * int(pr["shares"])

        f_rows = conn.execute("SELECT order_shares, filled_shares, avg_fill_price FROM sim_orders WHERE user_sub=? AND side='BUY' AND status IN ('QUEUED','PARTIAL')", (asub,)).fetchall()
        frozen = sum((fr["order_shares"] - fr["filled_shares"]) * fr["avg_fill_price"] * (1 + 0.001425 * 0.6) for fr in f_rows)
        filled_cnt = conn.execute("SELECT COUNT(*) FROM sim_orders WHERE user_sub=? AND status='FILLED'", (asub,)).fetchone()[0]

        tot_eq = round(float(a["cash_twd"]) + frozen + pos_val)
        net_p = tot_eq - 1_000_000
        ret_p = round(net_p / 1_000_000 * 100, 2)
        human_vs_ai.append({
            "id": asub,
            "name": f"👤 {aname}" + (" (我)" if asub == cur_sub else ""),
            "role": "人類交易員",
            "is_me": (asub == cur_sub),
            "equity_twd": tot_eq,
            "net_pnl_twd": net_p,
            "return_pct": ret_p,
            "sharpe_or_trades": f"持倉 {len(pos_rows)} 檔 | 已成交 {filled_cnt} 筆",
            "note": "🏆 擊敗 AI 基金！" if tot_eq > ai_sim["current_capital"] else ("✅ 跑贏大盤" if tot_eq > bh_end else "模擬交割實戰中")
        })

    human_vs_ai.sort(key=lambda x: x["equity_twd"], reverse=True)

    # (B) AI 純盲測個股績效多維度排行榜 (依報酬率 / 盲測夏普 / Alpha超額報酬 / 驗證期夏普)
    m_rows = conn.execute("""
        SELECT m.*, p.name as target_name, p.group_name
        FROM supply_chain_models m
        LEFT JOIN stock_pool p ON m.target_id = p.stock_id
    """).fetchall()
    pnames = dict(conn.execute("SELECT stock_id, name FROM stock_pool").fetchall())
    conn.close()

    stock_list = []
    for r in m_rows:
        u_list = json.loads(r["upstream_json"])
        if len(u_list) >= 4:
            chain = f"{pnames.get(u_list[2], u_list[2])} ➔ {pnames.get(u_list[0], u_list[0])} ➔ 目標"
        else:
            chain = " ➔ ".join([pnames.get(x, x) for x in u_list[:2]])
        alpha = round(float(r["total_return"]) - float(r["bh_return"]), 2)
        stock_list.append({
            "stock_id": r["target_id"],
            "name": r["target_name"] or r["target_id"],
            "group_name": r["group_name"] or "上市",
            "val_sharpe": round(float(r["val_sharpe"] or 0.0), 2),
            "blind_sharpe": round(float(r["sharpe"]), 2),
            "total_return": round(float(r["total_return"]), 2),
            "bh_return": round(float(r["bh_return"]), 2),
            "alpha": alpha,
            "mdd": round(float(r["mdd"]), 2),
            "win_rate": round(float(r["win_rate"]), 1),
            "latest_signal_pct": round(float(r["latest_signal"]) * 100, 1),
            "chain": chain
        })

    return {
        "human_vs_ai": human_vs_ai,
        "rankings": {
            "by_return": sorted(stock_list, key=lambda x: x["total_return"], reverse=True)[:15],
            "by_sharpe": sorted(stock_list, key=lambda x: x["blind_sharpe"], reverse=True)[:15],
            "by_alpha": sorted(stock_list, key=lambda x: x["alpha"], reverse=True)[:15],
            "by_val_sharpe": sorted(stock_list, key=lambda x: x["val_sharpe"], reverse=True)[:15]
        }
    }

@app.get("/", response_class=HTMLResponse)
def web_dashboard(request: Request, code: Optional[str] = None, state: Optional[str] = None):
    if code:
        return complete_oauth_callback(request, code, state or "")
    user = get_current_user(request)
    if not user:
        return start_oauth_redirect(request, "/auth/callback")

    html = """<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <title>台股全市場上游供應鏈神經網路 — 機構級 100萬本金量化模擬系統</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen p-4 md:p-6 font-sans">
    <div class="max-w-[1580px] mx-auto space-y-6">
        <!-- 頂部狀態與時間軸控制列 -->
        <div class="bg-slate-900 border border-slate-700 rounded-xl p-5 flex flex-wrap justify-between items-center gap-4 shadow-lg">
            <div>
                <h1 class="text-2xl font-extrabold text-emerald-400 tracking-tight">台股全市場上市股票 — 三階供應鏈圖神經網路 & 100萬本金量化系統</h1>
                <p id="daemon-crawler" class="text-sm text-sky-400 mt-1">讀取全市場爬蟲進度中...</p>
                <p id="daemon-ai" class="text-sm text-amber-300 mt-0.5">讀取 AI 神經網路訓練狀態中...</p>
                <div id="time-horizon-bar" class="mt-2.5 flex flex-wrap gap-2 text-xs">
                    <span class="bg-slate-950 border border-emerald-600/50 text-emerald-300 px-2.5 py-1 rounded-md font-mono" id="ui-server-time">🕒 系統台灣時間: 讀取中...</span>
                    <span class="bg-slate-950 border border-sky-600/50 text-sky-300 px-2.5 py-1 rounded-md font-mono" id="ui-k-range">📅 歷史K線總區間: 讀取中...</span>
                    <span class="bg-slate-950 border border-amber-600/50 text-amber-300 px-2.5 py-1 rounded-md font-mono" id="ui-bt-range">🧪 樣本外回測模擬期: 讀取中...</span>
                </div>
            </div>
            <div class="flex flex-wrap gap-3 items-center">
                <button onclick="openQCReport()" class="bg-indigo-700 hover:bg-indigo-600 text-white rounded-lg px-3.5 py-2 text-sm font-bold shadow transition">📋 質檢報告 (report/)</button>
                <a href="/api/models/download?fmt=zip" class="bg-amber-700 hover:bg-amber-600 text-white rounded-lg px-3.5 py-2 text-sm font-bold shadow transition">📦 匯出模型 (.zip/.pt)</a>
                <div id="pool-badge" class="bg-slate-950 border border-slate-700 rounded-lg px-4 py-2 text-sm font-semibold text-emerald-300">載入中...</div>
                <div class="bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-300 flex items-center gap-2">
                    <span>👤 __USER_NAME__</span>
                    <a href="/logout" class="text-rose-400 hover:underline font-bold ml-1">切換帳號</a>
                </div>
            </div>
        </div>

                <!-- 區塊 3：證交所微觀五檔委託簿 (LOB) 模擬下單 & 日K技術線 + 自然神經決策並排戰情台 -->
        <div class="bg-slate-900 border-2 border-sky-500/60 rounded-xl p-5 space-y-4 shadow-xl">
            <div class="flex flex-wrap justify-between items-center gap-2">
                <div>
                    <h2 class="text-xl font-bold text-sky-400">🏛️ 證交所微觀五檔 (LOB) 模擬下單 × 日K技術線 & 自然神經決策中心</h2>
                    <p class="text-xs text-slate-400 mt-0.5">左側即時看 90日還原日K、MA5/10/20/60 均線、成交量與神經網路買賣訊號，右側直接點五檔佇列或 AI 一鍵下單 (選股同步切換下方圖表且不跳回)</p>
                </div>
                <div id="sim-acc-badge" class="bg-slate-950 border border-slate-700 rounded-xl px-4 py-2 text-xs text-slate-200 font-semibold">
                    載入個人 100 萬模擬交割帳戶中...
                </div>
            </div>

            <!-- 上排 12 欄並排：左 6 欄 = 日K+技術線+神經決策 | 中 3 欄 = 五檔委託簿+深度圖 | 右 3 欄 = AI執行顧問+下單 -->
            <div class="grid grid-cols-1 xl:grid-cols-12 gap-4">
                <div class="xl:col-span-6 bg-slate-950 border border-slate-800 rounded-xl p-4 flex flex-col justify-between space-y-2.5">
                    <div class="flex flex-wrap justify-between items-center gap-2 border-b border-slate-800 pb-2">
                        <div>
                            <h3 id="kline-title" class="text-sm font-extrabold text-emerald-300">🕯️ 標的日 K 線・技術均線・AI 神經決策走勢</h3>
                            <div id="kline-tech-summary" class="text-[11px] font-mono text-slate-300 mt-0.5">讀取技術指標與神經理性判斷中...</div>
                        </div>
                        <span id="kline-nn-verdict" class="bg-slate-900 border border-slate-700 text-amber-300 text-xs font-bold px-2.5 py-1 rounded-lg">--</span>
                    </div>
                    <div id="lob-kline-ai-chart" style="width: 100%; height: 425px;"></div>
                </div>

                <div class="xl:col-span-3 bg-slate-950 border border-slate-800 rounded-xl p-3.5 space-y-2">
                    <div class="flex justify-between items-center border-b border-slate-800 pb-1.5">
                        <span id="lob-stock-title" class="font-bold text-emerald-300 text-xs">五檔委託佇列</span>
                        <span id="lob-flow-rate" class="text-[11px] text-slate-400">-- 股/s</span>
                    </div>
                    <div id="lob-micro-bar" class="grid grid-cols-3 gap-1 text-[10px] bg-slate-900/90 border border-slate-800 rounded-lg p-1.5 font-mono">
                        <div>公允價<br><b id="lob-micro-p" class="text-amber-300">--</b></div>
                        <div>價差<br><b id="lob-spread" class="text-sky-300">--</b></div>
                        <div>失衡 OBI<br><b id="lob-obi" class="text-emerald-400">--</b></div>
                    </div>
                    <table class="w-full text-xs">
                        <thead class="text-slate-500 text-[11px]">
                            <tr><th class="text-left py-0.5">檔位</th><th class="text-right">價格(點選)</th><th class="text-right">排隊股數</th></tr>
                        </thead>
                        <tbody id="lob-asks-tbody" class="divide-y divide-slate-800/60 text-emerald-400"></tbody>
                        <tbody><tr><td colspan="3" class="py-1 text-center bg-slate-900 text-amber-300 font-bold text-[11px]" id="lob-mid-price">最新基準價: --</td></tr></tbody>
                        <tbody id="lob-bids-tbody" class="divide-y divide-slate-800/60 text-rose-400"></tbody>
                    </table>
                    <div class="pt-1 border-t border-slate-800">
                        <div class="text-[10px] text-slate-400">📊 五檔深度對比 & 我的掛單 ⭐</div>
                        <div id="lob-depth-chart" style="width: 100%; height: 155px;"></div>
                    </div>
                </div>

                <div class="xl:col-span-3 bg-slate-950 border border-slate-800 rounded-xl p-3.5 space-y-2.5">
                    <div class="flex justify-between items-center border-b border-slate-800 pb-1.5">
                        <h3 class="text-sm font-bold text-amber-300">📝 AI 聯動下單</h3>
                        <button onclick="syncChartFromLOB()" class="text-[10px] bg-indigo-900/80 hover:bg-indigo-700 text-indigo-200 px-2 py-0.5 rounded font-bold">📈 跳至下方圖譜</button>
                    </div>
                    <div id="lob-ai-card" class="bg-slate-900/90 border border-purple-500/50 rounded-lg p-2.5 text-[11px] space-y-1.5">
                        <div class="flex justify-between items-center">
                            <span class="font-bold text-purple-300">🧠 神經網路執行顧問</span>
                            <span id="lob-ai-rank" class="bg-purple-950 text-purple-200 px-1.5 py-0.5 rounded font-mono">--</span>
                        </div>
                        <div id="lob-ai-metrics" class="text-slate-300 font-mono text-[10px]">讀取 AI 模型中...</div>
                        <div id="lob-ai-advice" class="text-amber-200 leading-snug text-[11px]">--</div>
                        <button id="lob-ai-fill-btn" onclick="applyAISuggestOrder()" class="w-full bg-purple-700 hover:bg-purple-600 text-white font-bold py-1.5 rounded transition text-[11px]">
                            🤖 一鍵帶入 AI 建議委託單
                        </button>
                    </div>
                    <div class="space-y-2 text-xs">
                        <div>
                            <label class="text-slate-400 text-[11px]">股票代號 (按 Enter 連動K線與下方圖譜)</label>
                            <div class="flex gap-1 mt-1">
                                <input id="ord-sid" type="text" value="" onkeydown="if(event.key==='Enter')queryLOBAndSync()" placeholder="輸入代號按Enter" class="w-full bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 font-bold text-emerald-300">
                                <button onclick="queryLOBAndSync()" class="bg-slate-800 hover:bg-slate-700 px-2.5 rounded font-bold">查詢</button>
                            </div>
                        </div>
                        <div class="grid grid-cols-2 gap-2">
                            <div>
                                <label class="text-slate-400 text-[11px]">買賣方向</label>
                                <select id="ord-side" class="w-full mt-1 bg-slate-900 border border-slate-700 rounded px-2 py-1.5 font-bold">
                                    <option value="BUY">買進 (BUY)</option>
                                    <option value="SELL">賣出 (SELL)</option>
                                </select>
                            </div>
                            <div>
                                <label class="text-slate-400 text-[11px]">委託類型</label>
                                <select id="ord-type" onchange="togglePriceInput()" class="w-full mt-1 bg-slate-900 border border-slate-700 rounded px-2 py-1.5 font-bold">
                                    <option value="LIMIT">限價排隊單</option>
                                    <option value="MARKET">市價穿透單</option>
                                </select>
                            </div>
                        </div>
                        <div class="grid grid-cols-2 gap-2">
                            <div>
                                <label class="text-slate-400 text-[11px]">委託價格</label>
                                <input id="ord-price" type="number" step="0.05" class="w-full mt-1 bg-slate-900 border border-slate-700 rounded px-2 py-1.5 font-bold text-amber-300">
                            </div>
                            <div>
                                <label class="text-slate-400 text-[11px]">委託股數</label>
                                <input id="ord-shares" type="number" step="1000" value="1000" class="w-full mt-1 bg-slate-900 border border-slate-700 rounded px-2 py-1.5 font-bold">
                            </div>
                        </div>
                        <button onclick="submitSimOrder()" class="w-full bg-sky-600 hover:bg-sky-500 text-white font-bold py-2 rounded-lg shadow transition text-xs">
                            🚀 送出委託並進入撮合佇列
                        </button>
                        <div id="ord-msg" class="text-[11px] text-slate-400"></div>
                    </div>
                </div>
            </div>

            <!-- 下排 12 欄：即時委託佇列進度 + 我的模擬庫存部位 -->
            <div class="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-2 border-t border-slate-800">
                <div class="lg:col-span-7 bg-slate-950 border border-slate-800 rounded-xl p-3.5 overflow-x-auto">
                    <h3 class="text-xs font-bold text-sky-300 mb-2">⏳ 即時委託佇列等待監控 (點擊列同步切換K線與下方圖表)</h3>
                    <div class="max-h-44 overflow-y-auto">
                        <table class="w-full text-xs text-left">
                            <thead class="bg-slate-900 text-slate-400 sticky top-0">
                                <tr><th class="p-1.5">標的/方向</th><th class="p-1.5">委託價/股數</th><th class="p-1.5">佇列消化進度</th><th class="p-1.5">等待秒數</th><th class="p-1.5">狀態/操作</th></tr>
                            </thead>
                            <tbody id="sim-orders-tbody" class="divide-y divide-slate-800"></tbody>
                        </table>
                    </div>
                </div>
                <div class="lg:col-span-5 bg-slate-950 border border-slate-800 rounded-xl p-3.5 space-y-2">
                    <h4 class="text-xs font-bold text-emerald-300">💼 我的已成交模擬庫存部位 (點擊同步看K線與賣出)</h4>
                    <div id="sim-pos-list" class="flex flex-wrap gap-2 text-xs max-h-44 overflow-y-auto"></div>
                </div>
            </div>
        </div>

        <!-- 區塊 2.5：🏆 雙軌績效排行榜 (人機對決 100萬實戰榜 + AI 純盲測個股多維績效榜) -->
        <div class="bg-slate-900 border-2 border-amber-500/60 rounded-xl p-5 space-y-5 shadow-2xl">
            <div class="flex flex-wrap justify-between items-center gap-3 border-b border-slate-800 pb-3">
                <div>
                    <h2 class="text-xl font-extrabold text-amber-400">🏆 量化實戰績效排行榜 (Performance Leaderboard)</h2>
                    <p class="text-xs text-slate-400 mt-0.5">即時對決：人機 100 萬實戰報酬排名 vs 全市場上市股 100% 零結果論純盲測績效英雄榜</p>
                </div>
                <div class="flex flex-wrap gap-1.5 text-xs">
                    <button id="lb-tab-return" onclick="switchStockRank('by_return')" class="bg-amber-600 text-white px-3 py-1.5 rounded-lg font-bold">🔥 盲測報酬率 Top15</button>
                    <button id="lb-tab-sharpe" onclick="switchStockRank('by_sharpe')" class="bg-slate-800 hover:bg-slate-700 text-slate-300 px-3 py-1.5 rounded-lg font-bold">⭐ 盲測夏普值 Top15</button>
                    <button id="lb-tab-alpha" onclick="switchStockRank('by_alpha')" class="bg-slate-800 hover:bg-slate-700 text-slate-300 px-3 py-1.5 rounded-lg font-bold">💎 超額 Alpha Top15</button>
                    <button id="lb-tab-val" onclick="switchStockRank('by_val_sharpe')" class="bg-slate-800 hover:bg-slate-700 text-slate-300 px-3 py-1.5 rounded-lg font-bold">🛡️ 驗證期優選 Top15</button>
                </div>
            </div>

            <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <!-- 左側 5 欄：👑 人機對決 100萬本金實戰績效榜 -->
                <div class="lg:col-span-5 bg-slate-950 border border-slate-800 rounded-xl p-4 overflow-x-auto">
                    <h3 class="text-sm font-bold text-emerald-300 mb-2.5">👑 人機對決：100 萬本金實戰總資產排行榜</h3>
                    <table class="w-full text-xs text-left">
                        <thead class="bg-slate-900 text-slate-400 border-b border-slate-800">
                            <tr>
                                <th class="p-2">名次</th>
                                <th class="p-2">參賽者 (AI / 大盤 / 用戶)</th>
                                <th class="p-2 text-right">當前總權益 (NT$)</th>
                                <th class="p-2 text-right">累計報酬 / 損益</th>
                            </tr>
                        </thead>
                        <tbody id="lb-human-ai-tbody" class="divide-y divide-slate-800/80"></tbody>
                    </table>
                </div>

                <!-- 右側 7 欄：🔥 AI 個股 100% 純盲測績效英雄榜 -->
                <div class="lg:col-span-7 bg-slate-950 border border-slate-800 rounded-xl p-4 overflow-x-auto">
                    <h3 id="lb-stock-title" class="text-sm font-bold text-amber-300 mb-2.5">🔥 全市場 AI 純盲測淨報酬率 Top 15 英雄榜 (點擊列切換圖表與五檔下單)</h3>
                    <div class="max-h-72 overflow-y-auto">
                        <table class="w-full text-xs text-left">
                            <thead class="bg-slate-900 text-slate-400 sticky top-0 border-b border-slate-800">
                                <tr>
                                    <th class="p-2">名次</th>
                                    <th class="p-2">股票 (產業)</th>
                                    <th class="p-2">三階主幹鏈路</th>
                                    <th class="p-2 text-right">驗證SR ➔ 盲測SR</th>
                                    <th class="p-2 text-right">盲測淨報酬 (Alpha)</th>
                                    <th class="p-2 text-right">最大回撤 / 勝率</th>
                                </tr>
                            </thead>
                            <tbody id="lb-stocks-tbody" class="divide-y divide-slate-800/80"></tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>

        

        <!-- 區塊 0：📡 台股盤中即時戰情室 (09:00開盤決策 + 供應鏈即時共振 + 持倉ATR停損與熔斷監控) -->
        <div class="bg-slate-900 border-2 border-cyan-500/70 rounded-xl p-5 space-y-5 shadow-2xl">
            <div class="flex flex-wrap justify-between items-center gap-3 border-b border-slate-800 pb-3">
                <div>
                    <h2 class="text-xl font-extrabold text-cyan-300">📡 台股盤中即時戰情室 (09:00 開盤決策・即時供應鏈共振・ATR 停損與熔斷風控)</h2>
                    <p class="text-xs text-slate-400 mt-0.5">09:00–13:35 每 60 秒抓即時報價並還原預估全天量 (絕不汙染日K歷史)；14:15 盤後強制定盤並自動重算明日訊號</p>
                </div>
                <div class="flex flex-wrap items-center gap-2 text-xs">
                    <span id="live-mode-badge" class="bg-cyan-950 border border-cyan-500/60 text-cyan-200 px-3 py-1.5 rounded-lg font-bold">讀取盤中戰情狀態中...</span>
                    <span id="live-meta-badge" class="bg-slate-950 border border-slate-700 text-slate-300 px-2.5 py-1.5 rounded-lg font-mono">追蹤: -- 檔</span>
                    <button onclick="loadIntradayLive(true)" class="bg-cyan-700 hover:bg-cyan-600 text-white px-3 py-1.5 rounded-lg font-bold transition">🔄 立即抓即時價</button>
                </div>
            </div>

            <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <!-- 左 6 欄：🎯 今日 09:00 開盤實戰建倉決策 -->
                <div class="lg:col-span-6 bg-slate-950/90 border border-slate-800 rounded-xl p-4 space-y-3 overflow-x-auto">
                    <div class="flex justify-between items-center">
                        <h3 class="text-sm font-bold text-emerald-300">🎯 1. 今日 09:00 開盤實戰建倉 Top 5 (自動跳空漲停/多頭濾網)</h3>
                        <span class="text-[11px] text-slate-400">以真實 09:00 開盤價計算即時損益</span>
                    </div>
                    <table class="w-full text-xs text-left border-collapse">
                        <thead class="bg-slate-900 text-slate-400 border-b border-slate-800">
                            <tr>
                                <th class="p-2">標的 / 主幹鏈</th>
                                <th class="p-2 text-center">AI 信心 / 驗證SR</th>
                                <th class="p-2 text-right">權重 / 股數</th>
                                <th class="p-2 text-right">開盤跳空 / 開➔現</th>
                                <th class="p-2 text-right">開盤至今損益</th>
                            </tr>
                        </thead>
                        <tbody id="live-open-tbody" class="divide-y divide-slate-800/70"></tbody>
                    </table>
                    <div id="live-skipped-box" class="text-[11px] text-amber-300/90 bg-slate-900/80 border border-slate-800 rounded-lg p-2.5"></div>
                </div>

                <!-- 右 6 欄：🛡️ 盤中持倉即時損益 & ATR停損/熔斷預警 -->
                <div class="lg:col-span-6 bg-slate-950/90 border border-slate-800 rounded-xl p-4 space-y-3 overflow-x-auto">
                    <div class="flex justify-between items-center">
                        <h3 class="text-sm font-bold text-rose-300">🛡️ 3. 盤中持倉即時風控預警 (ATR收盤停損線 & -10%黑天鵝熔斷)</h3>
                        <span class="text-[11px] text-slate-400">13:00 後若破停損線自動亮起尾盤出場預警</span>
                    </div>
                    <table class="w-full text-xs text-left border-collapse">
                        <thead class="bg-slate-900 text-slate-400 border-b border-slate-800">
                            <tr>
                                <th class="p-2">來源 / 標的</th>
                                <th class="p-2 text-right">成本 ➔ 現價</th>
                                <th class="p-2 text-right">波段未實現損益</th>
                                <th class="p-2 text-right">收盤停損 / 熔斷</th>
                                <th class="p-2">即時風控狀態</th>
                            </tr>
                        </thead>
                        <tbody id="live-risk-tbody" class="divide-y divide-slate-800/70"></tbody>
                    </table>
                </div>
            </div>

            <!-- 下全寬度：⚡ 盤中即時三階供應鏈共振雷達 -->
            <div class="bg-slate-950/90 border border-slate-800 rounded-xl p-4 overflow-x-auto">
                <div class="flex flex-wrap justify-between items-center mb-2.5 gap-2">
                    <h3 class="text-sm font-bold text-amber-300">⚡ 2. 盤中即時三階供應鏈共振雷達 (上游盤中帶量急拉 ➔ 下游蓄勢補漲 Top 12)</h3>
                    <span class="text-[11px] text-slate-400">點擊任一列即可切換下方三階圖譜與五檔委託簿</span>
                </div>
                <div class="max-h-60 overflow-y-auto">
                    <table class="w-full text-xs text-left border-collapse">
                        <thead class="bg-slate-900 text-slate-400 sticky top-0 border-b border-slate-800">
                            <tr>
                                <th class="p-2">下游目標股</th>
                                <th class="p-2 text-right">即時共振分</th>
                                <th class="p-2 text-right">AI 看多 / 驗證SR</th>
                                <th class="p-2 text-right">上游盤中動能</th>
                                <th class="p-2 text-right">目標現價 / 漲跌</th>
                                <th class="p-2">即時共振訊號</th>
                                <th class="p-2">上游節點即時盤中報價與預估爆量</th>
                            </tr>
                        </thead>
                        <tbody id="live-res-tbody" class="divide-y divide-slate-800/70"></tbody>
                    </table>
                </div>
            </div>
        </div>

        <!-- 區塊 1：100萬本金 (NT$ 1,000,000) 自然神經每日開盤模擬收益與專業交割明細 -->
        <div class="bg-slate-900 border-2 border-emerald-600/60 rounded-xl p-5 space-y-5 shadow-2xl">
            <div class="flex flex-wrap justify-between items-center border-b border-slate-800 pb-3">
                <div>
                    <h2 class="text-xl font-bold text-emerald-400">💰 自然神經網路「100 萬新台幣本金」每日開盤 (09:00) 動態資產配置與損益報告</h2>
                    <p class="text-xs text-slate-400 mt-0.5">🏛️ V3.0 機構級兩階段橫斷面 Alpha 版：還原權息 OHLC + Point-in-Time 流動性 + 嚴格非重疊動態圖譜(lag=5,7,10) + 3-Fold Walk-Forward + 真全市場基準 + 消融審計</p>
                </div>
                <span id="alloc-date-badge" class="bg-emerald-950 border border-emerald-500/50 text-emerald-300 text-xs font-mono px-3 py-1.5 rounded-lg">交割基準日: 載入中</span>
            </div>

            <!-- 4 大核心台幣資產指標卡 -->
            <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div class="bg-slate-950 border border-slate-800 rounded-xl p-4">
                    <div class="text-xs text-slate-400">組合當前總淨值 (初始本金 NT$ 1,000,000)</div>
                    <div id="cap-current" class="text-2xl font-extrabold text-emerald-400 mt-1">NT$ 1,000,000</div>
                    <div id="cap-cash-info" class="text-[11px] text-slate-500 mt-1">股票部位: -- | 避險現金: --</div>
                </div>
                <div class="bg-slate-950 border border-slate-800 rounded-xl p-4">
                    <div class="text-xs text-slate-400">樣本外累計稅後淨利 (Cumulative Net PnL)</div>
                    <div id="cap-profit" class="text-2xl font-extrabold text-rose-400 mt-1">+NT$ 0 (0.0%)</div>
                    <div class="text-[11px] text-slate-500 mt-1">已完整扣除台股雙向摩擦稅費</div>
                </div>
                <div class="bg-slate-950 border border-slate-800 rounded-xl p-4">
                    <div class="text-xs text-slate-400">最新交易日開盤 (09:00) 模擬交割損益</div>
                    <div id="cap-today" class="text-2xl font-extrabold text-amber-400 mt-1">NT$ 0 (0.0%)</div>
                    <div class="text-[11px] text-slate-500 mt-1">以 09:00 開盤價建倉至收盤/現價結算</div>
                </div>
                <div class="bg-slate-950 border border-slate-800 rounded-xl p-4">
                    <div class="text-xs text-slate-400">組合年化夏普比率 / 歷史最大回撤金額</div>
                    <div id="cap-risk" class="text-lg font-bold text-sky-300 mt-1">SR: 0.0 | MDD: -NT$ 0</div>
                    <div id="cap-winrate" class="text-[11px] text-slate-500 mt-1">交易日勝率: --%</div>
                </div>
            </div>

            <!-- 雙圖分離：左圖=100萬總資產成長曲線 (純折線) | 右圖=每日台幣淨損益獨立柱狀圖 -->
            <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <div class="lg:col-span-7 bg-slate-950/80 border border-slate-800 rounded-xl p-4">
                    <div class="flex justify-between items-center mb-2">
                        <h3 class="text-sm font-bold text-emerald-300">📈 100 萬本金總資產成長曲線 (NT$) vs 大盤等權重基準</h3>
                        <span class="text-[11px] text-sky-300">💡 滑鼠移上可看當日買進股票，點擊任一天可展開下方完整帳冊</span>
                    </div>
                    <div id="portfolio-100w-chart" style="width: 100%; height: 310px;"></div>
                </div>
                <div class="lg:col-span-5 bg-slate-950/80 border border-slate-800 rounded-xl p-4">
                    <div class="flex justify-between items-center mb-2">
                        <h3 class="text-sm font-bold text-amber-300">📊 每日開盤交割台幣淨損益獨立柱狀圖 (NT$)</h3>
                        <span class="text-[11px] text-slate-400">紅柱 = 當日獲利 | 綠柱 = 當日虧損 (點擊柱子可查當天買啥)</span>
                    </div>
                    <div id="daily-pnl-bar-chart" style="width: 100%; height: 310px;"></div>
                </div>
            </div>

            <!-- 🎯 每日開盤 (09:00) 100 萬資金配置與模擬損益明細 (支援查閱歷史任一天買進明細) -->
            <div class="bg-slate-950/90 border border-slate-800 rounded-xl p-4 overflow-x-auto">
                <div class="flex flex-wrap justify-between items-center mb-3 gap-3">
                    <div>
                        <h3 id="ledger-title" class="text-base font-bold text-amber-300">🎯 每日開盤 (09:00) 100 萬資金配置與模擬交割損益明細表</h3>
                        <p class="text-xs text-slate-400">可點擊上方圖表任一日期、或使用右側日期切換器，查閱歷史每一天 09:00 開盤買進的股票與損益</p>
                    </div>
                    <div class="flex items-center gap-1.5 bg-slate-900 border border-slate-700 rounded-lg p-1.5 text-xs">
                        <button onclick="stepHistoryDate(-1)" class="bg-slate-800 hover:bg-slate-700 px-2.5 py-1 rounded text-slate-200 font-bold">◀ 前一日</button>
                        <select id="history-date-select" onchange="selectHistoryDate(this.value)" class="bg-slate-950 border border-slate-700 text-emerald-300 font-mono font-bold rounded px-2.5 py-1"></select>
                        <button onclick="stepHistoryDate(1)" class="bg-slate-800 hover:bg-slate-700 px-2.5 py-1 rounded text-slate-200 font-bold">後一日 ▶</button>
                        <button onclick="selectHistoryDate('LATEST')" class="bg-emerald-700 hover:bg-emerald-600 text-white px-2.5 py-1 rounded font-bold ml-1">最新日</button>
                    </div>
                </div>
                <table class="w-full text-xs text-left border-collapse">
                    <thead class="bg-slate-900 text-slate-300 border-b border-slate-700 uppercase">
                        <tr>
                            <th class="p-2.5">下游狙擊標的 (產業)</th>
                            <th class="p-2.5">三階供應鏈觸發路徑 (Tier-2 源頭 ➔ Tier-1 中游 [Attention 權重])</th>
                            <th class="p-2.5 text-center">AI 看多置信度 / 個股 SR</th>
                            <th class="p-2.5 text-right">Softmax 配置權重 / 金額</th>
                            <th class="p-2.5 text-right">實際買入部位 (張/零股)</th>
                            <th class="p-2.5 text-right">09:00 開盤買價 ➔ 結算價</th>
                            <th class="p-2.5 text-right">手續費(6折)</th>
                            <th class="p-2.5 text-right">當日單筆淨損益 (NT$)</th>
                        </tr>
                    </thead>
                    <tbody id="alloc-tbody" class="divide-y divide-slate-800/80"></tbody>
                    <tfoot id="alloc-tfoot" class="bg-slate-900/90 font-bold border-t-2 border-slate-700 text-xs"></tfoot>
                </table>
            </div>
            <!-- 📜 AI 100萬帳戶：完整買進 ➔ 賣出已實現交割紀錄簿 (讓每一筆賣出與停利/停損都一目了然！) -->
            <div class="bg-slate-950/90 border border-slate-800 rounded-xl p-4 overflow-x-auto">
                <div class="flex flex-wrap justify-between items-center mb-2.5 gap-2">
                    <div>
                        <h3 class="text-sm font-bold text-rose-300">📜 AI 100萬波段帳戶「完整買進 ➔ 賣出已實現交割紀錄簿」(Realized Round-Trip Trades)</h3>
                        <p class="text-[11px] text-slate-400">清楚揭露 AI 每一筆賣出環節：移動停利鎖利、移動停損、AI波段轉弱、以及 7 天盤整汰弱留強換股 (皆已扣除雙邊手續費與 0.3% 證交稅)</p>
                    </div>
                    <span id="trades-count-badge" class="bg-slate-900 border border-slate-700 text-amber-300 text-xs font-mono px-3 py-1 rounded">已實現賣出筆數: 0 筆</span>
                </div>
                <div class="max-h-64 overflow-y-auto">
                    <table class="w-full text-xs text-left border-collapse">
                        <thead class="bg-slate-900 text-slate-400 sticky top-0 border-b border-slate-800">
                            <tr>
                                <th class="p-2">標的 (產業)</th>
                                <th class="p-2">買進日 @ 成本價</th>
                                <th class="p-2">賣出日 @ 出場價</th>
                                <th class="p-2 text-center">持有天數 / 波段最高價</th>
                                <th class="p-2">賣出觸發原因 (出場機制)</th>
                                <th class="p-2 text-right">股數 / 雙邊稅費</th>
                                <th class="p-2 text-right">該筆已實現淨損益 (NT$)</th>
                            </tr>
                        </thead>
                        <tbody id="completed-trades-tbody" class="divide-y divide-slate-800/70"></tbody>
                    </table>
                </div>
            </div>

        </div>

        
        <!-- 區塊 2.6：🧠 神經網路學習進步幅度 vs 實戰盲測勝率關係圖 -->
        <div class="bg-slate-900 border-2 border-purple-500/60 rounded-xl p-5 space-y-4 shadow-2xl">
            <div class="flex flex-wrap justify-between items-center gap-2 border-b border-slate-800 pb-3">
                <div>
                    <h2 class="text-xl font-extrabold text-purple-300">🧠 V3.0 3-Fold Walk-Forward 兩階段監督 Alpha 預測力與波段勝率校準圖</h2>
                    <p class="text-xs text-slate-400 mt-0.5">論文級實證驗證：左圖追蹤神經網路隨演化輪數進步對「整體盲測勝率」與「SellExitNet 賣出波段勝率」的影響；右圖呈現各股神經學習進步度與勝率之回歸關聯</p>
                </div>
                <span id="nn-corr-badge" class="bg-purple-950 border border-purple-500 text-purple-200 text-xs font-mono px-3 py-1.5 rounded-lg font-bold">進步度 vs 勝率相關係數 r = 計算中...</span>
            </div>
            <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <div class="lg:col-span-6 bg-slate-950/90 border border-slate-800 rounded-xl p-4">
                    <h3 class="text-sm font-bold text-purple-300 mb-2">📈 訓練演化曲線：驗證期預測力 (Val IC %) vs 全市場與高信心Top25% 盲測波段勝率 (%)</h3>
                    <div id="nn-evo-timeline-chart" style="width: 100%; height: 300px;"></div>
                </div>
                <div class="lg:col-span-6 bg-slate-950/90 border border-slate-800 rounded-xl p-4">
                    <h3 class="text-sm font-bold text-sky-300 mb-2">🔬 盲測信心校準圖：個股 AI 平均進場信心度 (X軸 %) vs 盲測真實波段勝率 (Y軸 含MTM %)</h3>
                    <div id="nn-evo-scatter-chart" style="width: 100%; height: 300px;"></div>
                </div>
            </div>
        </div>

        
        <!-- 區塊 2.7：🔬 消融實驗與因子中性化 Alpha 審計表 (回應頂刊論文標準：驗證三階圖神經網路真實貢獻) -->
        <div class="bg-slate-900 border-2 border-indigo-500/60 rounded-xl p-5 space-y-4 shadow-2xl">
            <div class="flex flex-wrap justify-between items-center gap-2 border-b border-slate-800 pb-3">
                <div>
                    <h2 class="text-xl font-extrabold text-indigo-300">🔬 3-Fold Walk-Forward 消融實驗 & 因子中性化 Alpha 審計表 (Ablation Study)</h2>
                    <p class="text-xs text-slate-400 mt-0.5">嚴格對照 4 組架構在相同 ~14個月滾動純盲測 OOS 表現，並以 OLS 控制「全市場大盤 Beta + 20日動能因子」檢驗真實超額 Alpha 與 t-stat</p>
                </div>
                <span class="bg-amber-950/90 border border-amber-500/60 text-amber-200 text-[11px] px-3 py-1.5 rounded-lg">⚠️ 學術揭露：回測池為現行上市股，具部分倖存者偏差，實盤預期應保守折減</span>
            </div>
            <div class="bg-slate-950/90 border border-slate-800 rounded-xl p-3 overflow-x-auto">
                <table class="w-full text-xs text-left border-collapse">
                    <thead class="bg-slate-900 text-slate-300 border-b border-slate-700">
                        <tr>
                            <th class="p-2.5">消融對照模型</th>
                            <th class="p-2.5 text-right">OOS 橫斷面 IC (%)</th>
                            <th class="p-2.5 text-right">年化 ICIR</th>
                            <th class="p-2.5 text-right">10日 Top10%-Bot10% 多空差</th>
                            <th class="p-2.5 text-right">Top10% 10日扣費勝率</th>
                            <th class="p-2.5 text-right">Top15% 組合累計報酬 (SR)</th>
                            <th class="p-2.5 text-right">因子中性化年化 Alpha (t-stat)</th>
                            <th class="p-2.5">統計歸因判定</th>
                        </tr>
                    </thead>
                    <tbody id="ablation-tbody" class="divide-y divide-slate-800/80"></tbody>
                </table>
            </div>
        </div>

        <!-- 區塊 2：三階供應鏈領先傳導權重圖 (Left-to-Right DAG) + 單股樣本外回測診斷報告 (Quant Tear Sheet) -->
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <!-- 左側 5 欄：三階供應鏈領先-滯後傳導權重圖 + 節點量化拆解表 -->
            <div class="lg:col-span-5 bg-slate-900 border border-slate-700 rounded-xl p-5 flex flex-col justify-between space-y-4 shadow-xl">
                <div>
                    <div class="flex justify-between items-start border-b border-slate-800 pb-2.5">
                        <div>
                            <h3 id="graph-title" class="text-base font-bold text-emerald-300">🔗 三階供應鏈領先傳導權重圖</h3>
                            <p class="text-[11px] text-slate-400 mt-0.5">由左至右動能擴散：源頭上游 (Lag t-2~3) ➔ 核心中游 (Lag t-1~2) ➔ 下游目標 (Lag t)</p>
                        </div>
                    </div>
                    <!-- 三階層級圖例說明 -->
                    <div class="flex flex-wrap gap-2 mt-2.5 text-[11px]">
                        <span class="bg-purple-950/90 border border-purple-500 text-purple-200 px-2 py-0.5 rounded font-semibold">🟣 左欄：Tier-2 源頭上游 (A1, A2)</span>
                        <span class="bg-amber-950/90 border border-amber-500 text-amber-200 px-2 py-0.5 rounded font-semibold">🟠 中欄：Tier-1 核心中游 (B1, B2)</span>
                        <span class="bg-emerald-950/90 border border-emerald-500 text-emerald-200 px-2 py-0.5 rounded font-semibold">🟢 右欄：Tier-0 下游狙擊目標 (C)</span>
                    </div>
                    <div id="relation-chart" style="width: 100%; height: 290px;" class="mt-2"></div>
                </div>

                <!-- 供應鏈節點量化傳導拆解表 -->
                <div class="bg-slate-950 border border-slate-800 rounded-lg p-3 overflow-x-auto">
                    <div class="text-xs font-bold text-slate-300 mb-1.5">📋 供應鏈各階節點今日動能與 Attention 傳導權重明細</div>
                    <table class="w-full text-[11px] text-left">
                        <thead class="text-slate-400 border-b border-slate-800">
                            <tr>
                                <th class="py-1">供應鏈層級</th>
                                <th class="py-1">公司名稱 (代號 / 產業)</th>
                                <th class="py-1 text-right">最新收盤</th>
                                <th class="py-1 text-right">今日漲跌</th>
                                <th class="py-1 text-right">Attention 權重</th>
                            </tr>
                        </thead>
                        <tbody id="chain-nodes-tbody" class="divide-y divide-slate-800/60"></tbody>
                    </table>
                </div>
            </div>

            <!-- 右側 7 欄：單股樣本外量化回測診斷報告 (Out-of-Sample Quant Tear Sheet) -->
            <div class="lg:col-span-7 bg-slate-900 border border-slate-700 rounded-xl p-5 flex flex-col justify-between space-y-4 shadow-xl">
                <div>
                    <div class="flex flex-wrap justify-between items-center border-b border-slate-800 pb-2.5 gap-2">
                        <div>
                            <h3 id="equity-title" class="text-base font-bold text-emerald-300">📈 單股樣本外回測淨值診斷報告 (Out-of-Sample Tear Sheet)</h3>
                            <p id="equity-subtitle" class="text-[11px] text-slate-400 mt-0.5">嚴格切分前 70% 訓練期、後 30% 樣本外盲測期 (已扣除台股買賣手續費與 0.3% 證交稅)</p>
                        </div>
                        <span id="bt-period-badge" class="bg-slate-950 border border-slate-700 text-sky-300 text-xs font-mono px-2.5 py-1 rounded">樣本外盲測期: --</span>
                    </div>

                    <!-- 6 大機構級單股量化診斷指標卡 -->
                    <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 mt-3 text-xs">
                        <div class="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                            <div class="text-[11px] text-slate-400">年化夏普值 (SR)</div>
                            <div id="ts-sharpe" class="text-base font-extrabold text-emerald-400 mt-0.5">--</div>
                            <div id="ts-sharpe-grade" class="text-[10px] text-slate-500">--</div>
                        </div>
                        <div class="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                            <div class="text-[11px] text-slate-400">策略淨報酬 (Return)</div>
                            <div id="ts-return" class="text-base font-extrabold text-rose-400 mt-0.5">--%</div>
                            <div id="ts-bh" class="text-[10px] text-slate-500">基準 B&H: --%</div>
                        </div>
                        <div class="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                            <div class="text-[11px] text-slate-400">超額報酬 (Alpha α)</div>
                            <div id="ts-alpha" class="text-base font-extrabold text-amber-400 mt-0.5">--%</div>
                            <div class="text-[10px] text-slate-500">擊敗買進持有幅度</div>
                        </div>
                        <div class="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                            <div class="text-[11px] text-slate-400">最大回撤 (MDD)</div>
                            <div id="ts-mdd" class="text-base font-extrabold text-rose-300 mt-0.5">--%</div>
                            <div id="ts-calmar" class="text-[10px] text-slate-500">卡瑪比: --</div>
                        </div>
                        <div class="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                            <div class="text-[11px] text-slate-400">實戰日勝率 (WinRate)</div>
                            <div id="ts-winrate" class="text-base font-extrabold text-sky-300 mt-0.5">--%</div>
                            <div id="ts-holddays" class="text-[10px] text-slate-500">持倉天數: --/--</div>
                        </div>
                        <div class="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                            <div class="text-[11px] text-slate-400">明日 AI 看多置信度</div>
                            <div id="ts-signal" class="text-base font-extrabold text-amber-300 mt-0.5">--%</div>
                            <div id="ts-oppscore" class="text-[10px] text-slate-500">狙擊機會分: --</div>
                        </div>
                    </div>
                </div>

                <div id="equity-chart" style="width: 100%; height: 320px;"></div>
            </div>
        </div>

        <!-- 區塊 4：全市場潛在受惠狙擊排行榜 -->
        <div class="bg-slate-900 border border-slate-700 rounded-xl p-5 shadow-xl">
            <h2 class="text-lg font-bold mb-3 text-amber-400">⚡ 全市場「三階供應鏈共振：上游已動、下游未動」潛在受惠狙擊排行榜 (點擊任一列切換上方診斷報告)</h2>
            <div class="overflow-x-auto max-h-96 overflow-y-auto">
                <table class="w-full text-sm text-left">
                    <thead class="text-xs uppercase bg-slate-950 text-slate-400 sticky top-0">
                        <tr>
                            <th class="p-3">下游狙擊目標</th>
                            <th class="p-3">產業分類</th>
                            <th class="p-3">狙擊機會總分</th>
                            <th class="p-3">AI 明日看多置信度</th>
                            <th class="p-3">上游共振動能</th>
                            <th class="p-3">目標今日漲跌</th>
                            <th class="p-3">自動挖掘之三階供應鏈串接路徑 (Tier-2 源頭 ➔ Tier-1 中游 ➔ 目標)</th>
                            <th class="p-3">樣本外夏普值</th>
                            <th class="p-3">策略報酬 (基準)</th>
                            <th class="p-3">最大回撤</th>
                        </tr>
                    </thead>
                    <tbody id="opp-tbody" class="divide-y divide-slate-800"></tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        const port100wChart = echarts.init(document.getElementById('portfolio-100w-chart'));
        const dailyPnlChart = echarts.init(document.getElementById('daily-pnl-bar-chart'));
        let portfolioDailySeries = [];
        let selectedDateIdx = -1;
        const relChart = echarts.init(document.getElementById('relation-chart'));
        const eqChart = echarts.init(document.getElementById('equity-chart'));
        let currentTarget = null;
        const fmtTWD = (n) => 'NT$ ' + Number(Math.round(n)).toLocaleString('zh-TW');
        const DARK_TT = {
            backgroundColor: 'rgba(15, 23, 42, 0.96)',
            borderColor: '#475569',
            borderWidth: 1,
            padding: [10, 12],
            confine: true,
            textStyle: { color: '#e2e8f0', fontSize: 11.5 },
            extraCssText: 'box-shadow: 0 12px 28px rgba(0,0,0,0.7); border-radius: 10px; max-width: 560px; white-space: normal;'
        };

                async function openQCReport() {
            document.getElementById('qc-report-modal').classList.remove('hidden');
            document.getElementById('qc-report-body').innerText = '載入最新質檢文檔中...';
            const res = await fetch('/api/reports/latest');
            if (!res.ok) return;
            const d = await res.json();
            document.getElementById('qc-report-files').innerText = `最新檔案: ${d.latest_file} (共 ${d.files.length} 份歷史存檔)`;
            document.getElementById('qc-report-body').innerText = d.content || '尚無質檢文檔，等待模型產出...';
        }

        async function refreshStatus() {
            const res = await fetch('/api/status');
            if (res.status === 401) return location.reload();
            const d = await res.json();
            document.getElementById('daemon-crawler').innerText = `[爬蟲引擎] ${d.crawler_task}`;
            document.getElementById('daemon-ai').innerText = `[AI神經網路引擎] ${d.ai_task} (演化輪數: ${d.cycle_count} | 最新模型產出: ${d.last_model_updated_at || '-'})`;
            document.getElementById('pool-badge').innerText = `上市池: ${d.pool_size} 檔 | 已下載: ${d.crawled_count} 檔 | 已建模: ${d.trained_models} 檔`;
            if (d.server_time) {
                document.getElementById('ui-server-time').innerText = `🕒 系統台灣時間: ${d.server_time} | ${d.market_status}`;
                document.getElementById('ui-k-range').innerText = `📅 還原權息歷史K線總區間 (3-Fold 滾動訓練/驗證): ${d.k_min_date} ➔ ${d.k_max_date}`;
                document.getElementById('ui-bt-range').innerText = `🧪 3-Fold 滾動 Walk-Forward 純盲測 OOS 期 (~40%): ${d.bt_start_date} ➔ ${d.bt_end_date}`;
            }
        }

        function buildDayHoldingsTooltip(dayObj) {
            if (!dayObj) return '';
            const ds = dayObj.daily_pnl_twd >= 0 ? '+' : '';
            let html = `<div class="text-xs font-mono space-y-1" style="min-width:300px; max-width:520px; white-space:normal; line-height:1.45;">` +
                `<div class="border-b border-slate-700 pb-1"><b>📅 交易日: ${dayObj.date}</b> (點擊圖表可載入當日完整交割表)</div>` +
                `<div>💰 當日總資產: <b class="text-emerald-400">${fmtTWD(dayObj.capital_twd)}</b> (基準: ${fmtTWD(dayObj.benchmark_twd)})</div>` +
                `<div>📊 當日開盤交割損益: <b class="${dayObj.daily_pnl_twd>=0?'text-rose-400':'text-emerald-400'}">${ds}${fmtTWD(dayObj.daily_pnl_twd)} (${ds}${dayObj.daily_ret_pct}%)</b></div>`;

            const hList = dayObj.holdings || [];
            if (hList.length === 0) {
                html += `<div class="text-slate-400 pt-1">🛡️ 當日無符合條件標的，100% 全現金避險</div>`;
            } else {
                html += `<div class="pt-1 text-amber-300 font-bold">🎯 當日 09:00 開盤買進持股 (${hList.length} 檔):</div>`;
                hList.forEach(h => {
                    const hs = h.intraday_pnl_twd >= 0 ? '+' : '';
                    html += `<div class="text-[11px] text-slate-200">• <b>${h.name}(${h.stock_id})</b> [${h.weight_pct}% / ${fmtTWD(h.allocated_twd)}] 買 ${h.lots_str} @${h.open_price}➔${h.current_price} | <span class="${h.intraday_pnl_twd>=0?'text-rose-400':'text-emerald-400'} font-bold">${hs}${fmtTWD(h.intraday_pnl_twd)}</span></div>`;
                });
            }
            html += `</div>`;
            return html;
        }

        function renderLedgerForDayIndex(idx) {
            if (!portfolioDailySeries.length) return;
            if (idx < 0 || idx >= portfolioDailySeries.length) idx = portfolioDailySeries.length - 1;
            selectedDateIdx = idx;
            const dayObj = portfolioDailySeries[idx];
            const isLatest = (idx === portfolioDailySeries.length - 1);

            const selEl = document.getElementById('history-date-select');
            if (selEl) selEl.value = String(idx);

            document.getElementById('ledger-title').innerHTML = 
                `🎯 <span class="text-emerald-400 font-mono">[${dayObj.date}]</span> 開盤 (09:00) 100 萬資金配置與模擬交割損益明細表 ${isLatest ? '<span class="bg-emerald-900 text-emerald-200 text-xs px-2 py-0.5 rounded ml-2">最新交易日</span>' : '<span class="bg-sky-900 text-sky-200 text-xs px-2 py-0.5 rounded ml-2">歷史回放檢視</span>'}`;
            document.getElementById('alloc-date-badge').innerText = `檢視交割日期: ${dayObj.date}`;

            const atbody = document.getElementById('alloc-tbody');
            const atfoot = document.getElementById('alloc-tfoot');
            atbody.innerHTML = '';
            let sumInvested = 0, sumFee = 0, sumPnl = 0, sumWeight = 0;
            const allocs = dayObj.holdings || [];

            if (allocs.length === 0) {
                atbody.innerHTML = `<tr><td colspan="8" class="p-4 text-center text-slate-400">🛡️ ${dayObj.date} 當日無符合三階供應鏈共振條件之標的，系統採 100% 現金避險 (當日損益 NT$ 0)</td></tr>`;
            }

            allocs.forEach(a => {
                sumInvested += (a.allocated_twd || 0);
                sumFee += (a.fee_twd || 0);
                sumPnl += (a.intraday_pnl_twd || 0);
                sumWeight += (a.weight_pct || 0);

                const s = a.intraday_pnl_twd >= 0 ? '+' : '';
                const tr = document.createElement('tr');
                tr.className = "hover:bg-slate-900 cursor-pointer transition";
                tr.onclick = () => loadDetail(a.stock_id);
                tr.innerHTML = `
                    <td class="p-2.5"><span class="font-extrabold text-emerald-300 text-sm">${a.name} (${a.stock_id})</span><br><span class="text-[11px] text-slate-400">${a.group_name || '上市'}</span></td>
                    <td class="p-2.5 text-slate-300 font-mono text-[11px]">${a.leading_upstreams}</td>
                    <td class="p-2.5 text-center"><span class="bg-amber-950 border border-amber-600/60 text-amber-300 px-2 py-0.5 rounded font-bold">${a.ai_conviction_pct || 65.0}%</span><br><span class="text-[11px] text-slate-400">SR: ${a.stock_sharpe || '-'}</span></td>
                    <td class="p-2.5 text-right"><span class="text-amber-300 font-extrabold text-sm">${a.weight_pct}%</span><br><span class="text-slate-300 font-mono">${fmtTWD(a.allocated_twd)}</span></td>
                    <td class="p-2.5 text-right font-mono"><span class="text-sky-300 font-bold">${a.lots_str || (a.shares.toLocaleString()+' 股')}</span><br><span class="text-slate-500">共 ${a.shares.toLocaleString()} 股</span></td>
                    <td class="p-2.5 text-right font-mono">開盤 <b>${a.open_price}</b> ➔ 結算 <b>${a.current_price}</b><br><span class="${a.intraday_ret_pct>=0?'text-rose-400':'text-emerald-400'}">(${a.intraday_ret_pct>=0?'+':''}${a.intraday_ret_pct}%)</span></td>
                    <td class="p-2.5 text-right font-mono text-slate-400">${fmtTWD(a.fee_twd || 0)}</td>
                    <td class="p-2.5 text-right font-mono text-sm font-extrabold ${a.intraday_pnl_twd>=0?'text-rose-400':'text-emerald-400'}">${s}${fmtTWD(a.intraday_pnl_twd)}</td>
                `;
                atbody.appendChild(tr);
            });

            const baseCap = dayObj.start_capital_twd || dayObj.capital_twd;
            const cashReserve = Math.max(0, baseCap - sumInvested);
            const cashPct = baseCap > 0 ? ((cashReserve / baseCap) * 100).toFixed(1) : '10.0';
            if (isLatest) {
                document.getElementById('cap-cash-info').innerText = `股票投入: ${fmtTWD(sumInvested)} (${sumWeight.toFixed(1)}%) | 避險現金: ${fmtTWD(cashReserve)} (${cashPct}%)`;
            }

            const sumSign = sumPnl >= 0 ? '+' : '';
            atfoot.innerHTML = `
                <tr>
                    <td colspan="3" class="p-2.5 text-slate-300">📊 [${dayObj.date}] 資金配置結算 (當日未動用避險現金 Cash Reserve: <span class="text-emerald-300">${fmtTWD(cashReserve)} / ${cashPct}%</span> | 收盤總資產: <span class="text-amber-300">${fmtTWD(dayObj.capital_twd)}</span>)</td>
                    <td class="p-2.5 text-right text-amber-300">總股票曝險 ${sumWeight.toFixed(1)}%<br>${fmtTWD(sumInvested)}</td>
                    <td class="p-2.5 text-right text-slate-400">當日買進 ${allocs.length} 檔標的</td>
                    <td class="p-2.5 text-right text-slate-400">09:00 開盤建倉</td>
                    <td class="p-2.5 text-right text-slate-400">${fmtTWD(sumFee)}</td>
                    <td class="p-2.5 text-right text-sm ${sumPnl>=0?'text-rose-400':'text-emerald-400'}">${sumSign}${fmtTWD(sumPnl)}</td>
                </tr>
            `;
        }

        function selectHistoryDate(val) {
            if (!portfolioDailySeries.length) return;
            if (val === 'LATEST') {
                renderLedgerForDayIndex(portfolioDailySeries.length - 1);
            } else {
                renderLedgerForDayIndex(parseInt(val));
            }
        }

        function stepHistoryDate(delta) {
            if (!portfolioDailySeries.length) return;
            const cur = selectedDateIdx < 0 ? portfolioDailySeries.length - 1 : selectedDateIdx;
            const nextIdx = Math.max(0, Math.min(portfolioDailySeries.length - 1, cur + delta));
            renderLedgerForDayIndex(nextIdx);
        }

        port100wChart.on('click', (params) => {
            if (typeof params.dataIndex === 'number') renderLedgerForDayIndex(params.dataIndex);
        });
        dailyPnlChart.on('click', (params) => {
            if (typeof params.dataIndex === 'number') renderLedgerForDayIndex(params.dataIndex);
        });

        async function load100wPortfolio() {
            const res = await fetch('/api/portfolio/100w');
            if (!res.ok) return;
            const p = await res.json();
            portfolioDailySeries = p.daily_series || [];

            document.getElementById('cap-current').innerText = fmtTWD(p.current_capital);
            const ps = p.net_profit >= 0 ? '+' : '';
            const pel = document.getElementById('cap-profit');
            pel.innerText = `${ps}${fmtTWD(p.net_profit)} (${ps}${p.net_return_pct}%)`;
            pel.className = `text-2xl font-extrabold mt-1 ${p.net_profit >= 0 ? 'text-rose-400' : 'text-emerald-400'}`;

            const ts = p.today_pnl >= 0 ? '+' : '';
            const tel = document.getElementById('cap-today');
            tel.innerText = `${ts}${fmtTWD(p.today_pnl)} (${ts}${p.today_return_pct}%)`;
            tel.className = `text-2xl font-extrabold mt-1 ${p.today_pnl >= 0 ? 'text-rose-400' : 'text-emerald-400'}`;

            document.getElementById('cap-risk').innerText = `SR: ${p.portfolio_sharpe} | MDD: -${fmtTWD(p.max_drawdown_twd)} (-${p.max_drawdown_pct}%)`;
            document.getElementById('cap-winrate').innerText = `樣本外獲利交易日勝率: ${p.win_days_pct}%`;

            const dates = portfolioDailySeries.map(x => x.date);

            // 1. 左圖：純粹乾淨的 100 萬本金總資產成長曲線 (移除柱狀圖)
            port100wChart.setOption({
                tooltip: {
                    ...DARK_TT,
                    trigger: 'axis',
                    formatter: (params) => buildDayHoldingsTooltip(portfolioDailySeries[params[0].dataIndex])
                },
                legend: { data: ['AI神經網路 100萬本金總資產 (NT$)', '大盤等權重 100萬基準 (NT$)'], textStyle: { color: '#cbd5e1', fontSize: 11 } },
                grid: { left: '11%', right: '5%', bottom: '12%', top: '16%' },
                xAxis: { type: 'category', data: dates, axisLabel: { color: '#94a3b8' } },
                yAxis: { type: 'value', name: '總資產 (NT$)', scale: true, axisLabel: { color: '#10b981' }, splitLine: { lineStyle: { color: '#1e293b' } } },
                series: [
                    { name: 'AI神經網路 100萬本金總資產 (NT$)', type: 'line', data: portfolioDailySeries.map(x => x.capital_twd), smooth: true, lineStyle: { width: 3, color: '#10b981' }, itemStyle: { color: '#10b981' }, areaStyle: { color: 'rgba(16,185,129,0.15)' } },
                    { name: '大盤等權重 100萬基準 (NT$)', type: 'line', data: portfolioDailySeries.map(x => x.benchmark_twd), smooth: true, lineStyle: { width: 2, type: 'dashed', color: '#94a3b8' }, itemStyle: { color: '#94a3b8' } }
                ]
            }, true);

            // 2. 右圖：獨立的每日開盤交割台幣淨損益柱狀圖
            dailyPnlChart.setOption({
                tooltip: {
                    ...DARK_TT,
                    trigger: 'axis',
                    formatter: (params) => buildDayHoldingsTooltip(portfolioDailySeries[params[0].dataIndex])
                },
                legend: { data: ['每日開盤交割淨損益 (NT$)'], textStyle: { color: '#cbd5e1', fontSize: 11 } },
                grid: { left: '14%', right: '5%', bottom: '12%', top: '16%' },
                xAxis: { type: 'category', data: dates, axisLabel: { color: '#94a3b8' } },
                yAxis: { type: 'value', name: '單日損益 (NT$)', scale: true, axisLabel: { color: '#f59e0b' }, splitLine: { lineStyle: { color: '#1e293b' } } },
                series: [
                    {
                        name: '每日開盤交割淨損益 (NT$)', type: 'bar',
                        data: portfolioDailySeries.map(x => x.daily_pnl_twd),
                        itemStyle: { color: (pr) => pr.value >= 0 ? '#f43f5e' : '#10b981' }
                    }
                ]
            }, true);

            // 更新歷史日期下拉選單
            const selEl = document.getElementById('history-date-select');
            const prevIdx = selectedDateIdx;
            selEl.innerHTML = '';
            portfolioDailySeries.forEach((dObj, i) => {
                const s = dObj.daily_pnl_twd >= 0 ? '+' : '';
                const opt = document.createElement('option');
                opt.value = String(i);
                opt.innerText = `${dObj.date} (${s}${fmtTWD(dObj.daily_pnl_twd)} | 買進 ${(dObj.holdings||[]).length} 檔)`;
                selEl.appendChild(opt);
            });

            
            // 渲染「完整買進 ➔ 賣出已實現交割紀錄簿」
            const cTrades = p.completed_trades || [];
            const ctb = document.getElementById('completed-trades-tbody');
            const winTrades = cTrades.filter(t => t.realized_pnl_twd > 0).length;
            const totRealized = cTrades.reduce((acc, t) => acc + t.realized_pnl_twd, 0);
            const tSign2 = totRealized >= 0 ? '+' : '';
            document.getElementById('trades-count-badge').innerText =
                `已實現賣出: ${cTrades.length} 筆 | 交易勝率: ${cTrades.length ? Math.round(winTrades/cTrades.length*100) : 0}% | 累計已實現淨利: ${tSign2}${fmtTWD(totRealized)}`;
            ctb.innerHTML = cTrades.length ? '' : '<tr><td colspan="7" class="p-4 text-center text-slate-500">目前盲測區間內尚無已觸發賣出之結案波段單，持股續抱中...</td></tr>';
            cTrades.forEach(t => {
                const s = t.realized_pnl_twd >= 0 ? '+' : '';
                ctb.innerHTML += `
                    <tr class="hover:bg-slate-900 cursor-pointer" onclick="loadDetail('${t.stock_id}')">
                        <td class="p-2 font-bold text-emerald-300">${t.name} (${t.stock_id})<br><span class="text-[10px] text-slate-500 font-normal">${t.group_name}</span></td>
                        <td class="p-2 font-mono text-slate-300">${t.buy_date}<br>@ <b>${t.buy_price}</b></td>
                        <td class="p-2 font-mono text-amber-300">${t.sell_date}<br>@ <b>${t.sell_price}</b></td>
                        <td class="p-2 text-center font-mono"><b>${t.hold_days} 天</b><br><span class="text-[10px] text-slate-400">高點 ${t.peak_price}</span></td>
                        <td class="p-2 font-semibold text-slate-200">${t.sell_reason}</td>
                        <td class="p-2 text-right font-mono">${t.shares.toLocaleString()} 股<br><span class="text-[10px] text-slate-400">稅費 ${fmtTWD(t.total_fee_tax_twd)}</span></td>
                        <td class="p-2 text-right font-mono font-extrabold text-sm ${t.realized_pnl_twd>=0?'text-rose-400':'text-emerald-400'}">${s}${fmtTWD(t.realized_pnl_twd)}<br><span class="text-[11px]">(${s}${t.realized_ret_pct}%)</span></td>
                    </tr>
                `;
            });

            if (prevIdx >= 0 && prevIdx < portfolioDailySeries.length - 1) {
                renderLedgerForDayIndex(prevIdx);
            } else {
                renderLedgerForDayIndex(portfolioDailySeries.length - 1);
            }
        }

        async function loadOpportunities() {
            const res = await fetch('/api/opportunities');
            if (!res.ok) return;
            const data = await res.json();
            const tbody = document.getElementById('opp-tbody');
            tbody.innerHTML = '';
            data.opportunities.forEach((item, idx) => {
                if (!currentTarget && idx === 0) loadDetail(item.target_id);
                const ups = item.discovered_upstreams;
                let upTags = '';
                if (ups.length >= 4) {
                    upTags = `<div class="space-y-1 text-xs font-mono">` +
                        `<div><span class="bg-purple-950 border border-purple-500 text-purple-300 px-1.5 py-0.5 rounded">Tier-2 源頭</span> <b>${ups[2].name}(${ups[2].stock_id})</b> <span class="text-sky-400">➔</span> <span class="bg-amber-950 border border-amber-500 text-amber-300 px-1.5 py-0.5 rounded">Tier-1 中游</span> <b>${ups[0].name}(${ups[0].stock_id})</b> [${(ups[0].attention_weight*100).toFixed(1)}%] <span class="text-emerald-400">➔ 目標</span></div>` +
                        `<div><span class="bg-purple-950 border border-purple-500 text-purple-300 px-1.5 py-0.5 rounded">Tier-2 源頭</span> <b>${ups[3].name}(${ups[3].stock_id})</b> <span class="text-sky-400">➔</span> <span class="bg-amber-950 border border-amber-500 text-amber-300 px-1.5 py-0.5 rounded">Tier-1 中游</span> <b>${ups[1].name}(${ups[1].stock_id})</b> [${(ups[1].attention_weight*100).toFixed(1)}%] <span class="text-emerald-400">➔ 目標</span></div>` +
                        `</div>`;
                } else {
                    upTags = ups.map(u => `<span class="inline-block bg-slate-950 border border-slate-700 rounded px-2 py-0.5 text-xs mr-1">${u.name}(${u.stock_id}): ${(u.attention_weight*100).toFixed(1)}%</span>`).join('');
                }
                const tr = document.createElement('tr');
                tr.className = "hover:bg-slate-800/70 cursor-pointer transition";
                tr.onclick = () => loadDetail(item.target_id);
                tr.innerHTML = `<td class="p-3 font-bold text-emerald-300">${item.target_name} (${item.target_id})</td><td class="p-3 text-xs text-slate-400">${item.group_name}</td><td class="p-3 font-extrabold text-amber-400">${item.opportunity_score}</td><td class="p-3 font-bold">${(item.latest_ai_signal*100).toFixed(1)}%</td><td class="p-3 font-mono ${item.upstream_surge_index>0?'text-rose-400':'text-emerald-400'}">${item.upstream_surge_index>0?'+':''}${item.upstream_surge_index}</td><td class="p-3 font-mono ${item.target_today_return_pct>0?'text-rose-400':'text-emerald-400'}">${item.target_today_return_pct>0?'+':''}${item.target_today_return_pct}%</td><td class="p-3">${upTags}</td><td class="p-3 font-bold text-emerald-300">${item.backtest_metrics.sharpe_ratio}</td><td class="p-3 font-mono">${item.backtest_metrics.strategy_return_pct}% <span class="text-xs text-slate-400">(${item.backtest_metrics.benchmark_return_pct}%)</span></td><td class="p-3 font-mono text-rose-300">-${item.backtest_metrics.max_drawdown_pct}%</td>`;
                tbody.appendChild(tr);
            });
        }

        async function loadDetail(targetId) {
            if (!targetId) return;
            currentTarget = String(targetId).trim();
            loadLOB(currentTarget, false);
            const res = await fetch(`/api/backtest/${currentTarget}`);
            if (!res.ok) {
                document.getElementById('graph-title').innerText = `🔗 ${currentTarget} — 目前無 V3.2 模型分析資料 (流動性未達標或未收錄)`;
                document.getElementById('equity-title').innerText = `📈 ${currentTarget} — 目前無樣本外回測報告 (可正常使用下方即時五檔與模擬下單)`;
                document.getElementById('bt-period-badge').innerText = '無模型覆蓋';
                document.getElementById('chain-nodes-tbody').innerHTML = '<tr><td colspan="5" class="py-3 text-center text-slate-500">該標的尚無 V3.2 供應鏈模型</td></tr>';
                relChart.clear();
                eqChart.clear();
                return;
            }
            const d = await res.json();
            const m = d.metrics;

            // 1. 更新單股樣本外量化回測診斷指標卡 (Quant Tear Sheet)
            document.getElementById('equity-title').innerText = `📈 ${d.target_name} (${d.target_id}) [${d.target_group || '上市'}] — 樣本外量化回測診斷報告`;
            document.getElementById('bt-period-badge').innerText = `盲測區間: ${m.bt_start} ➔ ${m.bt_end} (${m.bt_days} 交易日)`;

            document.getElementById('ts-sharpe').innerText = m.sharpe;
            document.getElementById('ts-sharpe').className = `text-base font-extrabold mt-0.5 ${m.sharpe >= 1.5 ? 'text-emerald-400' : (m.sharpe > 0 ? 'text-amber-300' : 'text-rose-400')}`;
            document.getElementById('ts-sharpe-grade').innerText = m.sharpe >= 2.0 ? '🏆 機構級極優 (>2.0)' : (m.sharpe >= 1.0 ? '✅ 表現穩健 (>1.0)' : '⚠️ 波動偏高');

            const rSign = m.total_return >= 0 ? '+' : '';
            document.getElementById('ts-return').innerText = `${rSign}${m.total_return}%`;
            document.getElementById('ts-return').className = `text-base font-extrabold mt-0.5 ${m.total_return >= 0 ? 'text-rose-400' : 'text-emerald-400'}`;
            document.getElementById('ts-bh').innerText = `基準 B&H: ${m.bh_return >= 0 ? '+' : ''}${m.bh_return}%`;

            const aSign = m.alpha >= 0 ? '+' : '';
            document.getElementById('ts-alpha').innerText = `${aSign}${m.alpha}%`;
            document.getElementById('ts-alpha').className = `text-base font-extrabold mt-0.5 ${m.alpha >= 0 ? 'text-amber-400' : 'text-slate-400'}`;

            document.getElementById('ts-mdd').innerText = `-${m.mdd}%`;
            document.getElementById('ts-calmar').innerText = `卡瑪比 Calmar: ${m.calmar}`;

            document.getElementById('ts-winrate').innerText = `${m.win_rate}%`;
            document.getElementById('ts-holddays').innerText = `持倉天數: ${m.hold_days}/${m.bt_days} 天`;

            const sigPct = ((m.latest_signal || 0.5) * 100).toFixed(1);
            document.getElementById('ts-signal').innerText = `${sigPct}%`;
            document.getElementById('ts-oppscore').innerText = `狙擊機會分: ${m.opportunity_score}`;

            // 2. 繪製由左至右固定三階層級流向圖 (Left-to-Right 3-Tier Supply Chain Flow Diagram)
            document.getElementById('graph-title').innerText = `🔗 ${d.target_name} (${d.target_id}) 三階供應鏈領先傳導權重圖`;
            const upIds = d.upstream_ids || Object.keys(d.upstream_weights).filter(x => x !== d.target_id);
            const nStats = d.node_stats || {};
            const tStat = nStats[d.target_id] || { name: d.target_name, group: d.target_group || '上市', close: '-', today_ret_pct: m.target_today_ret || 0, weight: d.upstream_weights[d.target_id] || 0 };

            const fixedNodes = [];
            const fixedLinks = [];
            const chainTbody = document.getElementById('chain-nodes-tbody');
            chainTbody.innerHTML = '';

            const fmtNodeLabel = (sid, roleTag) => {
                const st = nStats[sid] || { name: d.stock_names[sid] || sid, today_ret_pct: 0, weight: d.upstream_weights[sid] || 0 };
                const rs = st.today_ret_pct >= 0 ? '+' : '';
                return `${roleTag}\n${st.name} (${sid})\n今日 ${rs}${st.today_ret_pct}% | 權重 ${(st.weight*100).toFixed(1)}%`;
            };

            // 右欄 (x: 560, y: 150): Tier-0 下游狙擊目標
            const targetNodeName = fmtNodeLabel(d.target_id, '🟢 [Tier-0 下游目標]');
            fixedNodes.push({
                name: targetNodeName, x: 560, y: 150, symbolSize: [145, 58], symbol: 'roundRect',
                itemStyle: { color: '#065f46', borderColor: '#10b981', borderWidth: 2.5 },
                label: { show: true, color: '#ecfdf5', fontSize: 11, fontWeight: 'bold', lineHeight: 15 }
            });

            const tier1Names = [];
            // 中欄 (x: 300, y: 75 & 225): Tier-1 核心中游 (B1, B2)
            [0, 1].forEach(idx => {
                if (idx >= upIds.length) return;
                const sid = upIds[idx];
                const w = d.upstream_weights[sid] || 0;
                const nName = fmtNodeLabel(sid, `🟠 [Tier-1 核心中游 B${idx+1}]`);
                tier1Names[idx] = nName;
                fixedNodes.push({
                    name: nName, x: 300, y: idx === 0 ? 75 : 225, symbolSize: [150, 54], symbol: 'roundRect',
                    itemStyle: { color: '#78350f', borderColor: '#f59e0b', borderWidth: 2 },
                    label: { show: true, color: '#fef3c7', fontSize: 10.5, lineHeight: 14 }
                });
                fixedLinks.push({
                    source: nName, target: targetNodeName,
                    value: `一階傳導 ${(w*100).toFixed(1)}%`,
                    lineStyle: { width: 2.5 + w * 10, color: '#f59e0b', curveness: idx === 0 ? -0.1 : 0.1 },
                    label: { show: true, formatter: '{c}', color: '#fcd34d', fontSize: 10, fontWeight: 'bold' }
                });
            });

            // 左欄 (x: 40, y: 75 & 225): Tier-2 源頭上游 (A1, A2)
            [2, 3].forEach(idx => {
                if (idx >= upIds.length) return;
                const sid = upIds[idx];
                const w = d.upstream_weights[sid] || 0;
                const nName = fmtNodeLabel(sid, `🟣 [Tier-2 源頭上游 A${idx-1}]`);
                fixedNodes.push({
                    name: nName, x: 40, y: idx === 2 ? 75 : 225, symbolSize: [150, 54], symbol: 'roundRect',
                    itemStyle: { color: '#581c87', borderColor: '#c084fc', borderWidth: 2 },
                    label: { show: true, color: '#f3e8ff', fontSize: 10.5, lineHeight: 14 }
                });
                const parentTarget = tier1Names[idx - 2] || targetNodeName;
                fixedLinks.push({
                    source: nName, target: parentTarget,
                    value: `源頭共振 ${(w*100).toFixed(1)}%`,
                    lineStyle: { width: 2 + w * 8, color: '#c084fc', curveness: 0 },
                    label: { show: true, formatter: '{c}', color: '#e9d5ff', fontSize: 10 }
                });
            });

            relChart.setOption({
                tooltip: { ...DARK_TT, trigger: 'item' },
                series: [{
                    type: 'graph', layout: 'none', roam: true,
                    edgeSymbol: ['none', 'arrow'], edgeSymbolSize: [6, 12],
                    data: fixedNodes, links: fixedLinks
                }]
            }, true);

            // 渲染下方供應鏈節點量化拆解表
            const renderNodeRow = (sid, badgeHtml) => {
                const st = nStats[sid] || { name: d.stock_names[sid] || sid, group: '上市', close: '-', today_ret_pct: 0, weight: d.upstream_weights[sid] || 0 };
                const rs = st.today_ret_pct >= 0 ? '+' : '';
                chainTbody.innerHTML += `
                    <tr class="hover:bg-slate-900">
                        <td class="py-1.5">${badgeHtml}</td>
                        <td class="py-1.5 font-bold text-slate-200">${st.name} (${sid}) <span class="text-slate-500 font-normal">[${st.group}]</span></td>
                        <td class="py-1.5 text-right font-mono">${st.close}</td>
                        <td class="py-1.5 text-right font-mono font-bold ${st.today_ret_pct>=0?'text-rose-400':'text-emerald-400'}">${rs}${st.today_ret_pct}%</td>
                        <td class="py-1.5 text-right font-mono font-bold text-amber-300">${(st.weight*100).toFixed(1)}%</td>
                    </tr>
                `;
            };
            if (upIds.length >= 3) renderNodeRow(upIds[2], '<span class="bg-purple-950 border border-purple-500 text-purple-300 px-1.5 py-0.5 rounded">Tier-2 源頭 A1</span>');
            if (upIds.length >= 4) renderNodeRow(upIds[3], '<span class="bg-purple-950 border border-purple-500 text-purple-300 px-1.5 py-0.5 rounded">Tier-2 源頭 A2</span>');
            if (upIds.length >= 1) renderNodeRow(upIds[0], '<span class="bg-amber-950 border border-amber-500 text-amber-300 px-1.5 py-0.5 rounded">Tier-1 中游 B1</span>');
            if (upIds.length >= 2) renderNodeRow(upIds[1], '<span class="bg-amber-950 border border-amber-500 text-amber-300 px-1.5 py-0.5 rounded">Tier-1 中游 B2</span>');
            renderNodeRow(d.target_id, '<span class="bg-emerald-950 border border-emerald-500 text-emerald-300 px-1.5 py-0.5 rounded">Tier-0 下游目標</span>');

            // 3. 繪製單股樣本外回測淨值曲線 (含專業 Tooltip 與 AI 持倉區間)
            eqChart.setOption({
                tooltip: {
                    ...DARK_TT,
                    trigger: 'axis',
                    formatter: (params) => {
                        const idx = params[0].dataIndex;
                        const pt = d.chart_data[idx] || {};
                        return `<div class="text-xs font-mono">` +
                            `<b>日期: ${pt.date}</b> (收盤: NT$ ${pt.close})<br/>` +
                            `🟢 兩階段橫斷面 Alpha 策略淨值: <b>${pt.strategy_equity}</b> (${((pt.strategy_equity-1)*100).toFixed(2)}%)<br/>` +
                            `⚪ Buy & Hold 基準淨值: <b>${pt.benchmark_equity}</b> (${((pt.benchmark_equity-1)*100).toFixed(2)}%)<br/>` +
                            `🎯 當日 AI 看多置信度: <b>${((pt.ai_conviction||0)*100).toFixed(1)}%</b> | 持倉狀態: <b>${pt.position ? '持有 (LONG)' : '空手避險 (CASH)'}</b>` +
                            `</div>`;
                    }
                },
                legend: { data: ['Wide&Deep 兩階段橫斷面 Alpha 策略淨值', 'Buy & Hold 買進持有基準淨值', 'AI 持倉區間 (1=持有, 0=空手)'], textStyle: { color: '#cbd5e1', fontSize: 11 } },
                grid: { left: '7%', right: '6%', bottom: '12%', top: '16%' },
                xAxis: { type: 'category', data: d.chart_data.map(x => x.date), axisLabel: { color: '#94a3b8' } },
                yAxis: [
                    { type: 'value', name: '累積淨值 (初始=1.0)', scale: true, axisLabel: { color: '#10b981' }, splitLine: { lineStyle: { color: '#1e293b' } } },
                    { type: 'value', min: 0, max: 3, show: false }
                ],
                series: [
                    { name: 'Wide&Deep 兩階段橫斷面 Alpha 策略淨值', type: 'line', data: d.chart_data.map(x => x.strategy_equity), smooth: true, lineStyle: { width: 3, color: '#10b981' }, itemStyle: { color: '#10b981' }, areaStyle: { color: 'rgba(16,185,129,0.1)' } },
                    { name: 'Buy & Hold 買進持有基準淨值', type: 'line', data: d.chart_data.map(x => x.benchmark_equity), smooth: true, lineStyle: { width: 2, type: 'dashed', color: '#94a3b8' }, itemStyle: { color: '#94a3b8' } },
                    { name: 'AI 持倉區間 (1=持有, 0=空手)', type: 'bar', yAxisIndex: 1, data: d.chart_data.map(x => x.position), itemStyle: { color: 'rgba(56,189,248,0.22)' } }
                ]
            }, true);
        }

        const lobDepthChart = echarts.init(document.getElementById('lob-depth-chart'));
        const lobKlineChart = echarts.init(document.getElementById('lob-kline-ai-chart'));

        async function loadKlineChart(stockId) {
            if (!stockId) return;
            const res = await fetch(`/api/stock/kline/${stockId}?days=90`);
            if (!res.ok) return;
            const d = await res.json();
            const bars = d.bars || [];
            const sm = d.summary || {};

            document.getElementById('kline-title').innerText =
                `🕯️ ${d.name} (${d.stock_id}) [${d.group_name}] ${sm.is_live ? '🟢 盤中即時K線' : '🌙 收盤日K'}`;
            const rs = (sm.day_ret_pct || 0) >= 0 ? '+' : '';
            document.getElementById('kline-tech-summary').innerHTML =
                `現價 <b class="${sm.day_ret_pct>=0?'text-rose-400':'text-emerald-400'}">${sm.close || '-'} (${rs}${sm.day_ret_pct || 0}%)</b> | ${sm.ma_align || ''} | RSI14: <b>${sm.rsi14 || '-'}</b>` +
                (sm.has_model ? `<br>🧠 AI看多: <b class="text-purple-300">${sm.ai_signal_pct}%</b> (前${(100-sm.rank_pct).toFixed(1)}%) | 風險: <b class="text-sky-300">${sm.sell_risk_pct}%</b> | ATR停損: <b class="text-amber-300">${sm.atr_stop}</b>` : '<br><span class="text-slate-500">無 V3.7 主模型覆蓋</span>');

            const vEl = document.getElementById('kline-nn-verdict');
            vEl.innerText = sm.verdict || sm.ma_align || '--';
            vEl.className = (sm.verdict || '').includes('🟢') ? 'bg-emerald-950 border border-emerald-500 text-emerald-300 text-xs font-bold px-2.5 py-1 rounded-lg'
                : ((sm.verdict || '').includes('🔴') ? 'bg-rose-950 border border-rose-500 text-rose-300 text-xs font-bold px-2.5 py-1 rounded-lg' : 'bg-slate-900 border border-slate-700 text-amber-300 text-xs font-bold px-2.5 py-1 rounded-lg');

            if (!bars.length) { lobKlineChart.clear(); return; }
            const dates = bars.map(b => b.date);
            const ohlc = bars.map(b => [b.open, b.close, b.low, b.high]);
            const vols = bars.map(b => ({ value: b.volume, itemStyle: { color: b.close >= b.open ? 'rgba(244,63,94,0.7)' : 'rgba(16,185,129,0.7)' } }));

            // 標記 AI 買進 (B) / 出場 (S) 轉折點
            const markPts = [];
            for (let i = 1; i < bars.length; i++) {
                if (bars[i].pos === 1 && bars[i-1].pos === 0) {
                    markPts.push({ name: 'B', value: 'AI買', coord: [bars[i].date, bars[i].low * 0.985], itemStyle: { color: '#f43f5e' }, symbolSize: 28, label: { fontSize: 9 } });
                } else if (bars[i].pos === 0 && bars[i-1].pos === 1) {
                    markPts.push({ name: 'S', value: 'AI賣', coord: [bars[i].date, bars[i].high * 1.015], itemStyle: { color: '#10b981' }, symbolSize: 28, label: { fontSize: 9 } });
                }
            }
            const stopLines = sm.atr_stop ? [{ yAxis: sm.atr_stop, name: 'ATR停損', lineStyle: { color: '#f59e0b', type: 'dashed', width: 1.5 }, label: { formatter: 'ATR停損 ' + sm.atr_stop, color: '#fbbf24', fontSize: 10 } }] : [];

            lobKlineChart.setOption({
                tooltip: { ...DARK_TT, trigger: 'axis', axisPointer: { type: 'cross' } },
                axisPointer: { link: [{ xAxisIndex: 'all' }] },
                legend: { data: ['日K', 'MA5', 'MA10', 'MA20', 'MA60', 'AI看多%', '跌勢風險%'], textStyle: { color: '#cbd5e1', fontSize: 10 }, top: 0 },
                grid: [
                    { left: '9%', right: '5%', top: '9%', height: '48%' },
                    { left: '9%', right: '5%', top: '61%', height: '13%' },
                    { left: '9%', right: '5%', top: '78%', height: '15%' }
                ],
                xAxis: [
                    { type: 'category', data: dates, boundaryGap: true, axisLabel: { show: false }, axisLine: { lineStyle: { color: '#334155' } } },
                    { type: 'category', gridIndex: 1, data: dates, boundaryGap: true, axisLabel: { show: false }, axisLine: { lineStyle: { color: '#334155' } } },
                    { type: 'category', gridIndex: 2, data: dates, boundaryGap: true, axisLabel: { color: '#94a3b8', fontSize: 10 }, axisLine: { lineStyle: { color: '#334155' } } }
                ],
                yAxis: [
                    { scale: true, axisLabel: { color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#1e293b' } } },
                    { gridIndex: 1, splitNumber: 2, axisLabel: { color: '#64748b', fontSize: 9, formatter: (v)=> v+'張' }, splitLine: { show: false } },
                    { gridIndex: 2, min: 0, max: 100, splitNumber: 2, axisLabel: { color: '#c084fc', fontSize: 9, formatter: '{value}%' }, splitLine: { lineStyle: { color: '#1e293b' } } }
                ],
                dataZoom: [{ type: 'inside', xAxisIndex: [0, 1, 2], start: 25, end: 100 }],
                series: [
                    { name: '日K', type: 'candlestick', data: ohlc, itemStyle: { color: '#f43f5e', color0: '#10b981', borderColor: '#f43f5e', borderColor0: '#10b981' }, markPoint: { data: markPts }, markLine: { symbol: 'none', data: stopLines } },
                    { name: 'MA5', type: 'line', data: bars.map(b => b.ma5), smooth: true, showSymbol: false, lineStyle: { width: 1.2, color: '#fbbf24' } },
                    { name: 'MA10', type: 'line', data: bars.map(b => b.ma10), smooth: true, showSymbol: false, lineStyle: { width: 1.2, color: '#38bdf8' } },
                    { name: 'MA20', type: 'line', data: bars.map(b => b.ma20), smooth: true, showSymbol: false, lineStyle: { width: 1.5, color: '#c084fc' } },
                    { name: 'MA60', type: 'line', data: bars.map(b => b.ma60), smooth: true, showSymbol: false, lineStyle: { width: 1.2, type: 'dashed', color: '#94a3b8' } },
                    { name: '成交量', type: 'bar', xAxisIndex: 1, yAxisIndex: 1, data: vols },
                    { name: 'AI看多%', type: 'line', xAxisIndex: 2, yAxisIndex: 2, data: bars.map(b => b.ai_conv), smooth: true, showSymbol: false, lineStyle: { width: 2, color: '#c084fc' }, markLine: { symbol: 'none', silent: true, data: [{ yAxis: 52, lineStyle: { color: '#64748b', type: 'dotted' } }] } },
                    { name: '跌勢風險%', type: 'line', xAxisIndex: 2, yAxisIndex: 2, data: bars.map(b => b.nn_sell), smooth: true, showSymbol: false, lineStyle: { width: 1.5, type: 'dashed', color: '#f97316' } }
                ]
            }, true);
        }

        let latestLobData = null;

        async function queryLOBAndSync() {
            const sid = document.getElementById('ord-sid').value.trim();
            if (!sid) return;
            await loadDetail(sid);
        }

        async function syncChartFromLOB() {
            const sid = document.getElementById('ord-sid').value.trim();
            if (!sid) return;
            await loadDetail(sid);
            document.getElementById('graph-title').scrollIntoView({ behavior: 'smooth', block: 'center' });
        }

        function applyAISuggestOrder() {
            if (!latestLobData || !latestLobData.nn_insight) return;
            const nn = latestLobData.nn_insight;
            document.getElementById('ord-side').value = 'BUY';
            document.getElementById('ord-type').value = nn.rec_order_type || 'LIMIT';
            document.getElementById('ord-price').value = nn.rec_price || latestLobData.bids[0].price;
            document.getElementById('ord-shares').value = nn.rec_shares || 1000;
            togglePriceInput();
            const msgEl = document.getElementById('ord-msg');
            msgEl.className = 'text-xs text-purple-300 pt-1 font-bold';
            msgEl.innerText = nn.has_model
                ? `🤖 已帶入 AI 風險平價買單 (${nn.rec_weight_pct}% 權重 = ${(nn.rec_shares||0).toLocaleString()} 股 @ ${nn.rec_price} | 建議收盤停損 ${nn.atr_stop_suggest})`
                : `🤖 已帶入基準買單 (${(nn.rec_shares||1000).toLocaleString()} 股 @ ${nn.rec_price})`;
        }

        async function loadLOB(stockId, isBgRefresh = false) {
            if (!stockId) return;
            if (!isBgRefresh) loadKlineChart(stockId);
            const sidInput = document.getElementById('ord-sid');
            // 僅在使用者主動切換標的時更新輸入框；背景定時刷新絕不打斷或跳回輸入框！
            if (!isBgRefresh && document.activeElement !== sidInput) {
                sidInput.value = stockId;
            }
            const res = await fetch(`/api/sim/lob/${stockId}`);
            if (!res.ok) return;
            const d = await res.json();
            latestLobData = d;

            document.getElementById('lob-stock-title').innerText = `${d.stock_id} (${d.name}) 五檔委託佇列`;
            document.getElementById('lob-flow-rate').innerText = `平均消耗: ~${Math.round(d.avg_sec_outflow).toLocaleString()} 股/秒`;
            document.getElementById('lob-mid-price').innerText = `最新基準價: NT$ ${d.last_price} (Tick: ${d.tick_size})`;

            const mc = d.micro || {};
            document.getElementById('lob-micro-p').innerText = mc.micro_price ? `NT$ ${mc.micro_price}` : '--';
            document.getElementById('lob-spread').innerText = mc.spread_twd !== undefined ? `${mc.spread_twd} (${mc.spread_bps}bps)` : '--';
            const obiVal = mc.obi || 0;
            const obiEl = document.getElementById('lob-obi');
            obiEl.innerText = `${obiVal >= 0 ? '+' : ''}${obiVal} (${obiVal > 0.15 ? '買盤強' : (obiVal < -0.15 ? '賣壓重' : '均衡')})`;
            obiEl.className = obiVal > 0.15 ? 'text-rose-400 font-bold' : (obiVal < -0.15 ? 'text-emerald-400 font-bold' : 'text-slate-300');

            // 更新 🧠 神經網路微觀執行顧問卡
            const nn = d.nn_insight || {};
            if (nn.has_model) {
                document.getElementById('lob-ai-rank').innerText = `全市場前 ${(100 - nn.cs_rank_pct).toFixed(1)}%`;
                document.getElementById('lob-ai-metrics').innerHTML =
                    `看多: <b class="text-emerald-300">${nn.ai_signal_pct}%</b> | 跌勢風險: <b class="${nn.sell_risk_pct>=55?'text-rose-400':'text-sky-300'}">${nn.sell_risk_pct}%</b> | 建議停損: <b class="text-amber-300">${nn.atr_stop_suggest}</b> (-${nn.trail_pct}%)<br>` +
                    `<span class="text-[10px] text-slate-400">${nn.upstream_chain || ''}</span>`;
                document.getElementById('lob-ai-advice').innerText = nn.exec_advice;
                document.getElementById('lob-ai-fill-btn').innerText = `🤖 套用 AI 建議買單 (${(nn.rec_shares||0).toLocaleString()} 股 @ ${nn.rec_price})`;
            } else {
                document.getElementById('lob-ai-rank').innerText = '無模型覆蓋';
                document.getElementById('lob-ai-metrics').innerText = '未達流動性門檻或尚無模型';
                document.getElementById('lob-ai-advice').innerText = nn.exec_advice || '';
                document.getElementById('lob-ai-fill-btn').innerText = `🤖 帶入委買一 (${(nn.rec_shares||1000).toLocaleString()} 股 @ ${nn.rec_price})`;
            }

            if (!document.getElementById('ord-price').value || document.getElementById('ord-sid').dataset.last !== stockId) {
                document.getElementById('ord-price').value = d.bids[0].price;
                document.getElementById('ord-sid').dataset.last = stockId;
            }
            const asksTb = document.getElementById('lob-asks-tbody');
            asksTb.innerHTML = '';
            [...d.asks].reverse().forEach(a => {
                asksTb.innerHTML += `<tr class="hover:bg-slate-900 cursor-pointer" onclick="document.getElementById('ord-price').value=${a.price}"><td class="py-1 text-slate-400">委賣 ${a.level}</td><td class="text-right font-bold">${a.price}</td><td class="text-right">${a.shares.toLocaleString()} 股</td></tr>`;
            });
            const bidsTb = document.getElementById('lob-bids-tbody');
            bidsTb.innerHTML = '';
            d.bids.forEach(b => {
                bidsTb.innerHTML += `<tr class="hover:bg-slate-900 cursor-pointer" onclick="document.getElementById('ord-price').value=${b.price}"><td class="py-1 text-slate-400">委買 ${b.level}</td><td class="text-right font-bold">${b.price}</td><td class="text-right">${b.shares.toLocaleString()} 股</td></tr>`;
            });

            // 繪製 ECharts 五檔深度圖 (由賣5 -> 賣1 -> 買1 -> 買5，並標示我的排隊掛單 ⭐)
            const myPrices = new Set((d.user_active_orders || []).map(o => Number(o.avg_fill_price).toFixed(2)));
            const askRev = [...d.asks].reverse();
            const yLabels = [
                ...askRev.map(a => `賣${a.level} ${a.price}${myPrices.has(Number(a.price).toFixed(2)) ? ' ⭐' : ''}`),
                ...d.bids.map(b => `買${b.level} ${b.price}${myPrices.has(Number(b.price).toFixed(2)) ? ' ⭐' : ''}`),
            ];
            const barData = [
                ...askRev.map(a => ({ value: a.shares, itemStyle: { color: myPrices.has(Number(a.price).toFixed(2)) ? '#fbbf24' : '#10b981' } })),
                ...d.bids.map(b => ({ value: b.shares, itemStyle: { color: myPrices.has(Number(b.price).toFixed(2)) ? '#fbbf24' : '#f43f5e' } })),
            ];
            lobDepthChart.setOption({
                tooltip: { ...DARK_TT, trigger: 'axis', axisPointer: { type: 'shadow' } },
                grid: { left: '30%', right: '10%', top: '6%', bottom: '10%' },
                xAxis: { type: 'value', axisLabel: { color: '#64748b', fontSize: 10 }, splitLine: { lineStyle: { color: '#1e293b' } } },
                yAxis: { type: 'category', inverse: true, data: yLabels, axisLabel: { color: '#cbd5e1', fontSize: 10, fontFamily: 'monospace' } },
                series: [{ type: 'bar', data: barData, barWidth: '65%', label: { show: true, position: 'right', color: '#94a3b8', fontSize: 9, formatter: (p) => Math.round(p.value/1000) + '張' } }]
            }, true);
        }

        function togglePriceInput() {
            const t = document.getElementById('ord-type').value;
            document.getElementById('ord-price').disabled = (t === 'MARKET');
        }

                async function quickFillSell(sid, shares, price, orderType) {
            await loadDetail(sid);
            document.getElementById('ord-sid').value = sid;
            document.getElementById('ord-side').value = 'SELL';
            document.getElementById('ord-type').value = orderType;
            document.getElementById('ord-shares').value = shares;
            document.getElementById('ord-price').value = price;
            togglePriceInput();
            if (orderType === 'MARKET') {
                if (confirm(`確定要以市價單全數平倉賣出 ${sid} (${shares.toLocaleString()} 股)？`)) submitSimOrder();
            } else {
                document.getElementById('ord-msg').innerText = `已帶入 ${sid} 限價賣單 (${shares.toLocaleString()} 股)，請確認價格後點擊送出委託！`;
            }
        }

        async function submitSimOrder() {
            const payload = {
                stock_id: document.getElementById('ord-sid').value.trim(),
                side: document.getElementById('ord-side').value,
                order_type: document.getElementById('ord-type').value,
                price: parseFloat(document.getElementById('ord-price').value || 0),
                shares: parseInt(document.getElementById('ord-shares').value || 1000)
            };
            const msgEl = document.getElementById('ord-msg');
            const res = await fetch('/api/sim/order', {
                method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
            });
            const d = await res.json();
            if (!res.ok) {
                msgEl.className = "text-xs text-rose-400 pt-1 font-bold";
                msgEl.innerText = `❌ 下單失敗: ${d.detail}`;
            } else {
                msgEl.className = "text-xs text-emerald-400 pt-1 font-bold";
                msgEl.innerText = `✅ 已送入佇列 (${d.order_id})！前方排隊 ${d.initial_queue_shares.toLocaleString()} 股，預估等待 ~${d.est_wait_sec} 秒`;
                loadSimAccount();
            }
        }

        async function cancelSimOrder(oid) {
            await fetch(`/api/sim/cancel/${oid}`, { method: 'POST' });
            loadSimAccount();
        }

        async function loadSimAccount() {
            const res = await fetch('/api/sim/account');
            if (!res.ok) return;
            const d = await res.json();
            document.getElementById('sim-acc-badge').innerHTML = 
                `模擬帳戶總權益: <span class="text-emerald-400">${fmtTWD(d.total_equity_twd)}</span> | 可用現金: <span class="text-amber-300">${fmtTWD(d.cash_twd)}</span> | 排隊凍結款: ${fmtTWD(d.frozen_cash_twd)} | 已實現損益: ${fmtTWD(d.realized_pnl_twd)}`;

            const otb = document.getElementById('sim-orders-tbody');
            otb.innerHTML = '';
            d.orders.forEach(o => {
                const initQ = Math.max(1, o.initial_queue_shares);
                const remQ = o.rem_queue_shares;
                const pct = o.status === 'FILLED' ? 100 : Math.min(99, Math.round((initQ - remQ) / initQ * 100));
                const sideBadge = o.side === 'BUY' ? '<span class="text-rose-400 font-bold">買進</span>' : '<span class="text-emerald-400 font-bold">賣出</span>';
                const statusBadge = o.status === 'FILLED'
                    ? '<span class="bg-emerald-900/60 text-emerald-300 px-1.5 py-0.5 rounded">完全成交</span>'
                    : (o.status === 'CANCELLED' ? '<span class="text-slate-500">已撤單</span>'
                    : `<button onclick="event.stopPropagation(); cancelSimOrder('${o.order_id}')" class="bg-rose-900/70 hover:bg-rose-700 text-rose-200 px-2 py-0.5 rounded">排隊中(撤單)</button>`);

                otb.innerHTML += `
                    <tr class="hover:bg-slate-900 cursor-pointer transition" onclick="loadDetail('${o.stock_id}')">
                        <td class="p-1.5">${sideBadge} <b class="text-emerald-300">${o.stock_name}(${o.stock_id})</b><br><span class="text-slate-500">${o.order_type}</span></td>
                        <td class="p-1.5">@${o.avg_fill_price}<br>${o.filled_shares.toLocaleString()}/${o.order_shares.toLocaleString()}股</td>
                        <td class="p-1.5 w-44">
                            <div class="w-full bg-slate-900 rounded-full h-2.5 border border-slate-700 overflow-hidden">
                                <div class="bg-sky-500 h-2.5 transition-all duration-500" style="width: ${pct}%"></div>
                            </div>
                            <div class="text-[10px] ${o.note && (o.note.includes('無法成交') || o.note.includes('沒人買')) ? 'text-amber-300 font-bold' : 'text-slate-400'} mt-0.5">${o.status==='QUEUED' && o.note ? o.note : ('前方剩餘: '+remQ.toLocaleString()+' 股 ('+pct+'%)')}</div>
                        </td>
                        <td class="p-1.5">已等 <b>${o.elapsed_sec}s</b><br><span class="text-amber-300">${o.est_rem_sec > 0 ? '預估剩 ~'+o.est_rem_sec+'s' : '-'}</span></td>
                        <td class="p-1.5">${statusBadge}</td>
                    </tr>
                `;
            });

            const pList = document.getElementById('sim-pos-list');
            pList.innerHTML = d.positions.length ? '' : '<span class="text-slate-500">目前尚無成交庫存，請從左側五檔委託簿送出模擬單</span>';
            d.positions.forEach(p => {
                const s = p.unrealized_pnl >= 0 ? '+' : '';
                pList.innerHTML += `<div class="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 flex items-center gap-2">
                    <div onclick="loadDetail('${p.stock_id}')" class="cursor-pointer hover:text-emerald-300 transition"><b>${p.stock_name}(${p.stock_id})</b>: ${p.shares.toLocaleString()}股 | 均價 ${p.avg_cost} ➔ 現價 ${p.current_price} | <span class="${p.unrealized_pnl>=0?'text-rose-400':'text-emerald-400'} font-bold">${s}${fmtTWD(p.unrealized_pnl)} (${s}${p.unrealized_ret_pct}%)</span></div>
                    <button onclick="quickFillSell('${p.stock_id}', ${p.shares}, ${p.current_price}, 'LIMIT')" class="bg-amber-700 hover:bg-amber-600 text-white px-2 py-0.5 rounded text-[11px] font-bold">排隊賣出</button>
                    <button onclick="quickFillSell('${p.stock_id}', ${p.shares}, ${p.current_price}, 'MARKET')" class="bg-rose-700 hover:bg-rose-600 text-white px-2 py-0.5 rounded text-[11px] font-bold">⚡市價平倉</button>
                </div>`;
            });
        }

        
        let leaderboardData = null;
        let activeRankTab = 'by_return';

        function medalIcon(idx) {
            if (idx === 0) return '<span class="text-base">🥇</span>';
            if (idx === 1) return '<span class="text-base">🥈</span>';
            if (idx === 2) return '<span class="text-base">🥉</span>';
            return `<span class="font-mono text-slate-400 font-bold">#${idx+1}</span>`;
        }

        function switchStockRank(tabKey) {
            activeRankTab = tabKey;
            const tabMap = {
                'by_return': ['lb-tab-return', '🔥 全市場 AI 純盲測淨報酬率 Top 15 英雄榜 (點擊列切換圖表與五檔下單)'],
                'by_sharpe': ['lb-tab-sharpe', '⭐ 全市場 AI 純盲測夏普值 (Blind Sharpe) Top 15 英雄榜'],
                'by_alpha': ['lb-tab-alpha', '💎 全市場擊敗買進持有超額報酬 (Alpha α) Top 15 英雄榜'],
                'by_val_sharpe': ['lb-tab-val', '🛡️ 過去驗證期優選 (Val Sharpe — 零結果論選股依據) Top 15']
            };
            Object.entries(tabMap).forEach(([k, [btnId, title]]) => {
                const btn = document.getElementById(btnId);
                if (!btn) return;
                btn.className = (k === tabKey)
                    ? 'bg-amber-600 text-white px-3 py-1.5 rounded-lg font-bold shadow'
                    : 'bg-slate-800 hover:bg-slate-700 text-slate-300 px-3 py-1.5 rounded-lg font-bold';
                if (k === tabKey) document.getElementById('lb-stock-title').innerText = title;
            });
            renderStockLeaderboard();
        }

        function renderStockLeaderboard() {
            if (!leaderboardData || !leaderboardData.rankings) return;
            const list = leaderboardData.rankings[activeRankTab] || [];
            const tb = document.getElementById('lb-stocks-tbody');
            tb.innerHTML = '';
            list.forEach((s, i) => {
                const rs = s.total_return >= 0 ? '+' : '';
                const as = s.alpha >= 0 ? '+' : '';
                const tr = document.createElement('tr');
                tr.className = "hover:bg-slate-900 cursor-pointer transition";
                tr.onclick = () => loadDetail(s.stock_id);
                tr.innerHTML = `
                    <td class="p-2">${medalIcon(i)}</td>
                    <td class="p-2 font-bold text-emerald-300">${s.name} (${s.stock_id})<br><span class="text-[10px] text-slate-500 font-normal">${s.group_name}</span></td>
                    <td class="p-2 font-mono text-[10px] text-slate-300">${s.chain}</td>
                    <td class="p-2 text-right font-mono"><span class="text-slate-400">${s.val_sharpe}</span> ➔ <b class="${s.blind_sharpe>=1?'text-emerald-400':'text-amber-300'}">${s.blind_sharpe}</b></td>
                    <td class="p-2 text-right font-mono"><b class="${s.total_return>=0?'text-rose-400':'text-emerald-400'}">${rs}${s.total_return}%</b><br><span class="text-[10px] ${s.alpha>=0?'text-amber-300':'text-slate-500'}">α: ${as}${s.alpha}%</span></td>
                    <td class="p-2 text-right font-mono"><span class="text-rose-300">-${s.mdd}%</span><br><span class="text-[10px] text-sky-300">勝率 ${s.win_rate}%</span></td>
                `;
                tb.appendChild(tr);
            });
        }

        async function loadLeaderboard() {
            const res = await fetch('/api/leaderboard');
            if (!res.ok) return;
            leaderboardData = await res.json();

            const htb = document.getElementById('lb-human-ai-tbody');
            htb.innerHTML = '';
            (leaderboardData.human_vs_ai || []).forEach((item, i) => {
                const ps = item.net_pnl_twd >= 0 ? '+' : '';
                const rowBg = item.is_me ? 'bg-sky-950/50 border-l-2 border-sky-400' : (item.id === 'AI_NEURAL_FUND' ? 'bg-emerald-950/30' : '');
                htb.innerHTML += `
                    <tr class="${rowBg}">
                        <td class="p-2">${medalIcon(i)}</td>
                        <td class="p-2">
                            <div class="font-bold text-slate-100">${item.name}</div>
                            <div class="text-[10px] text-slate-400">${item.sharpe_or_trades} | <span class="text-amber-300">${item.note}</span></div>
                        </td>
                        <td class="p-2 text-right font-mono font-extrabold text-emerald-300">${fmtTWD(item.equity_twd)}</td>
                        <td class="p-2 text-right font-mono font-bold ${item.net_pnl_twd>=0?'text-rose-400':'text-emerald-400'}">${ps}${item.return_pct}%<br><span class="text-[10px]">${ps}${fmtTWD(item.net_pnl_twd)}</span></td>
                    </tr>
                `;
            });
            renderStockLeaderboard();
        }

                async function loadIntradayLive(forceRefresh = false) {
            const url = forceRefresh ? '/api/intraday/live?force=1' : '/api/intraday/live';
            const res = await fetch(url);
            if (!res.ok) return;
            const d = await res.json();
            const st = d.status || {};

            const modeEl = document.getElementById('live-mode-badge');
            modeEl.innerText = st.mode || '讀取中...';
            modeEl.className = st.is_intraday
                ? 'bg-emerald-950 border border-emerald-500 text-emerald-300 px-3 py-1.5 rounded-lg font-bold'
                : 'bg-cyan-950 border border-cyan-500/60 text-cyan-200 px-3 py-1.5 rounded-lg font-bold';
            document.getElementById('live-meta-badge').innerText =
                `更新: ${st.last_updated || '-'} | 追蹤: ${st.tracked_count || 0} 檔 | 預估量倍率: ${st.vol_proj_factor || 1}x`;

            // 1. 今日 09:00 開盤實戰建倉決策
            const otb = document.getElementById('live-open-tbody');
            const plans = d.open_action_plan || [];
            otb.innerHTML = plans.length ? '' : '<tr><td colspan="5" class="p-3 text-center text-slate-500">目前無符合開盤多頭與跳空濾網之新進場標的 (建議維持現金觀望)</td></tr>';
            plans.forEach(p => {
                const ps = p.live_pnl_twd >= 0 ? '+' : '';
                const gs = p.open_gap_pct >= 0 ? '+' : '';
                const os = p.intraday_oc_pct >= 0 ? '+' : '';
                otb.innerHTML += `
                    <tr class="hover:bg-slate-900 cursor-pointer" onclick="loadDetail('${p.stock_id}')">
                        <td class="p-2"><b class="text-emerald-300">${p.name} (${p.stock_id})</b><br><span class="text-[10px] text-slate-400 font-mono">${p.chain || p.group_name}</span></td>
                        <td class="p-2 text-center"><span class="bg-amber-950 border border-amber-600/60 text-amber-300 px-1.5 py-0.5 rounded font-bold">${p.ai_signal_pct}%</span><br><span class="text-[10px] text-slate-400">SR: ${p.val_sharpe}</span></td>
                        <td class="p-2 text-right font-mono"><b class="text-amber-300">${p.weight_pct}%</b><br><span class="text-sky-300">${p.lots_str}</span></td>
                        <td class="p-2 text-right font-mono">跳空 <span class="${p.open_gap_pct>=0?'text-rose-400':'text-emerald-400'}">${gs}${p.open_gap_pct}%</span><br><b>${p.open_price}</b> ➔ <b>${p.live_price}</b> <span class="${p.intraday_oc_pct>=0?'text-rose-400':'text-emerald-400'}">(${os}${p.intraday_oc_pct}%)</span></td>
                        <td class="p-2 text-right font-mono font-extrabold ${p.live_pnl_twd>=0?'text-rose-400':'text-emerald-400'}">${ps}${fmtTWD(p.live_pnl_twd)}</td>
                    </tr>
                `;
            });

            const skipBox = document.getElementById('live-skipped-box');
            const skips = d.skipped_open_candidates || [];
            if (skips.length) {
                skipBox.innerHTML = '<b>🚫 今日開盤濾網自動略過：</b> ' + skips.map(s => `<span class="inline-block mr-2">• ${s.name}(${s.stock_id}): ${s.reason}</span>`).join('');
            } else {
                skipBox.innerHTML = '<span class="text-slate-400">✅ 今日候選股皆無開盤漲停鎖死或異常跳空重挫情形。</span>';
            }

            // 3. 盤中持倉即時損益與風控預警
            const rtb = document.getElementById('live-risk-tbody');
            const risks = d.risk_monitor || [];
            rtb.innerHTML = risks.length ? '' : '<tr><td colspan="5" class="p-3 text-center text-slate-500">目前無進行中波段持倉或個人模擬庫存</td></tr>';
            risks.forEach(r => {
                const ws = r.wave_ret_pct >= 0 ? '+' : '';
                const ps = r.unrealized_pnl_twd >= 0 ? '+' : '';
                const lvlCls = r.alert_level === 'CRITICAL' ? 'text-rose-300 bg-rose-950/90 border border-rose-500 font-bold'
                    : (r.alert_level === 'EXIT_OPEN' || r.alert_level === 'PRECLOSE_WARN' ? 'text-amber-300 bg-amber-950/80 border border-amber-500 font-bold'
                    : (r.alert_level === 'WATCH' ? 'text-yellow-300' : 'text-emerald-300'));
                rtb.innerHTML += `
                    <tr class="hover:bg-slate-900 cursor-pointer" onclick="loadDetail('${r.stock_id}')">
                        <td class="p-2"><span class="text-[10px] text-slate-400">${r.owner}</span><br><b class="text-emerald-300">${r.name} (${r.stock_id})</b> <span class="text-[10px] text-slate-500">${r.shares.toLocaleString()}股</span></td>
                        <td class="p-2 text-right font-mono">${r.entry_price} ➔ <b>${r.live_price}</b><br><span class="text-[10px] ${r.day_ret_pct>=0?'text-rose-400':'text-emerald-400'}">今日 ${r.day_ret_pct>=0?'+':''}${r.day_ret_pct}%</span></td>
                        <td class="p-2 text-right font-mono font-bold ${r.unrealized_pnl_twd>=0?'text-rose-400':'text-emerald-400'}">${ps}${fmtTWD(r.unrealized_pnl_twd)}<br><span class="text-[10px]">(${ws}${r.wave_ret_pct}%)</span></td>
                        <td class="p-2 text-right font-mono text-[11px]"><span class="text-amber-300">ATR: ${r.atr_stop_close}</span><br><span class="text-rose-400">熔斷: ${r.disaster_stop}</span></td>
                        <td class="p-2 text-[11px]"><div class="px-2 py-1 rounded ${lvlCls}">${r.alert_text}</div></td>
                    </tr>
                `;
            });

            // 2. 盤中即時三階供應鏈共振雷達
            const ltb = document.getElementById('live-res-tbody');
            const resList = d.live_resonance || [];
            ltb.innerHTML = resList.length ? '' : '<tr><td colspan="7" class="p-3 text-center text-slate-500">等待即時報價載入中...</td></tr>';
            resList.forEach(x => {
                const us = x.live_up_surge >= 0 ? '+' : '';
                const ts = x.target_live_ret_pct >= 0 ? '+' : '';
                ltb.innerHTML += `
                    <tr class="hover:bg-slate-900 cursor-pointer" onclick="loadDetail('${x.stock_id}')">
                        <td class="p-2 font-bold text-emerald-300">${x.name} (${x.stock_id}) <span class="text-[10px] text-slate-500 font-normal">${x.group_name}</span></td>
                        <td class="p-2 text-right font-mono font-extrabold text-amber-400">${x.live_resonance_score}</td>
                        <td class="p-2 text-right font-mono">${x.ai_signal_pct}% <span class="text-[10px] text-slate-400">(SR:${x.val_sharpe})</span></td>
                        <td class="p-2 text-right font-mono font-bold ${x.live_up_surge>=0?'text-rose-400':'text-emerald-400'}">${us}${x.live_up_surge}</td>
                        <td class="p-2 text-right font-mono"><b>${x.target_live_price}</b> <span class="${x.target_live_ret_pct>=0?'text-rose-400':'text-emerald-400'}">(${ts}${x.target_live_ret_pct}%)</span></td>
                        <td class="p-2 font-semibold text-amber-200">${x.status_tag}</td>
                        <td class="p-2 font-mono text-[10px] text-slate-300">${x.upstream_live_summary}</td>
                    </tr>
                `;
            });
        }

        refreshStatus(); loadIntradayLive(); load100wPortfolio(); 
        const nnTimelineChart = echarts.init(document.getElementById('nn-evo-timeline-chart'));
        const nnScatterChart = echarts.init(document.getElementById('nn-evo-scatter-chart'));

        async function loadNNEvolution() {
            const res = await fetch('/api/nn/evolution');
            if (!res.ok) return;
            const d = await res.json();

            document.getElementById('nn-corr-badge').innerText =
                `AI 進場信心度 vs 盲測波段勝率校準相關係數 r = ${d.correlation_r >= 0 ? '+' : ''}${d.correlation_r} (樣本數: ${(d.scatter||[]).length} 檔)`;

            // 左圖：神經網路演化時間軸 (NN Gain vs 盲測日勝率 vs SellExitNet 波段賣出勝率)
            const tl = d.timeline || [];
            nnTimelineChart.setOption({
                tooltip: { ...DARK_TT, trigger: 'axis' },
                legend: { data: ['驗證期預測力 (Val IC %)', '全市場盲測波段勝率 (%)', 'AI高信心Top25%波段勝率 (%)'], textStyle: { color: '#cbd5e1', fontSize: 10.5 } },
                grid: { left: '10%', right: '10%', bottom: '12%', top: '18%' },
                xAxis: { type: 'category', data: tl.map((x, i) => `R${x.cycle_num}-${x.logged_at}`), axisLabel: { color: '#94a3b8', fontSize: 10 } },
                yAxis: [
                    { type: 'value', name: 'NN 進步度', scale: true, axisLabel: { color: '#c084fc' }, splitLine: { lineStyle: { color: '#1e293b' } } },
                    { type: 'value', name: '勝率 (%)', min: 0, max: 100, axisLabel: { color: '#10b981', formatter: '{value}%' }, splitLine: { show: false } }
                ],
                series: [
                    { name: '驗證期預測力 (Val IC %)', type: 'line', data: tl.map(x => x.avg_nn_gain), smooth: true, lineStyle: { width: 3, color: '#c084fc' }, itemStyle: { color: '#c084fc' }, areaStyle: { color: 'rgba(192,132,252,0.12)' } },
                    { name: '全市場盲測波段勝率 (%)', type: 'line', yAxisIndex: 1, data: tl.map(x => x.avg_blind_win_rate), smooth: true, lineStyle: { width: 2.5, color: '#10b981' }, itemStyle: { color: '#10b981' } },
                    { name: 'AI高信心Top25%波段勝率 (%)', type: 'line', yAxisIndex: 1, data: tl.map(x => x.sell_net_win_rate), smooth: true, lineStyle: { width: 2.5, type: 'dashed', color: '#f43f5e' }, itemStyle: { color: '#f43f5e' } }
                ]
            }, true);

            // 右圖：個股 NN 學習進步度 vs 盲測勝率 散點 + 線性回歸趨勢線
            const scData = (d.scatter || []).map(s => ({
                value: [s.nn_gain, s.win_rate],
                meta: s
            }));
            nnScatterChart.setOption({
                tooltip: {
                    ...DARK_TT,
                    trigger: 'item',
                    formatter: (p) => {
                        if (!p.data || !p.data.meta) return '';
                        const m = p.data.meta;
                        return `<div class="text-xs font-mono"><b>${m.name} (${m.stock_id})</b><br/>🎯 AI 盲測平均進場信心度: <b>${m.nn_gain}%</b><br/>🎯 盲測波段勝率(含MTM): <b class="text-emerald-400">${m.win_rate}%</b><br/>⭐ 純盲測夏普值: <b>${m.blind_sharpe}</b> | 報酬: <b>${m.total_return}%</b></div>`;
                    }
                },
                legend: { data: ['上市個股 (Buy+Sell雙網路)', '線性回歸趨勢線'], textStyle: { color: '#cbd5e1', fontSize: 11 } },
                grid: { left: '11%', right: '7%', bottom: '14%', top: '16%' },
                xAxis: { type: 'value', name: 'AI 盲測平均進場信心度 (%)', nameLocation: 'middle', nameGap: 22, scale: true, axisLabel: { color: '#94a3b8' }, splitLine: { lineStyle: { color: '#1e293b' } } },
                yAxis: { type: 'value', name: '純盲測勝率 (%)', min: 0, max: 100, axisLabel: { color: '#38bdf8', formatter: '{value}%' }, splitLine: { lineStyle: { color: '#1e293b' } } },
                series: [
                    {
                        name: '上市個股 (Buy+Sell雙網路)', type: 'scatter', symbolSize: 9, data: scData,
                        itemStyle: { color: (p) => (p.data && p.data.meta && p.data.meta.win_rate >= 55) ? '#f43f5e' : '#38bdf8', opacity: 0.85 }
                    },
                    {
                        name: '線性回歸趨勢線', type: 'line', showSymbol: false, data: d.trend_line || [],
                        lineStyle: { color: '#fbbf24', width: 2.5, type: 'dashed' }
                    }
                ]
            }, true);
        }

                async function loadAblation() {
            const res = await fetch('/api/ablation');
            if (!res.ok) return;
            const d = await res.json();
            const tb = document.getElementById('ablation-tbody');
            const rows = d.ablation || [];
            if (!rows.length) {
                tb.innerHTML = '<tr><td colspan="8" class="p-4 text-center text-slate-500">V3.0 3-Fold Walk-Forward 與 4組消融實驗運算中 (約需 1~2 分鐘)...</td></tr>';
                return;
            }
            tb.innerHTML = '';
            rows.forEach(r => {
                const isMain = (r.model_key === 'full_gnn');
                const aSign = r.factor_alpha_ann_pct >= 0 ? '+' : '';
                const tSign = r.factor_alpha_tstat >= 0 ? '+' : '';
                tb.innerHTML += `
                    <tr class="${isMain ? 'bg-indigo-950/40 font-bold' : 'hover:bg-slate-900'}">
                        <td class="p-2.5 ${isMain ? 'text-indigo-300' : 'text-slate-200'}">${r.model_name}</td>
                        <td class="p-2.5 text-right font-mono ${r.oos_cs_ic>=0?'text-emerald-400':'text-rose-400'}">${r.oos_cs_ic>=0?'+':''}${r.oos_cs_ic}%</td>
                        <td class="p-2.5 text-right font-mono text-sky-300">${r.oos_icir>=0?'+':''}${r.oos_icir}</td>
                        <td class="p-2.5 text-right font-mono ${r.ls_spread_10d_pct>=0?'text-rose-400':'text-emerald-400'}">${r.ls_spread_10d_pct>=0?'+':''}${r.ls_spread_10d_pct}%</td>
                        <td class="p-2.5 text-right font-mono text-amber-300">${r.top_wave_wr_pct}%</td>
                        <td class="p-2.5 text-right font-mono">${r.port_return_pct>=0?'+':''}${r.port_return_pct}% <span class="text-slate-400">(SR:${r.port_sharpe})</span></td>
                        <td class="p-2.5 text-right font-mono font-extrabold ${r.factor_alpha_tstat>=1.96?'text-emerald-400':(r.factor_alpha_ann_pct>=0?'text-amber-300':'text-rose-400')}">${aSign}${r.factor_alpha_ann_pct}% <span class="text-[11px]">(t=${tSign}${r.factor_alpha_tstat})</span></td>
                        <td class="p-2.5 text-xs">${r.notes}</td>
                    </tr>
                `;
            });
        }

        loadLeaderboard(); loadNNEvolution(); loadAblation(); loadOpportunities();
        setInterval(loadAblation, 15000);
        setInterval(loadNNEvolution, 8000); loadSimAccount();
        setInterval(loadLeaderboard, 8000);
        setInterval(refreshStatus, 1000);
        setInterval(loadSimAccount, 1000);
        setInterval(() => { if (currentTarget) loadLOB(currentTarget, true); }, 10000);
        setInterval(() => { if (currentTarget) loadKlineChart(currentTarget); }, 30000);
        setInterval(loadIntradayLive, 15000);
        setInterval(load100wPortfolio, 8000);
        setInterval(loadOpportunities, 10000);
    </script>
    <!-- 📋 模型質檢報告檢視彈窗 -->
    <div id="qc-report-modal" class="hidden fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4">
        <div class="bg-slate-900 border border-indigo-500/70 rounded-2xl max-w-4xl w-full max-h-[85vh] flex flex-col shadow-2xl">
            <div class="flex justify-between items-center p-4 border-b border-slate-800">
                <div>
                    <h3 class="text-lg font-extrabold text-indigo-300">📋 模型自動質檢文檔 (/home/math/stock/report/)</h3>
                    <p id="qc-report-files" class="text-xs text-slate-400 font-mono mt-0.5">--</p>
                </div>
                <button onclick="document.getElementById('qc-report-modal').classList.add('hidden')" class="bg-slate-800 hover:bg-rose-700 text-slate-200 px-3 py-1 rounded-lg font-bold">✕ 關閉</button>
            </div>
            <pre id="qc-report-body" class="p-5 text-xs font-mono text-slate-200 overflow-y-auto whitespace-pre-wrap leading-relaxed"></pre>
        </div>
    </div>
</body>
</html>"""
    return html.replace("__USER_NAME__", str(user.get("name", "ON4G 使用者")))
