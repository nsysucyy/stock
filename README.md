# StockAI — 台股全市場兩階段橫斷面 Alpha 與微觀執行量化系統

> **架構定位**：Two-Step Cross-Sectional Supervised Alpha（兩階段橫斷面監督學習）結合 LOB 五檔微觀執行最佳化之台股量化研究與模擬平台。

## 1. 系統核心運作邏輯

### 1.1 資料層與防前視偏差 (Point-in-Time)
- **3 年還原權息日 K (`daily_k.adj_factor`)**：每日 14:15 後透過 TWSE `MI_INDEX` 與 Yahoo Finance v8 Total-Return 補齊還原係數 `adj_factor = adjclose / close`，消除 6–8 月除權息假崩跌失真。
- **盤中資料隔離**：平日 `09:00–14:14` 嚴格禁止將未收盤半截 K 線寫入 `daily_k`；盤中即時價由獨立記憶體串流 `LIVE_STATE` 維護（TWSE `mis.twse.com.tw` Session + Yahoo 並發備援）。
- **Point-in-Time 流動性**：所有進場與圖譜篩選僅使用當下過去 20 日均量 $\ge 500$ 張與當時 20 日成交額。

### 1.2 產業供應鏈拓樸與 8 維橫斷面因子
- **經濟產業圖譜 (`TWSE_UPSTREAM_MAP`)**：依證交所產業分類建立上下游拓樸，`Tier-1` 取同產業當下成交額前 2 大龍頭、`Tier-2` 取上游產業當下成交額前 2 大龍頭。
- **8 維截面標準化因子 (`FEAT_COLS`)**：`f_ret_5d`, `f_ret_20d`, `f_ret_60d`, `f_mom_vol_adj`, `f_dist_high_60d`, `f_ma20_60_trend`, `f_vol_surge`, `f_atr_14_pct`，嚴格於當日全市場橫斷面 Z-Score 截斷至 `[-3, +3]`。

### 1.3 Wide & Deep 模型與 Walk-Forward 審計
- **模型結構 (`PooledSupplyChainNet`)**：無 `LayerNorm` 保留截面絕對強度，結合目標股 + 產業龍頭 + `ReLU(產業共振) × ReLU(目標)` Wide 主幹與 2-Hop 門控 GRU-Attention 殘差，採固定 Cosine 退火（不挑單一運氣 Epoch）與可微截面 IC Loss 訓練。
- **3-Fold Walk-Forward + 10 日 Purge**：串接約 14 個月純盲測 OOS，並同步執行 4 組消融實驗與因子中性化 OLS 檢定 (`ablation_audit`)。
- **100 萬波段三重風控**：橫斷面前 15% + 多頭 20 日線 + `ATR <= 5.0%` + 風險調整排序進場；收盤確認 `3.2× ATR` 移動停損 + `+7%` 保本鎖利 + 10 日波段到期智慧展期 + `-9%` 熔斷 + **10 日停損冷卻期** + 組合淨值 15 日均線降倉煞車。

### 1.4 24/7 自動優化、質檢與檔案化同步
- 背景 `Auto-Research` 嚴格僅以 3-Fold 驗證穩健分數進行 Champion-Challenger 挑戰；晉升後自動匯出 `.pt` 模型檔至 `models/`、產出質檢報告至 `report/`，並自動同步至 GitHub。

## 2. 如何用 `models/` 檔案離線復刻與推論

只需複製 `quant_engine.py` 與 `models/latest_champion.pt` 即可於任意環境完全復刻：

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch numpy pandas requests twstock
Python
import sys, numpy as np, torch
sys.path.insert(0, "/home/math/stock")
import quant_engine as qe

# 1. 還原匯出之集成模型與設定 (架構、特徵、超參數、產業拓樸)
models, ckpt = qe.load_exported_model("/home/math/stock/models/latest_champion.pt")
print("版本:", ckpt["version"], "輪次:", ckpt["cycle_num"], "設定:", ckpt["cfg"])

# 2. 準備形狀為 (Batch, seq_len=10, Nodes=5, feat_dim=8) 的輸入張量
#    Nodes 順序固定為: [目標股, 同業龍頭B1, 同業龍頭B2, 上游龍頭A1, 上游龍頭A2]
bundle = qe._prepare_v3_tensor_bundle(seq_len=ckpt["seq_len"], hold_horizon=ckpt["hold_horizon"])
sids = bundle["sids"]
F_CLEAN = qe._apply_feat_mask(bundle["F_CLEAN"], bool(ckpt["cfg"].get("mask_short", False)))
latest_graph = bundle["graphs_by_anc"][bundle["latest_anc"]]

sid = "2330"
s_i = sids.index(sid)
l_idx = latest_graph[s_i]
nodes_5 = [s_i, int(l_idx[0]), int(l_idx[1]), int(l_idx[2]), int(l_idx[3])]
last_t = int(np.where(bundle["TARGET_OK"][:, s_i])[0][-1])
x_in = F_CLEAN[last_t - ckpt["seq_len"] + 1 : last_t + 1, nodes_5, :][np.newaxis, :, :, :]

# 3. 推論輸出
conv, sell_prob, trail_pct, pred_ret, attn_w = qe._predict_ensemble(models, x_in)
print(f"{sid} 龍頭:{[sids[u] for u in l_idx]} | 看多:{conv[0]*100:.1f}% | 跌勢風險:{sell_prob[0]*100:.1f}% | ATR停損:{trail_pct[0]*100:.1f}%")
(跨機無 stock.db 時，可先以 qe.fetch_yahoo_twse_history(sid, "3y") 抓取還原權息日 K，依序跑 compute_twse_features -> add_cross_sectional_features -> build_rolling_dynamic_graphs 後送入 _predict_ensemble。)
