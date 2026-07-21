#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
미너비니 스타일 스크리너 3년 백테스트

핵심 원칙
- 신호일 종가까지의 데이터만 사용
- 진입은 다음 거래일 시가
- RS Rating은 각 평가일에 유니버스 내 횡단면 순위로 계산
- 시장 필터는 SPY/QQQ의 신호일 데이터만 사용
- 손절/목표가가 같은 날 함께 닿으면 보수적으로 손절 우선
- 기본 평가 주기는 매주 금요일(W-FRI). DAILY로 변경 가능

주의
- 현재 지수 구성종목을 과거에도 그대로 사용하면 생존편향이 있습니다.
- yfinance 가격은 분할/배당 조정값이며, 펀더멘털 및 과거 지수 구성은 포함하지 않습니다.
- 첨부 스크리너의 analyze_pattern/main 본문이 비어 있어, VCP/눌림목은
  공개된 설정값과 출력 필드에 맞춘 재현 가능한 규칙으로 구현했습니다.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf


# ------------------------------ 설정 ------------------------------
@dataclass
class Config:
    years: int = 3
    warmup_days: int = 420
    evaluation_frequency: str = "W-FRI"  # "D" 또는 "W-FRI"
    universe: str = "SP500"              # SP500, NASDAQ100, COMBINED, CSV
    ticker_csv: str = ""                  # CSV 사용 시 ticker 열 필요
    chunk_size: int = 80
    download_retries: int = 3
    initial_cash: float = 100_000.0
    account_risk_pct: float = 0.005
    max_position_pct: float = 0.15
    max_positions: int = 10
    commission_per_trade: float = 0.0
    slippage_pct: float = 0.001

    min_price: float = 10.0
    min_avg_volume: float = 200_000
    min_dollar_volume: float = 3_000_000
    min_rs: int = 80
    high52_ratio: float = 0.75

    entry_buffer_pct: float = 0.001
    entry_zone_pct: float = 0.02
    max_chase_pct: float = 0.05
    max_structure_risk_pct: float = 7.0
    breakout_volume_ratio: float = 1.5
    min_vcp_score: int = 6
    max_holding_days: int = 90
    target1_r: float = 2.0
    target2_r: float = 3.0
    partial_at_target1: float = 0.5
    market_filter_enabled: bool = True


HEADERS = {"User-Agent": "Mozilla/5.0"}


def clean_ticker(x: object) -> str:
    return str(x).strip().replace(".", "-").replace("/", "-").upper()


def get_universe(cfg: Config) -> List[str]:
    if cfg.universe.upper() == "CSV":
        if not cfg.ticker_csv:
            raise ValueError("universe=CSV이면 --ticker-csv가 필요합니다.")
        df = pd.read_csv(cfg.ticker_csv)
        col = next((c for c in df.columns if c.lower() in {"ticker", "symbol"}), None)
        if col is None:
            raise ValueError("CSV에 ticker 또는 symbol 열이 필요합니다.")
        return sorted({clean_ticker(x) for x in df[col].dropna()})

    tickers: set[str] = set()
    if cfg.universe.upper() in {"SP500", "COMBINED"}:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        tickers.update(clean_ticker(x) for x in tables[0]["Symbol"].dropna())
    if cfg.universe.upper() in {"NASDAQ100", "COMBINED"}:
        tables = pd.read_html("https://en.wikipedia.org/wiki/Nasdaq-100")
        found = False
        for table in tables:
            for col in table.columns:
                if str(col).lower() in {"ticker", "symbol"}:
                    vals = [clean_ticker(x) for x in table[col].dropna()]
                    if 90 <= len(vals) <= 110:
                        tickers.update(vals)
                        found = True
                        break
            if found:
                break
        if not found:
            raise RuntimeError("Nasdaq-100 구성종목 표를 찾지 못했습니다.")
    if not tickers:
        raise ValueError(f"지원하지 않는 universe: {cfg.universe}")
    return sorted(tickers)


def _extract(raw: pd.DataFrame, ticker: str) -> Optional[pd.DataFrame]:
    if raw is None or raw.empty:
        return None
    if not isinstance(raw.columns, pd.MultiIndex):
        out = raw.copy()
    elif ticker in raw.columns.get_level_values(0):
        out = raw.xs(ticker, axis=1, level=0).copy()
    elif ticker in raw.columns.get_level_values(1):
        out = raw.xs(ticker, axis=1, level=1).copy()
    else:
        return None
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(-1)
    out.columns = [str(c).title() for c in out.columns]
    need = {"Open", "High", "Low", "Close", "Volume"}
    return out.dropna(subset=["Close"]) if need.issubset(out.columns) else None


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy().sort_index()
    if getattr(x.index, "tz", None) is not None:
        x.index = x.index.tz_localize(None)
    for n in (10, 20, 50, 150, 200):
        x[f"MA{n}"] = x["Close"].rolling(n).mean()
    x["Vol_MA10"] = x["Volume"].rolling(10).mean()
    x["Vol_MA50"] = x["Volume"].rolling(50).mean()
    x["Vol_Median50"] = x["Volume"].rolling(50).median()
    x["DollarVol_MA50"] = (x["Close"] * x["Volume"]).rolling(50).mean()
    tr = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - x["Close"].shift()).abs(),
        (x["Low"] - x["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    x["ATR10"] = tr.rolling(10).mean()
    x["ATR30"] = tr.rolling(30).mean()
    return x


def download_prices(tickers: List[str], start: pd.Timestamp, end: pd.Timestamp,
                    cfg: Config) -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
    all_symbols = sorted(set(tickers + ["SPY", "QQQ"]))
    for i in range(0, len(all_symbols), cfg.chunk_size):
        chunk = all_symbols[i:i + cfg.chunk_size]
        raw = pd.DataFrame()
        for attempt in range(cfg.download_retries):
            try:
                raw = yf.download(
                    chunk, start=start.strftime("%Y-%m-%d"),
                    end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    auto_adjust=True, group_by="ticker", multi_level_index=True,
                    threads=False, progress=False, timeout=60,
                )
                if not raw.empty:
                    break
            except Exception as exc:
                print(f"다운로드 재시도 {attempt + 1}: {exc}")
            time.sleep(3 * (attempt + 1))
        for ticker in chunk:
            frame = _extract(raw, ticker)
            if frame is not None and len(frame) >= 260:
                result[ticker] = add_indicators(frame)
        print(f"가격 수집 {min(i + len(chunk), len(all_symbols))}/{len(all_symbols)}, 유효 {len(result)}")
    return result


def previous_or_same_index(df: pd.DataFrame, dt: pd.Timestamp) -> Optional[int]:
    pos = df.index.searchsorted(dt, side="right") - 1
    return int(pos) if pos >= 0 else None


def safe_return(close: pd.Series, i: int, days: int) -> Optional[float]:
    if i - days < 0 or close.iloc[i - days] <= 0:
        return None
    return float(close.iloc[i] / close.iloc[i - days] - 1)


def rs_ratings(data: Dict[str, pd.DataFrame], tickers: List[str], dt: pd.Timestamp) -> Dict[str, int]:
    rows = []
    for ticker in tickers:
        df = data.get(ticker)
        if df is None:
            continue
        i = previous_or_same_index(df, dt)
        if i is None:
            continue
        r3, r6, r12 = (safe_return(df["Close"], i, n) for n in (63, 126, 252))
        if None not in (r3, r6, r12):
            rows.append((ticker, r3 * 0.4 + r6 * 0.3 + r12 * 0.3))
    if not rows:
        return {}
    s = pd.Series(dict(rows), dtype=float)
    return (s.rank(pct=True) * 99).round().astype(int).to_dict()


def market_state(data: Dict[str, pd.DataFrame], dt: pd.Timestamp) -> str:
    metrics = {}
    for ticker in ("SPY", "QQQ"):
        df = data.get(ticker)
        if df is None:
            return "UNKNOWN"
        i = previous_or_same_index(df, dt)
        if i is None or i < 210:
            return "UNKNOWN"
        r = df.iloc[i]
        metrics[ticker] = (r.Close, r.MA50, r.MA200, df.iloc[i - 10].MA50)
    sp, qq = metrics["SPY"], metrics["QQQ"]
    if sp[0] < sp[2] or (sp[0] < sp[1] and qq[0] < qq[1]):
        return "RED"
    if sp[0] > sp[1] > sp[2] and qq[0] > qq[1] > qq[2] and sp[1] > sp[3]:
        return "GREEN"
    return "CAUTION"


def trend_template(df: pd.DataFrame, i: int, rs: int, cfg: Config) -> bool:
    if i < 252:
        return False
    r = df.iloc[i]
    window = df.iloc[i - 251:i + 1]
    low52, high52 = window.Close.min(), window.Close.max()
    values = [r.Close, r.MA50, r.MA150, r.MA200, r.Vol_MA50,
              r.Vol_Median50, r.Vol_MA10, r.DollarVol_MA50]
    if any(pd.isna(v) for v in values):
        return False
    return bool(
        r.Close >= cfg.min_price
        and r.Close > r.MA50 > r.MA150 > r.MA200
        and r.MA200 > df.iloc[i - 22].MA200
        and r.MA200 > df.iloc[i - 44].MA200
        and r.Close >= low52 * 1.30
        and r.Close >= high52 * cfg.high52_ratio
        and rs >= cfg.min_rs
        and r.Vol_MA50 >= cfg.min_avg_volume
        and r.Vol_Median50 >= cfg.min_avg_volume * 0.4
        and r.Vol_MA10 >= cfg.min_avg_volume * 0.3
        and r.DollarVol_MA50 >= cfg.min_dollar_volume
    )


def analyze_pattern(df: pd.DataFrame, i: int, cfg: Config) -> Optional[dict]:
    """75거래일 기준 VCP를 기계적으로 점수화한다."""
    if i < 200:
        return None
    w = df.iloc[i - 74:i + 1]
    r = w.iloc[-1]
    pivot = float(w.High.iloc[:-1].tail(20).max())
    base_high = float(w.High.max())
    base_low = float(w.Low.min())
    base_depth = (base_high / base_low - 1) * 100 if base_low > 0 else 999

    # 3개의 20일 구간 변동폭이 대체로 축소되는지 확인
    ranges = []
    for a, b in ((-60, -40), (-40, -20), (-20, None)):
        seg = w.iloc[a:b]
        ranges.append((seg.High.max() / seg.Low.min() - 1) if seg.Low.min() > 0 else 9)
    contraction = ranges[0] > ranges[1] > ranges[2]
    atr_contract = r.ATR10 < r.ATR30 if pd.notna(r.ATR10) and pd.notna(r.ATR30) else False
    volume_dry = r.Vol_MA10 < r.Vol_MA50 * 0.8
    near_pivot = pivot > 0 and -0.04 <= r.Close / pivot - 1 <= cfg.max_chase_pct
    breakout = (
        r.Close >= pivot * (1 + cfg.entry_buffer_pct)
        and r.Close <= pivot * (1 + cfg.max_chase_pct)
        and r.Volume >= r.Vol_MA50 * cfg.breakout_volume_ratio
    )
    higher_lows = w.Low.tail(20).min() > w.Low.iloc[-40:-20].min()
    tight_close = w.Close.tail(10).std() / w.Close.tail(10).mean() < 0.04
    depth_ok = base_depth <= 35
    above_ma20 = r.Close > r.MA20

    checks = [contraction, atr_contract, volume_dry, near_pivot or breakout,
              higher_lows, tight_close, depth_ok, above_ma20]
    score = int(sum(bool(x) for x in checks))

    # 구조적 손절: 최근 10일 저가와 20일선 중 낮은 쪽. 최대 7% 제한
    structure_stop = min(float(w.Low.tail(10).min()), float(r.MA20))
    risk_pct = (r.Close / structure_stop - 1) * 100 if structure_stop > 0 else 999
    return {
        "pivot": pivot, "score": score, "breakout": bool(breakout),
        "near_pivot": bool(near_pivot), "risk_pct": float(risk_pct),
        "structure_stop": structure_stop, "volume_ratio": float(r.Volume / r.Vol_MA50),
    }


def evaluation_dates(spy: pd.DataFrame, backtest_start: pd.Timestamp,
                     backtest_end: pd.Timestamp, freq: str) -> List[pd.Timestamp]:
    idx = spy.loc[(spy.index >= backtest_start) & (spy.index <= backtest_end)].index
    if freq.upper() == "D":
        return list(idx)
    s = pd.Series(idx, index=idx)
    return list(s.resample(freq).last().dropna().values)


def next_bar(df: pd.DataFrame, dt: pd.Timestamp) -> Optional[int]:
    i = df.index.searchsorted(dt, side="right")
    return int(i) if i < len(df) else None


def simulate_trade(df: pd.DataFrame, entry_i: int, planned_entry: float,
                   planned_stop: float, shares: int, cfg: Config) -> dict:
    open_px = float(df.Open.iloc[entry_i])
    # 다음 날 갭이 최대 추격가를 넘으면 주문 취소
    max_chase = planned_entry * (1 + cfg.max_chase_pct)
    if open_px > max_chase:
        return {"cancelled": True, "reason": "GAP_ABOVE_MAX_CHASE"}
    entry = max(open_px, planned_entry) * (1 + cfg.slippage_pct)
    stop = min(planned_stop, entry * (1 - 0.01))
    risk = entry - stop
    if risk <= 0:
        return {"cancelled": True, "reason": "INVALID_RISK"}
    target1, target2 = entry + cfg.target1_r * risk, entry + cfg.target2_r * risk
    remaining = shares
    realized = -cfg.commission_per_trade
    t1_done = False
    exit_reason = "MAX_HOLD"
    exit_i = min(entry_i + cfg.max_holding_days, len(df) - 1)
    exit_px = float(df.Close.iloc[exit_i])

    for j in range(entry_i, exit_i + 1):
        low, high, op = map(float, (df.Low.iloc[j], df.High.iloc[j], df.Open.iloc[j]))
        # 보수적 체결 순서: 손절을 목표가보다 먼저 판정
        if low <= stop:
            fill = min(op, stop) * (1 - cfg.slippage_pct)
            realized += remaining * (fill - entry) - cfg.commission_per_trade
            exit_i, exit_px, exit_reason, remaining = j, fill, "STOP", 0
            break
        if not t1_done and high >= target1:
            qty = max(1, int(shares * cfg.partial_at_target1))
            qty = min(qty, remaining)
            fill = max(op, target1) * (1 - cfg.slippage_pct)
            realized += qty * (fill - entry) - cfg.commission_per_trade
            remaining -= qty
            t1_done = True
            stop = max(stop, entry)  # 1차 도달 후 잔여분 본전 스톱
            if remaining == 0:
                exit_i, exit_px, exit_reason = j, fill, "TARGET1"
                break
        if t1_done and high >= target2:
            fill = max(op, target2) * (1 - cfg.slippage_pct)
            realized += remaining * (fill - entry) - cfg.commission_per_trade
            exit_i, exit_px, exit_reason, remaining = j, fill, "TARGET2", 0
            break
    if remaining > 0:
        fill = float(df.Close.iloc[exit_i]) * (1 - cfg.slippage_pct)
        realized += remaining * (fill - entry) - cfg.commission_per_trade
        exit_px = fill
    return {
        "cancelled": False, "entry_date": str(df.index[entry_i].date()),
        "entry_price": entry, "exit_date": str(df.index[exit_i].date()),
        "exit_price": exit_px, "shares": shares, "pnl": realized,
        "return_pct": realized / (entry * shares) * 100,
        "exit_reason": exit_reason, "holding_days": exit_i - entry_i,
        "target1": target1, "target2": target2, "initial_stop": planned_stop,
    }


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return float((equity / equity.cummax() - 1).min() * 100)


def backtest(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    end = pd.Timestamp(date.today())
    start = end - pd.DateOffset(years=cfg.years)
    download_start = start - pd.Timedelta(days=cfg.warmup_days)
    tickers = get_universe(cfg)
    print(f"유니버스 {len(tickers)}개, 백테스트 {start.date()} ~ {end.date()}")
    data = download_prices(tickers, download_start, end, cfg)
    if "SPY" not in data or "QQQ" not in data:
        raise RuntimeError("SPY/QQQ 데이터가 없어 시장 필터 및 평가일을 만들 수 없습니다.")

    dates = evaluation_dates(data["SPY"], start, end, cfg.evaluation_frequency)
    cash = cfg.initial_cash
    locked_until: Dict[str, pd.Timestamp] = {}
    trades: List[dict] = []
    equity_rows: List[dict] = []

    for n, dt in enumerate(dates, 1):
        state = market_state(data, dt)
        ratings = rs_ratings(data, tickers, dt)
        candidates = []
        for ticker, rs in ratings.items():
            if ticker not in data or locked_until.get(ticker, pd.Timestamp.min) >= dt:
                continue
            df = data[ticker]
            i = previous_or_same_index(df, dt)
            if i is None or not trend_template(df, i, rs, cfg):
                continue
            pat = analyze_pattern(df, i, cfg)
            if not pat or pat["score"] < cfg.min_vcp_score or not pat["breakout"]:
                continue
            if pat["risk_pct"] <= 0 or pat["risk_pct"] > cfg.max_structure_risk_pct:
                continue
            quality = rs + pat["score"] * 3 + min(pat["volume_ratio"], 3) * 2
            candidates.append((quality, ticker, rs, pat, i))

        if cfg.market_filter_enabled and state == "RED":
            candidates = []
        candidates.sort(reverse=True)

        # 단순화된 포트폴리오: 평가일별 상위 후보를 순차 체결하고,
        # 각 거래의 최종 PnL을 현금에 반영. 동일 종목은 종료일까지 재진입 금지.
        for quality, ticker, rs, pat, signal_i in candidates[:cfg.max_positions]:
            df = data[ticker]
            entry_i = next_bar(df, dt)
            if entry_i is None:
                continue
            planned_entry = pat["pivot"] * (1 + cfg.entry_buffer_pct)
            risk_per_share = planned_entry - pat["structure_stop"]
            if risk_per_share <= 0:
                continue
            risk_shares = math.floor((cash * cfg.account_risk_pct) / risk_per_share)
            cap_shares = math.floor((cash * cfg.max_position_pct) / planned_entry)
            shares = max(0, min(risk_shares, cap_shares))
            if shares < 1:
                continue
            result = simulate_trade(df, entry_i, planned_entry, pat["structure_stop"], shares, cfg)
            if result["cancelled"]:
                continue
            cash += result["pnl"]
            exit_dt = pd.Timestamp(result["exit_date"])
            locked_until[ticker] = exit_dt
            trades.append({
                "ticker": ticker, "signal_date": str(pd.Timestamp(dt).date()),
                "market_state": state, "rs_rating": rs, "vcp_score": pat["score"],
                "quality_score": round(quality, 2), "pivot": pat["pivot"],
                "breakout_volume_ratio": pat["volume_ratio"], **result,
                "equity_after_trade": cash,
            })
        equity_rows.append({"date": str(pd.Timestamp(dt).date()), "equity": cash,
                            "market_state": state, "signals": len(candidates)})
        if n % 20 == 0:
            print(f"평가 {n}/{len(dates)}, 거래 {len(trades)}, 자산 ${cash:,.2f}")

    tdf = pd.DataFrame(trades)
    edf = pd.DataFrame(equity_rows)
    if tdf.empty:
        summary = {
            "start": str(start.date()), "end": str(end.date()), "trades": 0,
            "initial_cash": cfg.initial_cash, "final_equity": cash,
            "note": "조건을 충족한 거래가 없습니다.",
        }
        return tdf, edf, summary

    wins = tdf[tdf.pnl > 0]
    losses = tdf[tdf.pnl < 0]
    gross_profit = float(wins.pnl.sum())
    gross_loss = float(-losses.pnl.sum())
    years = max((end - start).days / 365.25, 1 / 365.25)
    final_equity = float(cash)
    summary = {
        "start": str(start.date()), "end": str(end.date()),
        "universe": cfg.universe, "survivorship_bias_warning": True,
        "initial_cash": cfg.initial_cash, "final_equity": final_equity,
        "total_return_pct": (final_equity / cfg.initial_cash - 1) * 100,
        "cagr_pct": ((final_equity / cfg.initial_cash) ** (1 / years) - 1) * 100,
        "max_drawdown_pct": max_drawdown(edf.equity),
        "trades": int(len(tdf)), "win_rate_pct": float((tdf.pnl > 0).mean() * 100),
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
        "avg_trade_pct": float(tdf.return_pct.mean()),
        "median_trade_pct": float(tdf.return_pct.median()),
        "avg_holding_days": float(tdf.holding_days.mean()),
        "config": asdict(cfg),
    }
    return tdf, edf, summary


def main() -> None:
    p = argparse.ArgumentParser(description="미너비니 스크리너 3년 백테스트")
    p.add_argument("--years", type=int, default=3)
    p.add_argument("--universe", choices=["SP500", "NASDAQ100", "COMBINED", "CSV"], default="SP500")
    p.add_argument("--ticker-csv", default="")
    p.add_argument("--frequency", choices=["D", "W-FRI"], default="W-FRI")
    p.add_argument("--initial-cash", type=float, default=100000)
    p.add_argument("--output-prefix", default="minervini_3y")
    args = p.parse_args()

    cfg = Config(years=args.years, universe=args.universe,
                 ticker_csv=args.ticker_csv, evaluation_frequency=args.frequency,
                 initial_cash=args.initial_cash)
    trades, equity, summary = backtest(cfg)
    prefix = Path(args.output_prefix)
    trades.to_csv(f"{prefix}_trades.csv", index=False, encoding="utf-8-sig")
    equity.to_csv(f"{prefix}_equity.csv", index=False, encoding="utf-8-sig")
    with open(f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"저장: {prefix}_trades.csv, {prefix}_equity.csv, {prefix}_summary.json")


if __name__ == "__main__":
    main()
