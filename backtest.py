#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GitHub Actions용 미너비니 스타일 날짜 지정 백테스트."""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf


@dataclass
class Config:
    start_date: str
    end_date: str
    universe: str = "SP500"
    frequency: str = "W-FRI"
    initial_cash: float = 100_000.0
    warmup_days: int = 420
    chunk_size: int = 80
    retries: int = 3

    account_risk_pct: float = 0.005
    max_position_pct: float = 0.15
    max_positions: int = 10
    slippage_pct: float = 0.001
    commission: float = 0.0

    min_price: float = 10.0
    min_avg_volume: float = 200_000
    min_dollar_volume: float = 3_000_000
    min_rs: int = 80
    high52_ratio: float = 0.75
    entry_buffer_pct: float = 0.001
    max_chase_pct: float = 0.05
    max_structure_risk_pct: float = 7.0
    breakout_volume_ratio: float = 1.5
    min_vcp_score: int = 6
    max_holding_days: int = 90
    target1_r: float = 2.0
    target2_r: float = 3.0
    partial_at_target1: float = 0.5
    market_filter_enabled: bool = True


def parse_date(value: str, field_name: str) -> pd.Timestamp:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field_name}은 YYYY-MM-DD 형식이어야 합니다: {value}") from exc
    return pd.Timestamp(parsed.date())


def validate_dates(cfg: Config) -> Tuple[pd.Timestamp, pd.Timestamp]:
    start = parse_date(cfg.start_date, "시작일")
    end = parse_date(cfg.end_date, "종료일")
    today = pd.Timestamp(date.today())
    if start >= end:
        raise ValueError(f"시작일은 종료일보다 빨라야 합니다: {start.date()} >= {end.date()}")
    if end > today:
        raise ValueError(f"종료일은 오늘보다 늦을 수 없습니다: {end.date()} > {today.date()}")
    if cfg.initial_cash <= 0:
        raise ValueError("초기 투자금은 0보다 커야 합니다.")
    return start, end


def clean_ticker(value: object) -> str:
    return str(value).strip().replace(".", "-").replace("/", "-").upper()


REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; MinerviniBacktest/1.0)",
    "Accept": "text/csv,text/plain,*/*;q=0.8",
}

UNIVERSE_SOURCES = {
    "SP500": (
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
        "master/data/constituents.csv",
        ("Symbol", "Ticker"),
        490,
    ),
    "NASDAQ100": (
        "https://yfiua.github.io/index-constituents/constituents-nasdaq100.csv",
        ("Symbol", "Ticker"),
        90,
    ),
}


def read_universe_csv(index_name: str) -> List[str]:
    url, candidate_columns, minimum = UNIVERSE_SOURCES[index_name]
    last_error: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            response = requests.get(url, headers=REQUEST_HEADERS, timeout=40)
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text))
            frame.columns = [str(c).strip() for c in frame.columns]
            column = next((c for c in candidate_columns if c in frame.columns), None)
            if column is None:
                raise ValueError(f"티커 열을 찾지 못했습니다: {list(frame.columns)}")
            values = sorted({clean_ticker(x) for x in frame[column].dropna()})
            if len(values) < minimum:
                raise ValueError(
                    f"구성종목 수가 부족합니다: {index_name} {len(values)}개"
                )
            print(f"{index_name} 구성종목 수집: {len(values)}개")
            return values
        except Exception as exc:
            last_error = exc
            print(f"{index_name} 다운로드 재시도 {attempt}/3: {exc}")
            if attempt < 3:
                time.sleep(attempt * 3)
    raise RuntimeError(f"{index_name} 구성종목을 가져오지 못했습니다: {last_error}")


def get_universe(name: str) -> List[str]:
    name = name.upper()
    if name == "SP500":
        return read_universe_csv("SP500")
    if name == "NASDAQ100":
        return read_universe_csv("NASDAQ100")
    if name == "COMBINED":
        return sorted(set(read_universe_csv("SP500")) | set(read_universe_csv("NASDAQ100")))
    raise ValueError(f"지원하지 않는 유니버스입니다: {name}")


def extract_ticker(raw: pd.DataFrame, ticker: str) -> Optional[pd.DataFrame]:
    if raw is None or raw.empty:
        return None
    if not isinstance(raw.columns, pd.MultiIndex):
        frame = raw.copy()
    elif ticker in raw.columns.get_level_values(0):
        frame = raw.xs(ticker, axis=1, level=0).copy()
    elif ticker in raw.columns.get_level_values(1):
        frame = raw.xs(ticker, axis=1, level=1).copy()
    else:
        return None
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(-1)
    frame.columns = [str(c).title() for c in frame.columns]
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        return None
    return frame.dropna(subset=["Close"]).sort_index()


def add_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    if getattr(x.index, "tz", None) is not None:
        x.index = x.index.tz_localize(None)
    for period in (10, 20, 50, 150, 200):
        x[f"MA{period}"] = x["Close"].rolling(period).mean()
    x["Vol_MA10"] = x["Volume"].rolling(10).mean()
    x["Vol_MA50"] = x["Volume"].rolling(50).mean()
    x["Vol_Median50"] = x["Volume"].rolling(50).median()
    x["DollarVol_MA50"] = (x["Close"] * x["Volume"]).rolling(50).mean()
    true_range = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - x["Close"].shift()).abs(),
        (x["Low"] - x["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    x["ATR10"] = true_range.rolling(10).mean()
    x["ATR30"] = true_range.rolling(30).mean()
    return x


def download_prices(tickers: List[str], start: pd.Timestamp, end: pd.Timestamp,
                    cfg: Config) -> Dict[str, pd.DataFrame]:
    symbols = sorted(set(tickers + ["SPY", "QQQ"]))
    data: Dict[str, pd.DataFrame] = {}
    for offset in range(0, len(symbols), cfg.chunk_size):
        chunk = symbols[offset:offset + cfg.chunk_size]
        raw = pd.DataFrame()
        for attempt in range(1, cfg.retries + 1):
            try:
                raw = yf.download(
                    chunk,
                    start=start.strftime("%Y-%m-%d"),
                    end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    auto_adjust=True,
                    group_by="ticker",
                    multi_level_index=True,
                    threads=False,
                    progress=False,
                    timeout=60,
                )
                if not raw.empty:
                    break
            except Exception as exc:
                print(f"다운로드 재시도 {attempt}/{cfg.retries}: {exc}")
            time.sleep(attempt * 3)
        for ticker in chunk:
            frame = extract_ticker(raw, ticker)
            if frame is not None and len(frame) >= 260:
                data[ticker] = add_indicators(frame)
        print(f"가격 수집 {min(offset + len(chunk), len(symbols))}/{len(symbols)}, 유효 {len(data)}")
    return data


def index_at_or_before(frame: pd.DataFrame, dt: pd.Timestamp) -> Optional[int]:
    position = frame.index.searchsorted(dt, side="right") - 1
    return int(position) if position >= 0 else None


def next_index(frame: pd.DataFrame, dt: pd.Timestamp) -> Optional[int]:
    position = frame.index.searchsorted(dt, side="right")
    return int(position) if position < len(frame) else None


def safe_return(close: pd.Series, i: int, days: int) -> Optional[float]:
    if i - days < 0 or close.iloc[i - days] <= 0:
        return None
    return float(close.iloc[i] / close.iloc[i - days] - 1)


def calculate_rs(data: Dict[str, pd.DataFrame], tickers: List[str],
                 dt: pd.Timestamp) -> Dict[str, int]:
    values = {}
    for ticker in tickers:
        frame = data.get(ticker)
        if frame is None:
            continue
        i = index_at_or_before(frame, dt)
        if i is None:
            continue
        r3, r6, r12 = (safe_return(frame["Close"], i, n) for n in (63, 126, 252))
        if None not in (r3, r6, r12):
            values[ticker] = r3 * 0.4 + r6 * 0.3 + r12 * 0.3
    if not values:
        return {}
    series = pd.Series(values, dtype=float)
    return (series.rank(pct=True) * 99).round().astype(int).to_dict()


def market_state(data: Dict[str, pd.DataFrame], dt: pd.Timestamp) -> str:
    metrics = {}
    for ticker in ("SPY", "QQQ"):
        frame = data.get(ticker)
        if frame is None:
            return "UNKNOWN"
        i = index_at_or_before(frame, dt)
        if i is None or i < 210:
            return "UNKNOWN"
        row = frame.iloc[i]
        metrics[ticker] = (row.Close, row.MA50, row.MA200, frame.iloc[i - 10].MA50)
    spy, qqq = metrics["SPY"], metrics["QQQ"]
    if spy[0] < spy[2] or (spy[0] < spy[1] and qqq[0] < qqq[1]):
        return "RED"
    if spy[0] > spy[1] > spy[2] and qqq[0] > qqq[1] > qqq[2] and spy[1] > spy[3]:
        return "GREEN"
    return "CAUTION"


def passes_trend(frame: pd.DataFrame, i: int, rs: int, cfg: Config) -> bool:
    if i < 252:
        return False
    row = frame.iloc[i]
    window = frame.iloc[i - 251:i + 1]
    required = [row.Close, row.MA50, row.MA150, row.MA200, row.Vol_MA50,
                row.Vol_Median50, row.Vol_MA10, row.DollarVol_MA50]
    if any(pd.isna(v) for v in required):
        return False
    return bool(
        row.Close >= cfg.min_price
        and row.Close > row.MA50 > row.MA150 > row.MA200
        and row.MA200 > frame.iloc[i - 22].MA200
        and row.MA200 > frame.iloc[i - 44].MA200
        and row.Close >= window.Close.min() * 1.30
        and row.Close >= window.Close.max() * cfg.high52_ratio
        and rs >= cfg.min_rs
        and row.Vol_MA50 >= cfg.min_avg_volume
        and row.Vol_Median50 >= cfg.min_avg_volume * 0.4
        and row.Vol_MA10 >= cfg.min_avg_volume * 0.3
        and row.DollarVol_MA50 >= cfg.min_dollar_volume
    )


def analyze_pattern(frame: pd.DataFrame, i: int, cfg: Config) -> Optional[dict]:
    if i < 200:
        return None
    window = frame.iloc[i - 74:i + 1]
    row = window.iloc[-1]
    pivot = float(window.High.iloc[:-1].tail(20).max())
    base_low = float(window.Low.min())
    depth = (float(window.High.max()) / base_low - 1) * 100 if base_low > 0 else 999
    ranges = []
    for a, b in ((-60, -40), (-40, -20), (-20, None)):
        section = window.iloc[a:b]
        ranges.append(section.High.max() / section.Low.min() - 1)
    contraction = ranges[0] > ranges[1] > ranges[2]
    breakout = bool(
        row.Close >= pivot * (1 + cfg.entry_buffer_pct)
        and row.Close <= pivot * (1 + cfg.max_chase_pct)
        and row.Volume >= row.Vol_MA50 * cfg.breakout_volume_ratio
    )
    checks = [
        contraction,
        row.ATR10 < row.ATR30,
        row.Vol_MA10 < row.Vol_MA50 * 0.8,
        breakout,
        window.Low.tail(20).min() > window.Low.iloc[-40:-20].min(),
        window.Close.tail(10).std() / window.Close.tail(10).mean() < 0.04,
        depth <= 35,
        row.Close > row.MA20,
    ]
    stop = min(float(window.Low.tail(10).min()), float(row.MA20))
    risk_pct = (row.Close / stop - 1) * 100 if stop > 0 else 999
    return {
        "pivot": pivot,
        "score": int(sum(bool(x) for x in checks)),
        "breakout": breakout,
        "stop": stop,
        "risk_pct": risk_pct,
        "volume_ratio": float(row.Volume / row.Vol_MA50),
    }


def make_evaluation_dates(spy: pd.DataFrame, start: pd.Timestamp,
                          end: pd.Timestamp, frequency: str) -> List[pd.Timestamp]:
    index = spy.loc[(spy.index >= start) & (spy.index <= end)].index
    if frequency.upper() == "D":
        return list(index)
    values = pd.Series(index, index=index).resample(frequency).last().dropna()
    return [pd.Timestamp(x) for x in values.values]


def simulate_trade(frame: pd.DataFrame, entry_i: int, planned_entry: float,
                   planned_stop: float, shares: int, cfg: Config) -> dict:
    open_price = float(frame.Open.iloc[entry_i])
    if open_price > planned_entry * (1 + cfg.max_chase_pct):
        return {"cancelled": True, "reason": "GAP_ABOVE_MAX_CHASE"}
    entry = max(open_price, planned_entry) * (1 + cfg.slippage_pct)
    stop = min(planned_stop, entry * 0.99)
    risk = entry - stop
    if risk <= 0:
        return {"cancelled": True, "reason": "INVALID_RISK"}
    target1 = entry + cfg.target1_r * risk
    target2 = entry + cfg.target2_r * risk
    remaining = shares
    pnl = -cfg.commission
    target1_done = False
    final_i = min(entry_i + cfg.max_holding_days, len(frame) - 1)
    exit_price = float(frame.Close.iloc[final_i])
    exit_reason = "MAX_HOLD"

    for j in range(entry_i, final_i + 1):
        low, high, opening = float(frame.Low.iloc[j]), float(frame.High.iloc[j]), float(frame.Open.iloc[j])
        if low <= stop:
            fill = min(opening, stop) * (1 - cfg.slippage_pct)
            pnl += remaining * (fill - entry) - cfg.commission
            final_i, exit_price, exit_reason, remaining = j, fill, "STOP", 0
            break
        if not target1_done and high >= target1:
            quantity = min(max(1, int(shares * cfg.partial_at_target1)), remaining)
            fill = max(opening, target1) * (1 - cfg.slippage_pct)
            pnl += quantity * (fill - entry) - cfg.commission
            remaining -= quantity
            target1_done = True
            stop = max(stop, entry)
        if target1_done and remaining > 0 and high >= target2:
            fill = max(opening, target2) * (1 - cfg.slippage_pct)
            pnl += remaining * (fill - entry) - cfg.commission
            final_i, exit_price, exit_reason, remaining = j, fill, "TARGET2", 0
            break
    if remaining > 0:
        fill = float(frame.Close.iloc[final_i]) * (1 - cfg.slippage_pct)
        pnl += remaining * (fill - entry) - cfg.commission
        exit_price = fill
    return {
        "cancelled": False,
        "entry_date": str(frame.index[entry_i].date()),
        "entry_price": entry,
        "exit_date": str(frame.index[final_i].date()),
        "exit_price": exit_price,
        "shares": shares,
        "pnl": pnl,
        "return_pct": pnl / (entry * shares) * 100,
        "exit_reason": exit_reason,
        "holding_days": final_i - entry_i,
        "target1": target1,
        "target2": target2,
        "initial_stop": planned_stop,
    }


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return float((equity / equity.cummax() - 1).min() * 100)


def run_backtest(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    start, end = validate_dates(cfg)
    download_start = start - pd.Timedelta(days=cfg.warmup_days)
    tickers = get_universe(cfg.universe)
    print(f"유니버스 {len(tickers)}개 | 백테스트 {start.date()} ~ {end.date()}")
    data = download_prices(tickers, download_start, end, cfg)
    if "SPY" not in data or "QQQ" not in data:
        raise RuntimeError("SPY 또는 QQQ 가격 데이터가 없습니다.")

    dates = make_evaluation_dates(data["SPY"], start, end, cfg.frequency)
    cash = cfg.initial_cash
    locked_until: Dict[str, pd.Timestamp] = {}
    trades: List[dict] = []
    equity_rows: List[dict] = []

    for count, signal_date in enumerate(dates, 1):
        state = market_state(data, signal_date)
        ratings = calculate_rs(data, tickers, signal_date)
        candidates = []
        for ticker, rs in ratings.items():
            frame = data.get(ticker)
            if frame is None or locked_until.get(ticker, pd.Timestamp.min) >= signal_date:
                continue
            i = index_at_or_before(frame, signal_date)
            if i is None or not passes_trend(frame, i, rs, cfg):
                continue
            pattern = analyze_pattern(frame, i, cfg)
            if not pattern or not pattern["breakout"] or pattern["score"] < cfg.min_vcp_score:
                continue
            if not 0 < pattern["risk_pct"] <= cfg.max_structure_risk_pct:
                continue
            quality = rs + pattern["score"] * 3 + min(pattern["volume_ratio"], 3) * 2
            candidates.append((quality, ticker, rs, pattern))

        if cfg.market_filter_enabled and state == "RED":
            candidates = []
        candidates.sort(reverse=True)

        for quality, ticker, rs, pattern in candidates[:cfg.max_positions]:
            frame = data[ticker]
            entry_i = next_index(frame, signal_date)
            if entry_i is None:
                continue
            planned_entry = pattern["pivot"] * (1 + cfg.entry_buffer_pct)
            risk_per_share = planned_entry - pattern["stop"]
            if risk_per_share <= 0:
                continue
            risk_shares = math.floor((cash * cfg.account_risk_pct) / risk_per_share)
            cap_shares = math.floor((cash * cfg.max_position_pct) / planned_entry)
            shares = min(risk_shares, cap_shares)
            if shares < 1:
                continue
            result = simulate_trade(frame, entry_i, planned_entry, pattern["stop"], shares, cfg)
            if result["cancelled"]:
                continue
            cash += result["pnl"]
            locked_until[ticker] = pd.Timestamp(result["exit_date"])
            trades.append({
                "ticker": ticker,
                "signal_date": str(signal_date.date()),
                "market_state": state,
                "rs_rating": rs,
                "vcp_score": pattern["score"],
                "quality_score": round(quality, 2),
                "pivot": pattern["pivot"],
                "breakout_volume_ratio": pattern["volume_ratio"],
                **result,
                "equity_after_trade": cash,
            })
        equity_rows.append({
            "date": str(signal_date.date()),
            "equity": cash,
            "market_state": state,
            "signals": len(candidates),
        })
        if count % 20 == 0:
            print(f"평가 {count}/{len(dates)} | 거래 {len(trades)} | 자산 ${cash:,.2f}")

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)
    calendar_years = max((end - start).days / 365.25, 1 / 365.25)
    summary = {
        "start_date": str(start.date()),
        "end_date": str(end.date()),
        "universe": cfg.universe,
        "frequency": cfg.frequency,
        "initial_cash": cfg.initial_cash,
        "final_equity": cash,
        "total_return_pct": (cash / cfg.initial_cash - 1) * 100,
        "cagr_pct": ((cash / cfg.initial_cash) ** (1 / calendar_years) - 1) * 100,
        "max_drawdown_pct": max_drawdown(equity_df["equity"]) if not equity_df.empty else 0.0,
        "trades": int(len(trades_df)),
        "survivorship_bias_warning": True,
        "config": asdict(cfg),
    }
    if not trades_df.empty:
        wins = trades_df[trades_df.pnl > 0]
        losses = trades_df[trades_df.pnl < 0]
        gross_loss = float(-losses.pnl.sum())
        summary.update({
            "win_rate_pct": float((trades_df.pnl > 0).mean() * 100),
            "profit_factor": float(wins.pnl.sum()) / gross_loss if gross_loss > 0 else None,
            "avg_trade_pct": float(trades_df.return_pct.mean()),
            "median_trade_pct": float(trades_df.return_pct.median()),
            "avg_holding_days": float(trades_df.holding_days.mean()),
        })
    return trades_df, equity_df, summary



@dataclass
class Position:
    ticker: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_price: float
    shares_initial: int
    shares_remaining: int
    stop: float
    initial_stop: float
    target1: float
    target2: float
    risk_per_share: float
    invested_cost: float
    realized_pnl: float = 0.0
    target1_done: bool = False
    holding_days: int = 0
    rs_rating: int = 0
    vcp_score: int = 0
    quality_score: float = 0.0
    market_state: str = "UNKNOWN"


def bar_on(frame: pd.DataFrame, dt: pd.Timestamp) -> Optional[pd.Series]:
    if dt not in frame.index:
        return None
    row = frame.loc[dt]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row


def close_at_or_before(frame: pd.DataFrame, dt: pd.Timestamp) -> Optional[float]:
    i = index_at_or_before(frame, dt)
    if i is None:
        return None
    value = frame.Close.iloc[i]
    return None if pd.isna(value) else float(value)


def portfolio_equity(cash: float, positions: Dict[str, Position],
                     data: Dict[str, pd.DataFrame], dt: pd.Timestamp) -> float:
    value = cash
    for ticker, position in positions.items():
        close = close_at_or_before(data[ticker], dt)
        if close is not None:
            value += position.shares_remaining * close
    return float(value)


def sell_shares(position: Position, quantity: int, fill: float,
                cfg: Config) -> Tuple[float, float]:
    quantity = min(quantity, position.shares_remaining)
    proceeds = quantity * fill - cfg.commission
    pnl = quantity * (fill - position.entry_price) - cfg.commission
    position.shares_remaining -= quantity
    position.realized_pnl += pnl
    return proceeds, pnl


def close_trade_record(position: Position, exit_date: pd.Timestamp,
                       exit_price: float, exit_reason: str) -> dict:
    return {
        "ticker": position.ticker,
        "signal_date": str(position.signal_date.date()),
        "entry_date": str(position.entry_date.date()),
        "exit_date": str(exit_date.date()),
        "entry_price": position.entry_price,
        "exit_price": exit_price,
        "shares": position.shares_initial,
        "pnl": position.realized_pnl,
        "return_pct": position.realized_pnl / position.invested_cost * 100,
        "exit_reason": exit_reason,
        "holding_days": position.holding_days,
        "initial_stop": position.initial_stop,
        "target1": position.target1,
        "target2": position.target2,
        "rs_rating": position.rs_rating,
        "vcp_score": position.vcp_score,
        "quality_score": position.quality_score,
        "market_state": position.market_state,
    }


def run_backtest(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """현금과 동시 보유 종목을 날짜 순서대로 처리하는 이벤트 기반 백테스트."""
    start, end = validate_dates(cfg)
    download_start = start - pd.Timedelta(days=cfg.warmup_days)
    tickers = get_universe(cfg.universe)
    print(f"유니버스 {len(tickers)}개 | 백테스트 {start.date()} ~ {end.date()}")
    data = download_prices(tickers, download_start, end, cfg)
    if "SPY" not in data or "QQQ" not in data:
        raise RuntimeError("SPY 또는 QQQ 가격 데이터가 없습니다.")

    trading_days = list(data["SPY"].loc[
        (data["SPY"].index >= start) & (data["SPY"].index <= end)
    ].index)
    if not trading_days:
        raise RuntimeError("지정 기간에 거래일이 없습니다.")
    signal_days = set(make_evaluation_dates(data["SPY"], start, end, cfg.frequency))

    cash = float(cfg.initial_cash)
    positions: Dict[str, Position] = {}
    pending_orders: List[dict] = []
    trades: List[dict] = []
    equity_rows: List[dict] = []

    for day_number, dt in enumerate(trading_days, 1):
        # 1) 기존 포지션의 시가 갭 손절. 이 현금은 당일 신규 주문에 사용 가능하다.
        for ticker in list(positions):
            position = positions[ticker]
            row = bar_on(data[ticker], dt)
            if row is None:
                continue
            opening = float(row.Open)
            if opening <= position.stop:
                fill = opening * (1 - cfg.slippage_pct)
                proceeds, _ = sell_shares(position, position.shares_remaining, fill, cfg)
                cash += proceeds
                trades.append(close_trade_record(position, dt, fill, "GAP_STOP"))
                del positions[ticker]

        # 2) 전일 종가 신호를 오늘 시가에 체결한다.
        if pending_orders:
            pending_orders.sort(key=lambda x: x["quality_score"], reverse=True)
            for order in pending_orders:
                if len(positions) >= cfg.max_positions:
                    break
                ticker = order["ticker"]
                if ticker in positions:
                    continue
                row = bar_on(data[ticker], dt)
                if row is None:
                    continue
                opening = float(row.Open)
                planned_entry = float(order["planned_entry"])
                if opening > planned_entry * (1 + cfg.max_chase_pct):
                    continue
                entry = max(opening, planned_entry) * (1 + cfg.slippage_pct)
                stop = min(float(order["planned_stop"]), entry * 0.99)
                risk_per_share = entry - stop
                if risk_per_share <= 0:
                    continue

                equity_before_entry = portfolio_equity(cash, positions, data, dt)
                risk_shares = math.floor(
                    equity_before_entry * cfg.account_risk_pct / risk_per_share
                )
                cap_shares = math.floor(
                    equity_before_entry * cfg.max_position_pct / entry
                )
                cash_shares = math.floor(
                    max(0.0, cash - cfg.commission) / entry
                )
                shares = min(risk_shares, cap_shares, cash_shares)
                if shares < 1:
                    continue

                cost = shares * entry + cfg.commission
                cash -= cost
                positions[ticker] = Position(
                    ticker=ticker,
                    signal_date=order["signal_date"],
                    entry_date=dt,
                    entry_price=entry,
                    shares_initial=shares,
                    shares_remaining=shares,
                    stop=stop,
                    initial_stop=stop,
                    target1=entry + cfg.target1_r * risk_per_share,
                    target2=entry + cfg.target2_r * risk_per_share,
                    risk_per_share=risk_per_share,
                    invested_cost=cost,
                    rs_rating=order["rs_rating"],
                    vcp_score=order["vcp_score"],
                    quality_score=order["quality_score"],
                    market_state=order["market_state"],
                )
            pending_orders = []

        # 3) 장중 손절 및 익절. 같은 날 둘 다 닿으면 손절을 우선한다.
        for ticker in list(positions):
            position = positions[ticker]
            row = bar_on(data[ticker], dt)
            if row is None:
                continue
            low, high, opening = float(row.Low), float(row.High), float(row.Open)
            position.holding_days += 1

            if low <= position.stop:
                fill = min(opening, position.stop) * (1 - cfg.slippage_pct)
                proceeds, _ = sell_shares(position, position.shares_remaining, fill, cfg)
                cash += proceeds
                trades.append(close_trade_record(position, dt, fill, "STOP"))
                del positions[ticker]
                continue

            if not position.target1_done and high >= position.target1:
                quantity = min(
                    max(1, int(position.shares_initial * cfg.partial_at_target1)),
                    position.shares_remaining,
                )
                fill = max(opening, position.target1) * (1 - cfg.slippage_pct)
                proceeds, _ = sell_shares(position, quantity, fill, cfg)
                cash += proceeds
                position.target1_done = True
                position.stop = max(position.stop, position.entry_price)

            if ticker in positions and position.target1_done and high >= position.target2:
                fill = max(opening, position.target2) * (1 - cfg.slippage_pct)
                proceeds, _ = sell_shares(position, position.shares_remaining, fill, cfg)
                cash += proceeds
                trades.append(close_trade_record(position, dt, fill, "TARGET2"))
                del positions[ticker]
                continue

            if ticker in positions and position.holding_days >= cfg.max_holding_days:
                fill = float(row.Close) * (1 - cfg.slippage_pct)
                proceeds, _ = sell_shares(position, position.shares_remaining, fill, cfg)
                cash += proceeds
                trades.append(close_trade_record(position, dt, fill, "MAX_HOLD"))
                del positions[ticker]

        # 4) 종가 기준 신호를 만들고 다음 거래일 주문으로 넘긴다.
        if dt in signal_days:
            state = market_state(data, dt)
            ratings = calculate_rs(data, tickers, dt)
            orders = []
            if not (cfg.market_filter_enabled and state == "RED"):
                for ticker, rs in ratings.items():
                    if ticker in positions:
                        continue
                    frame = data.get(ticker)
                    if frame is None:
                        continue
                    i = index_at_or_before(frame, dt)
                    if i is None or not passes_trend(frame, i, rs, cfg):
                        continue
                    pattern = analyze_pattern(frame, i, cfg)
                    if (
                        not pattern
                        or not pattern["breakout"]
                        or pattern["score"] < cfg.min_vcp_score
                        or not 0 < pattern["risk_pct"] <= cfg.max_structure_risk_pct
                    ):
                        continue
                    quality = (
                        rs + pattern["score"] * 3
                        + min(pattern["volume_ratio"], 3) * 2
                    )
                    orders.append({
                        "ticker": ticker,
                        "signal_date": dt,
                        "planned_entry": pattern["pivot"] * (1 + cfg.entry_buffer_pct),
                        "planned_stop": pattern["stop"],
                        "rs_rating": rs,
                        "vcp_score": pattern["score"],
                        "quality_score": round(quality, 2),
                        "market_state": state,
                    })
            pending_orders = sorted(
                orders, key=lambda x: x["quality_score"], reverse=True
            )

        equity = portfolio_equity(cash, positions, data, dt)
        equity_rows.append({
            "date": str(dt.date()),
            "cash": cash,
            "positions": len(positions),
            "market_value": equity - cash,
            "equity": equity,
            "pending_orders": len(pending_orders),
        })
        if day_number % 20 == 0:
            print(
                f"진행 {day_number}/{len(trading_days)} | "
                f"보유 {len(positions)} | 완료거래 {len(trades)} | 자산 ${equity:,.2f}"
            )

    # 5) 종료일 종가에 모든 잔여 포지션을 강제 청산한다.
    last_day = trading_days[-1]
    for ticker in list(positions):
        position = positions[ticker]
        row = bar_on(data[ticker], last_day)
        if row is None:
            continue
        fill = float(row.Close) * (1 - cfg.slippage_pct)
        proceeds, _ = sell_shares(position, position.shares_remaining, fill, cfg)
        cash += proceeds
        trades.append(close_trade_record(position, last_day, fill, "END_DATE"))
        del positions[ticker]

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)
    if not equity_df.empty:
        equity_df.loc[equity_df.index[-1], "cash"] = cash
        equity_df.loc[equity_df.index[-1], "positions"] = 0
        equity_df.loc[equity_df.index[-1], "market_value"] = 0.0
        equity_df.loc[equity_df.index[-1], "equity"] = cash

    calendar_years = max((end - start).days / 365.25, 1 / 365.25)
    summary = {
        "start_date": str(start.date()),
        "end_date": str(end.date()),
        "universe": cfg.universe,
        "frequency": cfg.frequency,
        "initial_cash": cfg.initial_cash,
        "final_equity": cash,
        "total_return_pct": (cash / cfg.initial_cash - 1) * 100,
        "cagr_pct": ((cash / cfg.initial_cash) ** (1 / calendar_years) - 1) * 100,
        "max_drawdown_pct": max_drawdown(equity_df["equity"]),
        "trades": int(len(trades_df)),
        "max_concurrent_positions": cfg.max_positions,
        "event_driven_portfolio": True,
        "survivorship_bias_warning": True,
        "config": asdict(cfg),
    }
    if not trades_df.empty:
        wins = trades_df[trades_df.pnl > 0]
        losses = trades_df[trades_df.pnl < 0]
        gross_loss = float(-losses.pnl.sum())
        summary.update({
            "win_rate_pct": float((trades_df.pnl > 0).mean() * 100),
            "profit_factor": float(wins.pnl.sum()) / gross_loss if gross_loss > 0 else None,
            "avg_trade_pct": float(trades_df.return_pct.mean()),
            "median_trade_pct": float(trades_df.return_pct.median()),
            "avg_holding_days": float(trades_df.holding_days.mean()),
        })
    return trades_df, equity_df, summary

def main() -> None:
    parser = argparse.ArgumentParser(description="날짜 범위 지정 미너비니 백테스트")
    parser.add_argument("--start-date", required=True, help="시작일 YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="종료일 YYYY-MM-DD")
    parser.add_argument("--universe", choices=["SP500", "NASDAQ100", "COMBINED"], default="SP500")
    parser.add_argument("--frequency", choices=["D", "W-FRI"], default="W-FRI")
    parser.add_argument("--initial-cash", type=float, default=100000)
    parser.add_argument("--output-prefix", default="minervini_backtest")
    args = parser.parse_args()

    cfg = Config(
        start_date=args.start_date,
        end_date=args.end_date,
        universe=args.universe,
        frequency=args.frequency,
        initial_cash=args.initial_cash,
    )
    trades, equity, summary = run_backtest(cfg)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(f"{prefix}_trades.csv", index=False, encoding="utf-8-sig")
    equity.to_csv(f"{prefix}_equity.csv", index=False, encoding="utf-8-sig")
    with open(f"{prefix}_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"저장 완료: {prefix}_trades.csv, {prefix}_equity.csv, {prefix}_summary.json")


if __name__ == "__main__":
    main()
