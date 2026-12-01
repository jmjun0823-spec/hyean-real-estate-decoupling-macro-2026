from __future__ import annotations

import logging
from typing import Dict, Optional
import pandas as pd

logger = logging.getLogger(__name__)


def fetch_macro_market_proxies(
    start_date: str,
    end_date: str,
    tickers: Dict[str, str],
) -> Optional[pd.DataFrame]:
    """
    yfinance를 통해 장기 거시 금리 및 자산 프록시 시계열을 월별 리샘플링하여 반환.
    오프라인/네트워크 제한 환경에서는 None을 반환하여 내장 패널로 자동 전환.
    """
    try:
        import yfinance as yf

        raw = yf.download(
            list(tickers.values()),
            start=start_date,
            end=end_date,
            interval="1mo",
            progress=False,
            auto_adjust=True,
        )
        if raw is None or raw.empty:
            return None

        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        inv_map = {v: k for k, v in tickers.items()}
        close = close.rename(columns=inv_map).dropna(how="all")
        close.index = pd.to_datetime(close.index).to_period("M").to_timestamp()
        return close
    except Exception as exc:
        logger.warning("Live market fetch unavailable (%s); using calibrated panel.", exc)
        return None
