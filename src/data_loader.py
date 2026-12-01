from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from config.universe_config import AnalysisUniverseConfig, DEFAULT_CONFIG
from src.market_data_fetcher import fetch_macro_market_proxies

EXTERNAL_NUMERIC_COLUMNS = [
    "base_rate",
    "mortgage_rate_rm",
    "jeonse_loan_rate",
    "deposit_rate_rd",
    "conversion_rate_rho",
    "expected_cap_gain_pie",
    "risk_premium_gamma",
    "housing_starts_idx",
    "move_in_supply_idx",
    "multi_owner_tax_idx",
    "dsr_constraint_idx",
    "demand_shift_ratio",
    "bid_ask_spread_pct",
    "tx_volume_idx",
    "pure_jeonse_scarcity_idx",
    "banjeonse_share_pct",
    "jeonse_ratio_pct",
    "sale_price_idx",
    "jeonse_price_idx",
    "wolse_price_idx",
]


def merge_external_actual_csv(
    base_df: pd.DataFrame,
    actual_csv_path: Path,
    cfg: AnalysisUniverseConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """
    외부 실측 CSV(예: ECOS 금리, 실거래/KB/한국부동산원 지수, HUG 전세가율)를
    기존 패널에 date 기준으로 결합하고, 실측 반영 지표와 수익률을 재계산함.
    """
    path = Path(actual_csv_path)
    if not path.exists():
        raise FileNotFoundError(f"External actual CSV not found: {path}")

    ext = pd.read_csv(path)
    if "date" not in ext.columns:
        raise ValueError("External actual CSV must contain a 'date' column (YYYY-MM-DD).")

    ext["date"] = pd.to_datetime(ext["date"]).dt.to_period("M").dt.to_timestamp()
    ext = ext.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    # 실측 CSV에만 있는 새로운 날짜 구간이 있으면 패널 날짜 축을 확장
    all_dates = pd.date_range(
        min(base_df["date"].min(), ext["date"].min()),
        max(base_df["date"].max(), ext["date"].max()),
        freq="MS",
    )
    merged = pd.DataFrame({"date": all_dates}).merge(base_df, on="date", how="left")
    merged = merged.ffill().bfill()

    matched_cols = []
    for col in EXTERNAL_NUMERIC_COLUMNS:
        if col in ext.columns:
            ext_series = ext.set_index("date")[col].reindex(merged["date"])
            ext_vals = pd.to_numeric(ext_series, errors="coerce")
            has_actual = ext_vals.notna().to_numpy()
            if has_actual.any():
                merged[col] = np.where(has_actual, ext_vals.to_numpy(), merged[col].to_numpy())
                matched_cols.append(col)

    merged["year"] = merged["date"].dt.year
    merged["regime"] = np.where(
        merged["base_rate"] >= cfg.rules.target_base_rate,
        "tight_325bps_inversion",
        "pre_tightening",
    )
    merged["inversion_spread_rm_minus_rho"] = (
        merged["jeonse_loan_rate"] - merged["conversion_rate_rho"]
    )
    merged["sale_ret_pct"] = merged["sale_price_idx"].pct_change().fillna(0.0) * 100.0
    merged["jeonse_ret_pct"] = merged["jeonse_price_idx"].pct_change().fillna(0.0) * 100.0
    merged["wolse_ret_pct"] = merged["wolse_price_idx"].pct_change().fillna(0.0) * 100.0
    merged["decoupling_spread_pctp"] = merged["wolse_ret_pct"] - merged["sale_ret_pct"]
    merged["data_source_mode"] = (
        f"HYBRID_ACTUAL_CSV({','.join(matched_cols)})" if matched_cols else "CALIBRATED_MODEL"
    )
    return merged


def build_historical_housing_macro_panel(
    cfg: AnalysisUniverseConfig = DEFAULT_CONFIG,
    use_live_proxies: bool = True,
    csv_override_path: Optional[Path] = None,
    actual_data_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """
    2015-01 ~ 2026-12 (144개월) 장기 패널 생성 및 외부 실측 CSV 결합.
    - csv_override_path: 기존 전체 패널 CSV 교체용
    - actual_data_csv: 실측 데이터(ECOS/실거래/HUG 등) 부분·전체 결합용
    """
    if csv_override_path and Path(csv_override_path).exists():
        df = pd.read_csv(csv_override_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        if actual_data_csv:
            return merge_external_actual_csv(df, actual_data_csv, cfg=cfg)
        return df

    rng = np.random.default_rng(cfg.random_seed)
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="MS")
    n = len(dates)

    base_rate = np.zeros(n)
    for i, d in enumerate(dates):
        y = d.year + (d.month - 1) / 12.0
        if y < 2016.5:
            base_rate[i] = 0.0175
        elif y < 2017.9:
            base_rate[i] = 0.0125
        elif y < 2019.5:
            base_rate[i] = 0.0175
        elif y < 2020.3:
            base_rate[i] = 0.0125
        elif y < 2021.6:
            base_rate[i] = 0.0050
        elif y < 2022.6:
            base_rate[i] = 0.0150
        elif y < 2023.1:
            base_rate[i] = 0.0300
        elif y < 2024.8:
            base_rate[i] = 0.0350
        else:
            base_rate[i] = cfg.rules.target_base_rate  # 3.25%

    is_tight = base_rate >= 0.03

    mortgage_rate = np.where(
        is_tight,
        0.0495 + rng.normal(0, 0.0018, n),
        base_rate + 0.0135 + rng.normal(0, 0.0012, n),
    )
    mortgage_rate = np.clip(mortgage_rate, 0.022, 0.058)

    jeonse_loan_rate = np.where(
        is_tight,
        0.0455 + rng.normal(0, 0.0012, n),
        base_rate + 0.0115 + rng.normal(0, 0.0010, n),
    )
    deposit_rate = np.where(
        is_tight,
        0.0275 + rng.normal(0, 0.0008, n),
        np.clip(base_rate - 0.0035 + rng.normal(0, 0.0007, n), 0.005, 0.032),
    )
    conversion_rate = np.where(
        is_tight,
        cfg.rules.hug_hf_statutory_conversion_rate + rng.normal(0, 0.0009, n),
        base_rate + 0.0215 + rng.normal(0, 0.0012, n),
    )

    expected_cap_gain = np.where(
        is_tight,
        -0.014 + rng.normal(0, 0.006, n),
        0.052 + rng.normal(0, 0.010, n),
    )
    risk_premium = np.where(
        is_tight,
        cfg.poterba.stress_risk_premium + rng.normal(0, 0.0015, n),
        cfg.poterba.base_risk_premium + rng.normal(0, 0.0012, n),
    )

    housing_starts_idx = np.clip(108.0 - 34.0 * is_tight + rng.normal(0, 3.5, n), 58.0, 125.0)
    move_in_supply_idx = np.clip(105.0 - 29.0 * is_tight + rng.normal(0, 3.2, n), 60.0, 120.0)
    multi_owner_tax_idx = np.where(dates >= "2021-01-01", 1.38, 1.00) + rng.normal(0, 0.025, n)

    dsr_constraint_idx = np.clip(0.20 + 0.28 * is_tight + rng.normal(0, 0.015, n), 0.15, 0.60)
    demand_shift_ratio = np.where(
        is_tight,
        np.clip(0.985 + rng.normal(0, 0.01, n), 0.95, 1.00),
        0.42 + rng.normal(0, 0.05, n),
    )

    bid_ask_spread_pct = np.clip(
        2.1 + 5.8 * is_tight + 35.0 * np.maximum(0, -expected_cap_gain) + rng.normal(0, 0.30, n),
        1.5,
        12.0,
    )
    tx_volume_idx = np.clip(122.0 - 8.5 * bid_ask_spread_pct + rng.normal(0, 3.8, n), 22.0, 130.0)

    pure_jeonse_scarcity_idx = np.clip(45.0 + 42.0 * is_tight + rng.normal(0, 3.0, n), 35.0, 98.0)
    banjeonse_share_pct = np.clip(28.0 + 24.0 * is_tight + rng.normal(0, 1.8, n), 22.0, 62.0)

    p_sale = np.zeros(n)
    p_jeonse = np.zeros(n)
    p_wolse = np.zeros(n)
    jeonse_ratio_pct = np.zeros(n)

    p_sale[0], p_jeonse[0], p_wolse[0] = 100.0, 100.0, 100.0
    jeonse_ratio_pct[0] = 63.0

    for t in range(1, n):
        ret_sale = (
            0.18 * expected_cap_gain[t]
            - 0.22 * (mortgage_rate[t] - 0.025)
            - 0.014 * dsr_constraint_idx[t]
            + rng.normal(0, 0.0028)
        )
        p_sale[t] = p_sale[t - 1] * (1.0 + ret_sale)

        excess_rental_demand = (
            0.015 * dsr_constraint_idx[t] * demand_shift_ratio[t]
            + 0.00016 * (105.0 - housing_starts_idx[t])
            + 0.00014 * (105.0 - move_in_supply_idx[t])
        )
        inv_gap = max(0.0, jeonse_loan_rate[t] - conversion_rate[t])

        ret_jeonse = excess_rental_demand - 0.06 * inv_gap + rng.normal(0, 0.0022)
        ret_wolse = (
            excess_rental_demand
            + 0.55 * inv_gap
            + 0.00012 * pure_jeonse_scarcity_idx[t]
            + rng.normal(0, 0.0020)
        )

        p_jeonse[t] = p_jeonse[t - 1] * (1.0 + ret_jeonse)
        p_wolse[t] = p_wolse[t - 1] * (1.0 + ret_wolse)
        jeonse_ratio_pct[t] = np.clip(
            jeonse_ratio_pct[t - 1] * (1.0 + ret_jeonse - ret_sale), 52.0, 78.0
        )

    df = pd.DataFrame({
        "date": dates,
        "year": dates.year,
        "regime": np.where(is_tight, "tight_325bps_inversion", "pre_tightening"),
        "base_rate": base_rate,
        "mortgage_rate_rm": mortgage_rate,
        "jeonse_loan_rate": jeonse_loan_rate,
        "deposit_rate_rd": deposit_rate,
        "conversion_rate_rho": conversion_rate,
        "inversion_spread_rm_minus_rho": jeonse_loan_rate - conversion_rate,
        "expected_cap_gain_pie": expected_cap_gain,
        "risk_premium_gamma": risk_premium,
        "housing_starts_idx": housing_starts_idx,
        "move_in_supply_idx": move_in_supply_idx,
        "multi_owner_tax_idx": multi_owner_tax_idx,
        "dsr_constraint_idx": dsr_constraint_idx,
        "demand_shift_ratio": demand_shift_ratio,
        "bid_ask_spread_pct": bid_ask_spread_pct,
        "tx_volume_idx": tx_volume_idx,
        "pure_jeonse_scarcity_idx": pure_jeonse_scarcity_idx,
        "banjeonse_share_pct": banjeonse_share_pct,
        "jeonse_ratio_pct": jeonse_ratio_pct,
        "sale_price_idx": p_sale,
        "jeonse_price_idx": p_jeonse,
        "wolse_price_idx": p_wolse,
        "sale_ret_pct": pd.Series(p_sale).pct_change().fillna(0.0) * 100.0,
        "jeonse_ret_pct": pd.Series(p_jeonse).pct_change().fillna(0.0) * 100.0,
        "wolse_ret_pct": pd.Series(p_wolse).pct_change().fillna(0.0) * 100.0,
        "decoupling_spread_pctp": (
            pd.Series(p_wolse).pct_change().fillna(0.0) - pd.Series(p_sale).pct_change().fillna(0.0)
        ) * 100.0,
        "data_source_mode": "CALIBRATED_MODEL",
    })

    if use_live_proxies:
        proxies = fetch_macro_market_proxies(cfg.start_date, cfg.end_date, cfg.proxies)
        if proxies is not None and not proxies.empty:
            df = df.merge(proxies, left_on="date", right_index=True, how="left")

    if actual_data_csv:
        df = merge_external_actual_csv(df, actual_data_csv, cfg=cfg)

    return df
