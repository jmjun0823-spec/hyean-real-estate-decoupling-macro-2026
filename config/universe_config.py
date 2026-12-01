from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class PoterbaParams:
    """포터바(Poterba) 주택 사용자 비용 방정식 기본 파라미터"""
    base_price_krw_100m: float = 10.0         # 기준 주택 매매가 P (10억 원)
    marginal_income_tax: float = 0.24         # 한계소득세율 tau_y (이자공제 반영)
    effective_property_tax: float = 0.0045    # 실효 보유세율 tau_p (0.45%)
    depreciation_maint: float = 0.015         # 감가상각 및 유지보수율 delta (1.5%)
    base_risk_premium: float = 0.012          # 평시 리스크 프리미엄 gamma (1.2%)
    stress_risk_premium: float = 0.027        # 고금리·불확실성 확대 시 gamma (2.7%)


@dataclass(frozen=True)
class RegulatoryAndRateConfig:
    """기준금리 3.25% 역전 환경 금리 및 공적 보증·규제 파라미터"""
    target_base_rate: float = 0.0325          # 한국은행 기준금리 3.25%
    mortgage_rate_bounds: Tuple[float, float] = (0.045, 0.058)  # 주담대 금리 4~5%대 중후반
    hug_hf_statutory_conversion_rate: float = 0.0375            # HUG·HF 기준 전월세 전환율 rho (3.75%)
    dsr_regulatory_cap: float = 0.40          # 시중 DSR 규제 한도 40%
    prudent_dsr_after_tax_cap: float = 0.30   # 1주택 갈아타기 권장 상한 (세후 가처분소득 30%)
    jeonse_ratio_danger_line: float = 0.70    # 역전세·깡통전세 디레버리징 임계선 (전세가율 70%)
    renewal_rent_cap: float = 0.05            # 계약갱신청구권 보증금 인상 상한 (5%)
    loss_aversion_threshold_spread: float = 6.5  # 거래절벽 유발 매도-매수 호가 스프레드 임계치 (%)


@dataclass(frozen=True)
class AnalysisUniverseConfig:
    """장기 시계열(2015.01 ~ 2026.12, 144개월) 및 시뮬레이션 설정"""
    start_date: str = "2015-01-01"
    end_date: str = "2026-12-01"
    n_months: int = 144
    n_mc_paths: int = 2000
    random_seed: int = 20261201
    poterba: PoterbaParams = field(default_factory=PoterbaParams)
    rules: RegulatoryAndRateConfig = field(default_factory=RegulatoryAndRateConfig)
    proxies: Dict[str, str] = field(default_factory=lambda: {
        "us_10y": "^TNX",
        "kr_etf": "EWY",
        "reits_etf": "VNQ",
        "kospi": "^KS11",
    })


DEFAULT_CONFIG = AnalysisUniverseConfig()
