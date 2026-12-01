from __future__ import annotations

from pathlib import Path
from typing import Optional
from config.universe_config import DEFAULT_CONFIG
from src.data_loader import build_historical_housing_macro_panel
from src.housing_decoupling_engine import (
    run_comprehensive_decoupling_verification,
    VerificationResults,
)


def execute_verification(
    output_dir: Path = Path("outputs"),
    use_live_proxies: bool = True,
    actual_data_csv: Optional[Path] = None,
    csv_override_path: Optional[Path] = None,
) -> VerificationResults:
    output_dir.mkdir(parents=True, exist_ok=True)
    panel = build_historical_housing_macro_panel(
        cfg=DEFAULT_CONFIG,
        use_live_proxies=use_live_proxies,
        csv_override_path=csv_override_path,
        actual_data_csv=actual_data_csv,
    )
    return run_comprehensive_decoupling_verification(panel, cfg=DEFAULT_CONFIG)
