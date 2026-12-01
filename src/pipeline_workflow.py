from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
from typing import Optional

from src.run_live_verification import execute_verification
from src.report_builder import build_all_artifacts


def run_full_pipeline(
    output_dir: Path,
    use_live_proxies: bool = True,
    actual_data_csv: Optional[Path] = None,
    csv_override_path: Optional[Path] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = execute_verification(
        output_dir=output_dir,
        use_live_proxies=use_live_proxies,
        actual_data_csv=actual_data_csv,
        csv_override_path=csv_override_path,
    )
    build_all_artifacts(results, output_dir=output_dir)

    r_script = Path("r_analytics/decoupling_econometrics.R")
    if r_script.exists() and shutil.which("Rscript"):
        subprocess.run(
            [
                "Rscript",
                str(r_script),
                str(output_dir / "mc_decoupling_paths.csv"),
                str(output_dir / "decoupling_r_summary.txt"),
            ],
            check=True,
        )
        build_all_artifacts(results, output_dir=output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Hyean Real Estate 3.25% Decoupling Quant Pipeline")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--offline", action="store_true", help="Skip live yfinance download")
    parser.add_argument(
        "--actual-csv",
        type=Path,
        default=None,
        help="Optional external actual data CSV (e.g., ECOS/MOLIT/HUG series merged by date)",
    )
    parser.add_argument(
        "--panel-csv",
        type=Path,
        default=None,
        help="Optional full replacement panel CSV",
    )
    args = parser.parse_args()
    run_full_pipeline(
        output_dir=args.output_dir,
        use_live_proxies=not args.offline,
        actual_data_csv=args.actual_csv,
        csv_override_path=args.panel_csv,
    )
