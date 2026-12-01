from pathlib import Path
import numpy as np
from config.universe_config import DEFAULT_CONFIG
from src.data_loader import build_historical_housing_macro_panel
from src.housing_decoupling_engine import compute_poterba_user_cost, run_comprehensive_decoupling_verification
from src.report_builder import build_all_artifacts


def test_poterba_user_cost_exact_identity():
    uc = compute_poterba_user_cost(
        price=np.array([10.0]),
        r_m=np.array([0.05]),
        tau_y=0.20,
        tau_p=0.005,
        delta=0.015,
        gamma=np.array([0.02]),
        pi_e=np.array([-0.01]),
    )
    assert np.isclose(uc[0], 0.90, atol=1e-9)


def test_all_18_claims_and_regressions_verified(tmp_path: Path):
    panel = build_historical_housing_macro_panel(cfg=DEFAULT_CONFIG, use_live_proxies=False)
    assert len(panel) == 144

    res = run_comprehensive_decoupling_verification(panel, cfg=DEFAULT_CONFIG)

    assert res.verification_audit["total_claims"] == 18
    assert res.verification_audit["verified_count"] == 18
    assert res.verification_audit["all_claims_verified"] is True
    assert res.verification_audit["all_regression_tests_passed"] is True
    assert (res.claims_summary_table["status"] == "VERIFIED").all()
    assert res.supply_demand_tests["passed"].all()

    build_all_artifacts(res, output_dir=tmp_path)
    expected_files = [
        "historical_housing_macro_panel.csv",
        "mc_decoupling_paths.csv",
        "all_18_claims_verification.csv",
        "chart_1_housing_decoupling_and_freeze.png",
        "chart_2_poterba_user_cost_inversion.png",
        "chart_3_wolse_inversion_and_tail_risk.png",
        "chart_4_participant_hedge_strategies.png",
        "blog_verification_summary.md",
    ]
    for fname in expected_files:
        assert (tmp_path / fname).exists(), f"Missing artifact: {fname}"
