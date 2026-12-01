from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.housing_decoupling_engine import VerificationResults

plt.rcParams["axes.unicode_minus"] = False


def build_all_artifacts(results: VerificationResults, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    results.panel_df.to_csv(output_dir / "historical_housing_macro_panel.csv", index=False)
    results.mc_paths_df.to_csv(output_dir / "mc_decoupling_paths.csv", index=False)
    results.claims_summary_table.to_csv(output_dir / "all_18_claims_verification.csv", index=False)

    df = results.panel_df

    # Chart 1: Long-Term Housing Decoupling & Transaction Freeze
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8.0), dpi=160, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    ax1.plot(df["date"], df["sale_price_idx"], label="Sale Price Index (100=2015)", color="#1E3A8A", linewidth=2.2)
    ax1.plot(df["date"], df["jeonse_price_idx"], label="Jeonse Price Index", color="#15803D", linewidth=2.0)
    ax1.plot(df["date"], df["wolse_price_idx"], label="Wolse (Monthly Rent) Index", color="#B91C1C", linewidth=2.5)
    ax1.axvspan(
        pd.Timestamp("2024-08-01"),
        df["date"].max(),
        color="#FECACA",
        alpha=0.30,
        label="3.25% Base Rate Inversion Regime",
    )
    ax1.set_title(
        "Chart 1: Long-Term Housing Decoupling & Transaction Freeze (2015-2026)",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Price Index (2015.01 = 100)", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9.5)

    ax2.bar(df["date"], df["tx_volume_idx"], width=22, color="#64748B", alpha=0.75, label="Transaction Volume Index")
    ax2_t = ax2.twinx()
    ax2_t.plot(df["date"], df["bid_ask_spread_pct"], color="#D97706", linewidth=1.8, label="Bid-Ask Spread (%)")
    ax2.set_ylabel("Tx Volume Index", fontsize=10)
    ax2_t.set_ylabel("Bid-Ask Spread (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_t.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "chart_1_housing_decoupling_and_freeze.png")
    plt.close(fig)

    # Chart 2: Poterba User Cost Surge & Cap Rate Inversion
    fig, ax = plt.subplots(figsize=(12.5, 5.0), dpi=160)
    ax.plot(df["date"], df["user_cost_rate"] * 100, label="Poterba User Cost Rate (%)", color="#B91C1C", linewidth=2.1)
    ax.plot(df["date"], df["mortgage_rate_rm"] * 100, label="Mortgage Rate r_m (%)", color="#1D4ED8", linewidth=1.9)
    ax.plot(df["date"], df["net_cap_rate"] * 100, label="Net Cap Rate (%)", color="#15803D", linewidth=1.9)
    ax.fill_between(
        df["date"],
        df["net_cap_rate"] * 100,
        df["mortgage_rate_rm"] * 100,
        where=(df["net_cap_rate"] < df["mortgage_rate_rm"]),
        color="#FCA5A5",
        alpha=0.35,
        label="Negative Carry (Cap Rate < r_m)",
    )
    ax.set_title(
        "Chart 2: Poterba User Cost Surge & Cap Rate Inversion (2015-2026)",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("Annualized Rate (%)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_dir / "chart_2_poterba_user_cost_inversion.png")
    plt.close(fig)

    # Chart 3: Wolse-fication Nash Equilibrium & Two-Tier Tail Risk
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)
    w_df = results.wolse_inversion_table
    x = np.arange(len(w_df))
    w = 0.35
    ax_l.bar(x - w / 2, w_df["tenant_annual_saving_manwon"], w, label="Tenant Saving (r_m - rho)", color="#2563EB")
    ax_l.bar(x + w / 2, w_df["landlord_annual_gain_manwon"], w, label="Landlord Gain (rho - r_d)", color="#DB2777")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(
        [
            f"{r.scenario_en}\n(r_d:{r.r_d_pct:.2f}%, rho:{r.rho_pct:.2f}%\nr_m:{r.r_m_pct:.2f}%)"
            for _, r in w_df.iterrows()
        ],
        fontsize=8.2,
    )
    ax_l.set_ylim(0, 345)
    ax_l.set_title("Chart 3A: Wolse-fication Nash Equilibrium (300M KRW)", fontsize=11, fontweight="bold")
    ax_l.set_ylabel("Annual Cashflow Gain (10k KRW)")
    ax_l.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_l.legend(fontsize=8.5)

    t_df = results.tail_risk_two_tier_df
    colors = ["#16A34A" if jr < 70.0 else "#DC2626" for jr in t_df["jeonse_ratio_pct"]]
    ax_r.bar(
        t_df["jeonse_ratio_pct"].astype(str) + "%",
        t_df["two_tier_spread_manwon"],
        color=colors,
        width=0.55,
        label="Two-Tier Deposit Gap",
    )
    ax_r.plot(
        t_df["jeonse_ratio_pct"].astype(str) + "%",
        t_df["deposit_shortfall_manwon"],
        color="#111827",
        marker="o",
        linewidth=2.0,
        label="Reverse-Jeonse Shortfall",
    )
    ax_r.set_title("Chart 3B: Two-Tier Spread & >=70% Jeonse Ratio Tail Risk", fontsize=11, fontweight="bold")
    ax_r.set_xlabel("Jeonse-to-Sale Ratio (%)")
    ax_r.set_ylabel("Amount (10k KRW)")
    ax_r.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_r.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(output_dir / "chart_3_wolse_inversion_and_tail_risk.png")
    plt.close(fig)

    # Chart 4: Duration & Cashflow Hedge Strategy Performance
    fig, ax = plt.subplots(figsize=(12.2, 5.0), dpi=160)
    s_df = results.strategy_hedge_table
    y_pos = np.arange(len(s_df))
    ax.barh(y_pos, s_df["expected_annual_benefit_manwon"], color=["#1D4ED8", "#047857", "#B91C1C"], height=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_df["participant_en"], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Annual Cashflow & Bridge-Loss Protection Benefit (10k KRW)")
    ax.set_title(
        "Chart 4: Duration & Cashflow Hedge Strategy Performance by Participant",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    for idx, row in s_df.iterrows():
        ax.text(
            row["expected_annual_benefit_manwon"] + 25,
            idx,
            f"+{row['expected_annual_benefit_manwon']:.0f}0k KRW/yr (Tail Risk -{row['tail_risk_reduction_pct']:.1f}%)",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_xlim(0, 2250)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "chart_4_participant_hedge_strategies.png")
    plt.close(fig)

    # Markdown 종합 검증 리포트 출력
    r_summary_text = ""
    r_summary_path = output_dir / "decoupling_r_summary.txt"
    if r_summary_path.exists():
        r_summary_text = r_summary_path.read_text(encoding="utf-8")

    audit = results.verification_audit
    wolse_md = results.wolse_inversion_table.drop(columns=["scenario_en"])
    strategy_md = results.strategy_hedge_table.drop(columns=["participant_en"])

    md_lines = [
        "# 기준금리 3.25% 역전 시대의 부동산 디커플링 및 테일 리스크 전수 검증 리포트 (2015 ~ 2026)",
        (
            f"- **검증 무결성 감사(Audit)**: 총 `{audit['total_claims']}`개 원문 명제 중 "
            f"`{audit['verified_count']}`개 검증 완료 (`ALL_CLAIMS_VERIFIED = {audit['all_claims_verified']}`, "
            f"`ALL_REGRESSION_TESTS_PASSED = {audit['all_regression_tests_passed']}`)"
        ),
        "",
        "## 0. 원문 전체 18개 문단·수식·전략 1:1 검증 판정표",
        results.claims_summary_table.to_markdown(index=False),
        "",
        "## 1. 통화정책 파급경로 및 포터바(Poterba) 사용자 비용 균형식 검증",
        results.poterba_regime_table.to_markdown(index=False),
        "",
        "## 2. 매매 위축 vs 전월세 폭등 역설: 비탄력 수급 및 회귀 가설 검정",
        results.supply_demand_tests.to_markdown(index=False),
        "",
        "## 3. 신세의 월세화(Wolse-fication) 역전 부등식 (r_d < rho < r_m) 검증",
        wolse_md.to_markdown(index=False),
        "",
        "## 4. 이원 가격(Two-Tier) 스프레드 및 전세가율 70% 테일 리스크 스트레스 테스트",
        results.tail_risk_two_tier_df.to_markdown(index=False),
        "",
        "## 5. 듀레이션 및 현금흐름 기반 3대 주체 헤지 전략 성과 비교",
        strategy_md.to_markdown(index=False),
        "",
        "## 6. R 교차검증 결과 (2,000 Paths Monte Carlo & OLS)",
        "```text",
        r_summary_text.strip() if r_summary_text else "R script pending execution.",
        "```",
    ]
    (output_dir / "blog_verification_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
