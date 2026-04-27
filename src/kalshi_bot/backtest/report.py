"""Backtest report writers.

Given a ``BacktestResult`` and an output directory, emits:

  - ``result.json``        canonical JSON of the full BacktestResult
                           (deterministic — see ``result.py:to_json``)
  - ``summary.md``         human-readable headline summary with metrics
                           and an ASCII calibration plot
  - ``config.yaml``        copy of the config used (echoed back from
                           the result, so a re-run can be reproduced)
  - ``replay_seed.txt``    seed file (empty under the deterministic
                           harness — present so an audit shows we
                           used no randomness)

The report directory is created if it doesn't exist. Existing files
are overwritten.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from kalshi_bot.backtest.result import BacktestResult, to_json
from kalshi_bot.metrics import (
    BrierResult,
    CalibrationResult,
    DrawdownResult,
    FeeDragResult,
    HitRateResult,
    PnLResult,
    compute_brier,
    compute_calibration,
    compute_fee_drag,
    compute_hit_rate_by_edge,
    compute_max_drawdown,
    compute_pnl,
)


def write_report(result: BacktestResult, out_dir: Path) -> None:
    """Write all four files into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(to_json(result, indent=2))
    (out_dir / "summary.md").write_text(_render_summary_md(result))
    (out_dir / "config.yaml").write_text(_render_config_yaml(result))
    (out_dir / "replay_seed.txt").write_text(
        "no random seeds used — harness is deterministic\n"
    )


def _render_config_yaml(result: BacktestResult) -> str:
    """Echo the config used into a YAML document for re-runs."""
    cfg = result.config
    payload = {
        "cadence_seconds": cfg.cadence_seconds,
        "fill_model": cfg.fill_model,
        "bankroll_cents": cfg.bankroll_cents,
        "max_position_pct_bankroll": cfg.max_position_pct_bankroll,
        "max_total_exposure_pct": cfg.max_total_exposure_pct,
        "live_threshold": {
            "min_edge_multiple_of_fees": cfg.live_threshold.min_edge_multiple_of_fees,
            "min_edge_pp": cfg.live_threshold.min_edge_pp,
            "price_min_cents": cfg.live_threshold.price_min_cents,
            "price_max_cents": cfg.live_threshold.price_max_cents,
        },
        "shadow_threshold": {
            "min_edge_multiple_of_fees": cfg.shadow_threshold.min_edge_multiple_of_fees,
            "min_edge_pp": cfg.shadow_threshold.min_edge_pp,
            "price_min_cents": cfg.shadow_threshold.price_min_cents,
            "price_max_cents": cfg.shadow_threshold.price_max_cents,
        },
    }
    return yaml.safe_dump(payload, sort_keys=True, default_flow_style=False)


def _render_summary_md(result: BacktestResult) -> str:
    """Human-readable summary. Compact, scannable, no smoke."""
    pnl = compute_pnl(result)
    drag = compute_fee_drag(result)
    cal = compute_calibration(result)
    brier = compute_brier(result)
    hr = compute_hit_rate_by_edge(result)
    dd = compute_max_drawdown(result)

    lines: list[str] = []
    lines.append(f"# Backtest report — {result.strategy_name}")
    lines.append("")
    lines.append("## Run metadata")
    lines.append("")
    lines.append(f"- start_ms: {result.start_ms}")
    lines.append(f"- end_ms:   {result.end_ms}")
    lines.append(
        f"- duration: {drag.backtest_duration_days:.3f} days"
    )
    lines.append(
        f"- watchlist: {', '.join(result.watchlist)}"
    )
    lines.append(
        f"- cadence: {result.config.cadence_seconds}s | "
        f"bankroll: {result.config.bankroll_cents}¢"
    )
    lines.append("")
    lines.append("## Headline P&L")
    lines.append("")
    lines.append(f"- gross_pnl: {pnl.gross_pnl_cents}¢")
    lines.append(f"- fees:      {pnl.fees_paid_cents}¢")
    lines.append(f"- **net_pnl: {pnl.net_pnl_cents}¢**")
    lines.append(
        f"- open positions at end: {pnl.open_position_count} "
        f"(cost basis {pnl.open_position_cost_basis_cents}¢)"
    )
    lines.append("")
    lines.append("## Activity")
    lines.append("")
    lines.append(f"- intents: {len(result.intents)}")
    lines.append(f"- fills:   {len(result.fills)}")
    lines.append(f"- settlements: {len(result.settlements)}")
    lines.append("")
    lines.append("## Fee drag")
    lines.append("")
    lines.append(f"- total fees:   {drag.total_fees_cents}¢")
    lines.append(f"- deployed:     {drag.total_capital_deployed_cents}¢")
    lines.append(f"- drag:         {drag.drag_pct * 100:.2f}%")
    lines.append(
        f"- per-month:    {drag.drag_pct_per_month * 100:.2f}% "
        f"(unreliable on short backtests)"
    )
    lines.append("")
    lines.append("## Brier")
    lines.append("")
    lines.append(_render_brier(brier))
    lines.append("")
    lines.append("## Calibration (live cohort)")
    lines.append("")
    lines.append(_render_calibration_ascii(cal))
    lines.append("")
    lines.append("## Hit rate by edge (live cohort)")
    lines.append("")
    lines.append(_render_hit_rate(hr))
    lines.append("")
    lines.append("## Drawdown")
    lines.append("")
    lines.append(_render_drawdown(dd))
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "Caveats on every metric live in the docstrings of "
        "`kalshi_bot.metrics`. Read them before trusting any "
        "headline number — small samples lie."
    )
    return "\n".join(lines) + "\n"


def _render_brier(b: BrierResult) -> str:
    if b.live_n == 0 and b.shadow_or_live_n == 0:
        return "no settled buy fills — Brier undefined"
    lines: list[str] = []
    lines.append(f"- live n={b.live_n}")
    if b.live_brier_score is not None:
        lines.append(f"  - brier:       {b.live_brier_score:.4f}")
        lines.append(f"  - naive:       {b.live_naive_baseline:.4f}")
        if b.live_brier_skill_score is not None:
            lines.append(f"  - skill score: {b.live_brier_skill_score:+.4f}")
    lines.append(f"- shadow+live n={b.shadow_or_live_n}")
    if b.shadow_or_live_brier_score is not None:
        lines.append(f"  - brier:       {b.shadow_or_live_brier_score:.4f}")
        lines.append(
            f"  - naive:       {b.shadow_or_live_naive_baseline:.4f}"
        )
        if b.shadow_or_live_brier_skill_score is not None:
            lines.append(
                f"  - skill score: {b.shadow_or_live_brier_skill_score:+.4f}"
            )
    return "\n".join(lines)


def _render_calibration_ascii(c: CalibrationResult) -> str:
    """ASCII reliability diagram — predicted on x, observed on y, n in
    each cell.

    Bins with n=0 print empty rows. Caller should remember:
    point estimates without CI are misleading on small bins."""
    lines: list[str] = []
    lines.append("| bin              | n   | predicted | observed | 95% CI         |")
    lines.append("|------------------|-----|-----------|----------|----------------|")
    for b in c.live:
        bin_label = f"[{b.bin_lo:.1f}, {b.bin_hi:.1f})"
        if b.n_trades == 0:
            lines.append(
                f"| {bin_label:<16} | 0   | -         | -        | -              |"
            )
            continue
        ci = (
            f"[{b.wilson_95_ci_lower:.2f}, {b.wilson_95_ci_upper:.2f}]"
            if b.wilson_95_ci_lower is not None
            else "-"
        )
        lines.append(
            f"| {bin_label:<16} | {b.n_trades:<3} | "
            f"{b.avg_predicted:.4f}    | "
            f"{b.avg_observed:.4f}   | {ci:<14} |"
        )
    return "\n".join(lines)


def _render_hit_rate(hr: HitRateResult) -> str:
    lines: list[str] = []
    lines.append("| edge_pp        | n   | win_rate | avg_pnl_cents | 95% CI         |")
    lines.append("|----------------|-----|----------|---------------|----------------|")
    for b in hr.live:
        lo, hi = b.edge_pp_lo, b.edge_pp_hi
        bin_label = f"[{lo:.1f}, {hi:.1f})"
        if b.n_trades == 0:
            lines.append(
                f"| {bin_label:<14} | 0   | -        | -             | -              |"
            )
            continue
        ci = (
            f"[{b.wilson_95_ci_lower:.2f}, {b.wilson_95_ci_upper:.2f}]"
            if b.wilson_95_ci_lower is not None
            else "-"
        )
        lines.append(
            f"| {bin_label:<14} | {b.n_trades:<3} | "
            f"{b.win_rate:.4f}   | "
            f"{b.avg_realized_pnl_cents:+10.1f}    | {ci:<14} |"
        )
    return "\n".join(lines)


def _render_drawdown(dd: DrawdownResult) -> str:
    if not dd.curve:
        return "no realized events — drawdown undefined"
    lines: list[str] = []
    lines.append(f"- peak:          {dd.peak_cents:+}¢")
    lines.append(f"- trough:        {dd.trough_cents:+}¢")
    lines.append(f"- max drawdown:  {dd.max_drawdown_cents}¢")
    if dd.max_drawdown_pct_of_peak is not None:
        lines.append(
            f"- as % of peak:  {dd.max_drawdown_pct_of_peak * 100:.2f}%"
        )
    else:
        # Peak was non-positive — pct undefined. Surface the reason
        # rather than just "N/A" so a reader doesn't have to read
        # the metric docstring to understand what they're seeing.
        lines.append(
            f"- as % of peak:  undefined (peak was {dd.peak_cents:+}¢ — "
            f"net realized P&L was non-positive throughout the run, so "
            f"there is no positive peak to express the drawdown "
            f"against; max drawdown of {dd.max_drawdown_cents}¢ is "
            f"the absolute figure)"
        )
    lines.append(f"- curve points:  {len(dd.curve)}")
    return "\n".join(lines)
