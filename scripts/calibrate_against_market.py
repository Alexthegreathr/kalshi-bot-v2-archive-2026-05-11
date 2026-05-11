"""Phase 3d market-price-baseline analysis CLI.

Companion to ``scripts/calibrate_ensemble.py``. The climate-baseline
tool answered "does the model beat predicting the climate base
rate?" — a synthetic-universe question. This tool answers "does the
model beat the Kalshi market price?" — the question that actually
determines whether the strategy has edge for trading.

Output: a per-row CSV (one line per scored ``(date, ticker)``) plus
a Markdown summary. The summary inlines the CSV table so a human
can read every data point — at the sample sizes available in
Phase 3d (a handful of settled days), every row matters.

We deliberately do not bootstrap CIs and do not classify the result
into deployment outcomes. The aggregate Brier numbers are the
descriptive output; interpretation is manual.

Usage::

    .venv/bin/python -m scripts.calibrate_against_market \\
        --calibration-config data/calibration/.../calibration_config.yaml \\
        --forecasts data/forecasts_prod.db \\
        --events data/events_prod.db \\
        --settlements data/settlements_prod.db \\
        --output-root data/calibration

Reads ``base_sigma_f`` and ``k`` from the calibration config so the
locked parameters from the climate-baseline run drive the model
predictions here.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from kalshi_bot.calibration.market_baseline import (
    ExcludedRow,
    MarketBaselineResult,
    PerRowResult,
    compute_market_baseline,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3d market-price-baseline analysis"
    )
    parser.add_argument(
        "--calibration-config", type=Path, required=True,
        help="Path to calibration_config.yaml from climate-baseline run",
    )
    parser.add_argument(
        "--forecasts", type=Path, required=True,
        help="Path to forecasts_prod.db",
    )
    parser.add_argument(
        "--events", type=Path, required=True,
        help="Path to events_prod.db",
    )
    parser.add_argument(
        "--settlements", type=Path, required=True,
        help="Path to settlements_prod.db",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("data/calibration"),
        help="Root directory for the timestamped run dir",
    )
    parser.add_argument(
        "--series", type=str, default="KXHIGHNY",
        help="Settlement series to analyse (default KXHIGHNY)",
    )
    parser.add_argument(
        "--eval-hour", type=int, default=13,
        help="Evaluation hour in NY local time (default 13 = 1 PM ET)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = yaml.safe_load(args.calibration_config.read_text())
    base_sigma_f = float(config["base_sigma_f"])
    k = float(config["k"])
    print(
        f"[market_baseline] using base_sigma_f={base_sigma_f:.4f}, k={k}"
    )
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output_dir = args.output_root / f"market_baseline_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = compute_market_baseline(
        base_sigma_f=base_sigma_f,
        k=k,
        forecasts_db=args.forecasts,
        events_db=args.events,
        settlements_db=args.settlements,
        series=args.series,
        eval_hour_ny=args.eval_hour,
    )
    print(
        f"[market_baseline] scored {result.n_rows} rows; "
        f"excluded {result.n_excluded}"
    )
    if result.n_rows == 0:
        print(
            "[market_baseline] WARNING: zero scorable rows — check "
            "forecast/event coverage and settlement availability",
            file=sys.stderr,
        )

    csv_text = _render_csv(result)
    (output_dir / "rows.csv").write_text(csv_text)
    summary_md = _render_summary(
        result=result,
        base_sigma_f=base_sigma_f,
        k=k,
        run_timestamp_iso=timestamp,
        eval_hour=args.eval_hour,
        calibration_config_path=args.calibration_config,
    )
    (output_dir / "summary.md").write_text(summary_md)
    print(f"[market_baseline] wrote artefacts to {output_dir}")

    if result.n_rows > 0:
        print(
            f"[market_baseline] Brier(model)={result.brier_model:.4f}  "
            f"Brier(market)={result.brier_market:.4f}  "
            f"BSS(model vs market)={result.bss_model_vs_market:+.4f}"
        )
    return 0


# ===== rendering =====


def _render_csv(result: MarketBaselineResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "date", "ticker", "contract_lo", "contract_hi",
        "model_p", "market_mid", "settlement",
        "model_brier", "market_brier", "model_minus_market",
    ])
    for r in result.rows:
        writer.writerow([
            r.target_date.isoformat(),
            r.ticker,
            "" if r.contract_lo is None else r.contract_lo,
            "" if r.contract_hi is None else r.contract_hi,
            f"{r.model_p:.6f}",
            f"{r.market_mid:.6f}",
            r.settlement,
            f"{r.model_brier:.6f}",
            f"{r.market_brier:.6f}",
            f"{r.model_minus_market:+.6f}",
        ])
    return buf.getvalue()


def _render_summary(
    *,
    result: MarketBaselineResult,
    base_sigma_f: float,
    k: float,
    run_timestamp_iso: str,
    eval_hour: int,
    calibration_config_path: Path,
) -> str:
    rows = result.rows
    table_lines = []
    if rows:
        table_lines.append(
            "| date | ticker | strike | model_p | market_mid | settle | "
            "model_brier | market_brier | Δ (m-m) |"
        )
        table_lines.append(
            "|---|---|---|---|---|---|---|---|---|"
        )
        for r in rows:
            strike = _format_strike(r)
            table_lines.append(
                f"| {r.target_date.isoformat()} | `{r.ticker}` | {strike} | "
                f"{r.model_p:.4f} | {r.market_mid:.4f} | {r.settlement} | "
                f"{r.model_brier:.4f} | {r.market_brier:.4f} | "
                f"{r.model_minus_market:+.4f} |"
            )
    else:
        table_lines.append("(no scorable rows)")

    excluded_lines = []
    if result.excluded:
        for ex in result.excluded:
            excluded_lines.append(
                f"- {ex.target_date.isoformat()} `{ex.ticker}` — {ex.reason}"
            )
    else:
        excluded_lines.append("(none)")

    direction_summary = _direction_summary(rows)
    if rows:
        headline = (
            f"- Brier (model): **{result.brier_model:.4f}**\n"
            f"- Brier (market): **{result.brier_market:.4f}**\n"
            f"- BSS (model vs market): **{result.bss_model_vs_market:+.4f}**"
        )
    else:
        headline = (
            "- Brier (model): n/a\n"
            "- Brier (market): n/a\n"
            "- BSS (model vs market): n/a"
        )
    sample_warning = (
        f"\n## Sample size and limitation\n\n"
        f"This analysis scored {result.n_rows} (date, ticker) row(s). "
        f"At this N, a single row's outcome materially shifts the "
        f"aggregate Brier numbers, and bootstrap confidence intervals "
        f"would be false rigour. The result is descriptive — read the "
        f"full per-row table above. Interpretation and any deployment "
        f"decision is a manual call.\n"
    )
    return f"""# Phase 3d market-price-baseline analysis

Run timestamp: `{run_timestamp_iso}`

## Parameters

- Calibration config: `{calibration_config_path}`
- `base_sigma_f` = {base_sigma_f:.4f}
- `k` = {k}
- Evaluation moment: {eval_hour:02d}:00 ET on each contract's settlement date

## Headline numbers

{headline}

These are descriptive aggregates over the rows below — not predictions
about live performance, not deployment recommendations.
{sample_warning}
## Per-row data

{chr(10).join(table_lines)}

Strike column: `T-{{n}}` is "≥ n°F"; `B-{{lo}}-{{hi}}` is the inclusive
range `[lo, hi]`. Settlement: 1 = YES, 0 = NO.

## Excluded rows

{chr(10).join(excluded_lines)}

## Qualitative direction summary

{direction_summary}

## What this analysis does NOT measure

- Edge after fees, slippage, or fill timing risk.
- Behaviour under the strategy's hard 14:00 ET cutoff.
- Calibration drift over time — the available rows are concentrated
  on a small set of settled dates.
- Whether the model would have actually traded any of these rows
  (the harness's threshold filtering, position management, and
  bankroll constraints all live downstream of this analysis).

The market-price baseline is the right comparison surface for
"does this model beat market prices on settled days?" but not for
"does this strategy make money live?". The latter requires an
actual deployment with real fills — a decision left to the operator.
"""


def _format_strike(r: PerRowResult) -> str:
    if r.contract_lo is None and r.contract_hi is None:
        return "?"
    if r.contract_lo is None:
        # threshold: contract_hi holds threshold_f
        return f"≥ {r.contract_hi}°F"
    return f"[{r.contract_lo}, {r.contract_hi}]°F"


def _direction_summary(rows: tuple[PerRowResult, ...]) -> str:
    if not rows:
        return "(no rows)"
    model_higher = [r for r in rows if r.model_p > r.market_mid]
    market_higher = [r for r in rows if r.model_p < r.market_mid]
    tied = [r for r in rows if r.model_p == r.market_mid]
    model_right = sum(
        1 for r in model_higher if r.model_brier < r.market_brier
    )
    market_right = sum(
        1 for r in market_higher if r.market_brier < r.model_brier
    )
    return (
        f"- Model probability > market mid on **{len(model_higher)}** "
        f"row(s); model was closer to settlement on "
        f"**{model_right}** of those.\n"
        f"- Market mid > model probability on **{len(market_higher)}** "
        f"row(s); market was closer to settlement on "
        f"**{market_right}** of those.\n"
        f"- Equal on **{len(tied)}** row(s)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
