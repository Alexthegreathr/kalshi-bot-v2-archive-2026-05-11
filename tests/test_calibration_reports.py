"""Tests for kalshi_bot.calibration.reports.

The report writers turn a fitting + evaluation + verdict bundle into
the four output artefacts:

  - ``calibration_config.yaml`` — the runtime contract for
    ``EnsembleStrategy``. Must contain ``base_sigma_f`` and ``k`` as
    numeric values.
  - ``training_summary.md`` — fitting context: split sizes,
    excluded dates, base_σ, sweep curve, sharpness on training,
    the synthetic-universe assumption.
  - ``test_summary.md`` — held-out evaluation: Brier, BSS with CI,
    reliability table, sharpness, sample-size acknowledgment, and
    the post-deployment validation note from the Q&A round.
  - ``verdict.md`` (Markdown + JSON) — outcome classification,
    recommended action, diagnostic notes.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
import yaml

from kalshi_bot.calibration.evaluate import (
    BinReliability,
    CI,
    ClimateBaseline,
    EvaluationResult,
)
from kalshi_bot.calibration.fit import SweepResult
from kalshi_bot.calibration.loader import (
    CalibrationDataset,
    DayData,
    ExclusionRecord,
)
from kalshi_bot.calibration.reports import (
    CalibrationArtefacts,
    write_reports,
)
from kalshi_bot.calibration.verdict import classify_verdict


def _bin(*, lo: float, hi: float, count: int = 100) -> BinReliability:
    return BinReliability(
        lo=lo, hi=hi, count=count, observed_yes=int(count * (lo + hi) / 2),
        mean_predicted=(lo + hi) / 2,
        observed_yes_rate=(lo + hi) / 2,
        lower_ci=max(0.0, (lo + hi) / 2 - 0.05),
        upper_ci=min(1.0, (lo + hi) / 2 + 0.05),
    )


def _stub_evaluation() -> EvaluationResult:
    bins = tuple(
        _bin(lo=i / 10, hi=(i + 1) / 10) for i in range(10)
    )
    return EvaluationResult(
        brier_score=0.18,
        baseline_brier_score=0.21,
        bss_ci=CI(estimate=0.10, lower=0.02, upper=0.18),
        bss_ci_by_day=CI(estimate=0.10, lower=0.01, upper=0.20),
        sharpness_passes=True,
        sharpness_far_fraction=0.32,
        reliability_threshold=bins,
        reliability_range=bins,
        sharpness_histogram_threshold=tuple(range(20)),
        sharpness_histogram_range=tuple(range(20)),
        n_predictions=1140,
        n_days=19,
    )


def _stub_dataset() -> CalibrationDataset:
    days_train = tuple(
        DayData(
            target_date=date(2026, 1, 28 + i % 28),
            members={
                "best_match_gfs": 50.0 + i,
                "ecmwf_ifs025": 50.0 + i,
                "icon_seamless": 50.0 + i,
                "gem_seamless": 50.0 + i,
            },
            observed_high_f=50 + i,
        )
        for i in range(3)
    )
    days_test = tuple(
        DayData(
            target_date=date(2026, 4, 8 + i),
            members={
                "best_match_gfs": 60.0 + i,
                "ecmwf_ifs025": 60.0 + i,
                "icon_seamless": 60.0 + i,
                "gem_seamless": 60.0 + i,
            },
            observed_high_f=60 + i,
        )
        for i in range(3)
    )
    excluded = (
        ExclusionRecord(
            target_date=date(2026, 3, 10),
            split="training",
            reason="null_observation",
        ),
    )
    return CalibrationDataset(
        training=days_train, test=days_test, excluded_dates=excluded,
    )


def _stub_artefacts() -> CalibrationArtefacts:
    eval_result = _stub_evaluation()
    sweep = SweepResult(
        base_sigma_f=2.5,
        per_k_brier={0.0: 0.20, 0.5: 0.18, 1.0: 0.17, 1.5: 0.18},
        best_k=1.0,
    )
    climate = ClimateBaseline(
        threshold_yes_rate=16.0 / 31.0,
        range_yes_rate=2.0 / 30.0,
        threshold_count=999,
        range_count=999,
    )
    return CalibrationArtefacts(
        dataset=_stub_dataset(),
        sweep=sweep,
        climate=climate,
        evaluation=eval_result,
        verdict=classify_verdict(eval_result),
        sigma_retry_applied=False,
        run_timestamp_iso="2026-04-29T01-00-00Z",
    )


class TestWriteReports:
    def test_creates_all_four_artefacts(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "ensemble_calibration_test"
        artefacts = _stub_artefacts()
        write_reports(artefacts=artefacts, output_dir=out_dir)
        for name in (
            "calibration_config.yaml",
            "training_summary.md",
            "test_summary.md",
            "verdict.md",
            "verdict.json",
        ):
            assert (out_dir / name).exists(), f"missing {name}"

    def test_calibration_config_is_yaml_with_base_sigma_and_k(
        self, tmp_path: Path,
    ) -> None:
        out_dir = tmp_path / "ensemble_calibration_test"
        artefacts = _stub_artefacts()
        write_reports(artefacts=artefacts, output_dir=out_dir)
        loaded = yaml.safe_load(
            (out_dir / "calibration_config.yaml").read_text()
        )
        assert isinstance(loaded, dict)
        assert loaded["base_sigma_f"] == pytest.approx(2.5)
        assert loaded["k"] == pytest.approx(1.0)

    def test_verdict_first_line_is_outcome_in_clear_language(
        self, tmp_path: Path,
    ) -> None:
        out_dir = tmp_path / "ensemble_calibration_test"
        artefacts = _stub_artefacts()
        write_reports(artefacts=artefacts, output_dir=out_dir)
        verdict_md = (out_dir / "verdict.md").read_text()
        first_meaningful_line = next(
            line for line in verdict_md.splitlines()
            if line.strip() and not line.startswith("#")
        )
        # Must contain the outcome name without burying.
        assert (
            "Outcome 1" in first_meaningful_line
            or "outcome_1" in first_meaningful_line
        )

    def test_training_summary_documents_synthetic_universe(
        self, tmp_path: Path,
    ) -> None:
        out_dir = tmp_path / "ensemble_calibration_test"
        artefacts = _stub_artefacts()
        write_reports(artefacts=artefacts, output_dir=out_dir)
        body = (out_dir / "training_summary.md").read_text()
        assert "synthetic" in body.lower()
        assert "±15" in body or "+/-15" in body or "15°F" in body

    def test_test_summary_includes_postdeployment_validation_note(
        self, tmp_path: Path,
    ) -> None:
        out_dir = tmp_path / "ensemble_calibration_test"
        artefacts = _stub_artefacts()
        write_reports(artefacts=artefacts, output_dir=out_dir)
        body = (out_dir / "test_summary.md").read_text()
        # The Q&A round Tradeoff 4 note must surface here.
        assert "live" in body.lower() and "validation" in body.lower()

    def test_verdict_json_is_machine_readable(
        self, tmp_path: Path,
    ) -> None:
        out_dir = tmp_path / "ensemble_calibration_test"
        artefacts = _stub_artefacts()
        write_reports(artefacts=artefacts, output_dir=out_dir)
        loaded = json.loads(
            (out_dir / "verdict.json").read_text()
        )
        assert "outcome" in loaded
        assert "recommended_action" in loaded
        assert "bss_estimate" in loaded
