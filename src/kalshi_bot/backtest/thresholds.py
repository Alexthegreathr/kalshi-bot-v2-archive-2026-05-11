"""Live/shadow/rejected classification of BUY intents.

The harness applies BOTH threshold sets to every BUY intent the
strategy returns and tags it with one of three categories:

  - ``"live"``         passes ``live_threshold``        — real-money P&L
  - ``"shadow_only"``  passes ``shadow_threshold`` only — shadow P&L
  - ``"rejected"``     passes neither                   — recorded only

Strategies do NOT see thresholds. The strategy returns its full set of
intents and the harness applies this classifier. Coherence between the
two threshold sets (shadow ≤ live on every dimension) is enforced at
config load, so any "live" intent automatically also passes shadow.

## Why sells bypass threshold classification

Thresholds are a safety net for **new exposure**, which is what buys
represent. Sells are **position management** — the strategy is
responsible for deciding whether selling is a good idea given its
view of the contract. The harness validates only structural
correctness on sells (matching position must exist, fill quantity
cannot exceed position size, limit price must be in [1, 99]) and
does NOT apply edge-vs-fee threshold logic to closes.

A sell intent on a position the strategy doesn't hold is rejected by
the harness's intent router — never reaching ``classify_intent`` — and
recorded with ``rejection_reason="no_position_to_close"`` (per Q7 in
PHASE_3A_BRIEF.md). Calling ``classify_intent`` directly with a sell
raises ``ValueError`` to make the routing contract loud: see the
guard at the top of ``classify_intent``.

## Edge computation

``edge_pp`` (percentage points) measures expected value per contract
relative to the limit price:

  - YES intent at ``limit_price``:
        edge_pp = model_probability * 100 − limit_price_cents
  - NO intent at ``limit_price``:
        edge_pp = (100 − model_probability * 100) − limit_price_cents
        (i.e. NO probability is 1 − model_probability)

A negative ``edge_pp`` means the strategy is paying ABOVE fair value —
never passes a non-trivial threshold.

``edge_multiple_of_fees`` = expected_gain_cents / fee_cents, where
``expected_gain_cents = edge_pp × size_contracts`` (1 pp on 1 contract
= 1 cent of expected value). When ``fee_cents == 0`` and edge_pp > 0
the multiple is reported as ``math.inf``; when both are zero, 0.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from kalshi_bot.backtest.config import ThresholdSet
from kalshi_bot.fees import SeriesFeeConfig, fee_for_fill
from kalshi_bot.strategy import TradeIntent


Category = Literal["live", "shadow_only", "rejected"]


@dataclass(frozen=True)
class ClassificationResult:
    """Outcome of classifying one TradeIntent.

    Always populated, even for rejected intents — the result.json from
    a backtest captures every classification so we can analyse what
    the strategy almost-but-not-quite did.
    """

    category: Category
    edge_pp: float
    edge_multiple_of_fees: float
    fee_cents: int
    live_passed: bool
    shadow_passed: bool
    rejection_reasons: tuple[str, ...]


def classify_intent(
    intent: TradeIntent,
    *,
    fee_cfg: SeriesFeeConfig,
    live_threshold: ThresholdSet,
    shadow_threshold: ThresholdSet,
) -> ClassificationResult:
    """Classify one BUY intent against both threshold sets.

    Sells are NOT classified here — they bypass thresholds and instead
    require a position to close. The harness's intent router checks
    ``intent.direction`` and only calls ``classify_intent`` for buys.
    Calling this with a sell raises ``ValueError`` to make the routing
    contract loud.

    Computes edge, fee, edge-multiple-of-fees, then applies both
    thresholds. Coherence check on the threshold sets (shadow ≤ live
    on every dimension) is the caller's responsibility — usually
    enforced at config load by ``BacktestConfig.__post_init__``.
    """
    if intent.direction != "buy":
        raise ValueError(
            f"classify_intent only handles direction='buy'; got "
            f"{intent.direction!r}. Sells are routed differently — see "
            f"the harness intent router."
        )
    edge_pp = _edge_pp(intent)
    fee_cents = fee_for_fill(
        fee_cfg,
        price_cents=intent.limit_price_cents,
        contracts=intent.size_contracts,
        is_maker=True,  # pessimistic fill model: every fill is a maker fill
    )
    expected_gain_cents = edge_pp * intent.size_contracts
    if fee_cents == 0:
        if edge_pp > 0:
            multiple = math.inf
        else:
            multiple = 0.0
    else:
        multiple = expected_gain_cents / fee_cents

    live_passed = _passes(intent, edge_pp, multiple, live_threshold)
    shadow_passed = _passes(intent, edge_pp, multiple, shadow_threshold)

    if live_passed:
        category: Category = "live"
        reasons: tuple[str, ...] = ()
    elif shadow_passed:
        category = "shadow_only"
        reasons = _collect_reasons(intent, edge_pp, multiple, live_threshold)
    else:
        category = "rejected"
        # Rejection reasons recorded against the LOOSER (shadow) threshold,
        # so the operator can see exactly what would have made it pass
        # even shadow.
        reasons = _collect_reasons(intent, edge_pp, multiple, shadow_threshold)

    return ClassificationResult(
        category=category,
        edge_pp=edge_pp,
        edge_multiple_of_fees=multiple,
        fee_cents=fee_cents,
        live_passed=live_passed,
        shadow_passed=shadow_passed,
        rejection_reasons=reasons,
    )


def _edge_pp(intent: TradeIntent) -> float:
    """Edge in percentage points, side-aware.

    YES intent: long YES → expected value = model_probability per contract.
    NO intent:  long NO  → expected value = (1 − model_probability) per contract.
    """
    if intent.side == "yes":
        prob_pp = intent.model_probability * 100.0
    else:
        prob_pp = (1.0 - intent.model_probability) * 100.0
    return prob_pp - intent.limit_price_cents


def _passes(
    intent: TradeIntent,
    edge_pp: float,
    multiple: float,
    threshold: ThresholdSet,
) -> bool:
    if edge_pp < threshold.min_edge_pp:
        return False
    if multiple < threshold.min_edge_multiple_of_fees:
        return False
    if intent.limit_price_cents < threshold.price_min_cents:
        return False
    if intent.limit_price_cents > threshold.price_max_cents:
        return False
    return True


def _collect_reasons(
    intent: TradeIntent,
    edge_pp: float,
    multiple: float,
    threshold: ThresholdSet,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if edge_pp < threshold.min_edge_pp:
        reasons.append(
            f"edge_pp={edge_pp:.2f} < min_edge_pp={threshold.min_edge_pp}"
        )
    if multiple < threshold.min_edge_multiple_of_fees:
        if math.isinf(multiple):
            mult_str = "inf"
        else:
            mult_str = f"{multiple:.3f}"
        reasons.append(
            f"edge_multiple_of_fees={mult_str} < "
            f"min_edge_multiple_of_fees={threshold.min_edge_multiple_of_fees}"
        )
    if intent.limit_price_cents < threshold.price_min_cents:
        reasons.append(
            f"limit_price_cents={intent.limit_price_cents} < "
            f"price_min_cents={threshold.price_min_cents}"
        )
    if intent.limit_price_cents > threshold.price_max_cents:
        reasons.append(
            f"limit_price_cents={intent.limit_price_cents} > "
            f"price_max_cents={threshold.price_max_cents}"
        )
    return tuple(reasons)
