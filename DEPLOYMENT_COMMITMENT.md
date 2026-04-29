# Phase 5 Deployment Commitment — Kalshi Bot v2

Deployment authorized: $150 first tranche to Kalshi production account.
Strategy: EnsembleStrategy with locked parameters base_sigma_f = 1.8242, k = 0.0.
Watchlist: KXHIGHNY contracts only, daily rotation per RUNBOOK.
Live threshold: max(2× fee, 5pp) — never modified during this trial.
Shadow threshold: max(1.2× fee, 2pp) — logged for analysis, not traded.

This deployment is a continued validation leg, not a confidence statement.
The pre-deployment market-baseline analysis (N=3) was inconclusive and
weakly negative. The N=3 sample is too small to justify deployment based
on edge evidence alone; this deployment is justified only by the
operational-validation rationale (real fills, real fee charges, real
slippage data) plus the binding halt criteria below.

The four halt criteria are binding and not subject to renegotiation
during the trial period.

## HALT CRITERION 1 — Capital floor

If the account balance drops below $80 at any point, trading stops
immediately. The bot is configured to halt placement of new orders;
existing positions held to settlement. No additional deposits during
trial. No "let me give it one more trade."

Operator's commitment: I'm committing to stop placing new trades immediately
if the account balance drops below $80. I would not add money, override
the bot, or convince myself to take "just one more trade" to try to
recover losses.

## HALT CRITERION 2 — Edge evidence

After 30 calendar days of live operation, run the market-baseline
analysis on accumulated live data. If the Brier skill score (model
vs market mid-price) is not statistically distinguishable from zero
(90% CI includes zero), trading stops and the strategy is
re-evaluated from scratch. "Re-evaluated from scratch" means
returning to design discussion, not "extend by another month" or
"adjust parameters and continue."

Operator's commitment: I'm committing to reviewing the live data after
30 calendar days and stopping if the model has not clearly shown skill
over the market mid-price. I would not extend the trial, tweak the
parameters, or keep trading just because the sample feels unlucky or
incomplete.

## HALT CRITERION 3 — No threshold loosening

The live threshold of max(2× fee, 5pp) is fixed for the duration of
the trial. Lowering it in response to losses or low trade volume is
not permitted. Halting and waiting is acceptable; making the
strategy more aggressive is not.

Operator's commitment: I'm committing to keeping the live trade threshold
fixed at `max(2× fee, 5pp)` for the whole trial. I would not lower the
threshold because there are too few trades, because I'm bored, or because
I want the bot to "make something happen."

## HALT CRITERION 4 — No additional capital

The $150 first tranche is the entire risk budget for the trial
period. Adding more capital to "give the strategy room to recover"
or because "the next trade will be the winner" is not permitted.

Operator's commitment: I'm committing that the $150 first tranche is
the full risk budget for the trial. I would not deposit more money
into the Kalshi account during the trial, even if I see a position that
looks like a winner or feel tempted to give the strategy more room to
recover.

## Trial period termination

The trial period ends when one of:
- 30 days have passed and edge evidence is positive (BSS lower CI > 0)
  → discuss scaling capital
- 30 days have passed and edge evidence is inconclusive
  → halt per Criterion 2
- Capital floor breached
  → halt per Criterion 1
- Operational issue surfaces requiring strategy revision
  → halt for investigation, resume only after issue resolved and
    document updated

## Signatures

Document established: 2026-04-28
- Alex (operator): commits to all four criteria as binding, having read
  and articulated each in own words. Date: 2026-04-28
- Claude (assistant): commits to enforcing the criteria via prompts and
  refusing to write code that violates them. Date: 2026-04-28

This document is binding on both parties. Either party may invoke a halt
criterion; the operator may pause trading for any reason at any time
without invoking a criterion.
