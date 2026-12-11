# GrowthShape Plan and Tracker

> **Historical document.** This file records the MVP decisions and early review
> cycles that produced v0.1. It is **not** the live status board. Ticket history
> lives in [TICKETS.md](TICKETS.md) (T-01…T-28 all done). Public behavior and
> methodology are documented in the [README](../../README.md) and
> [docs/glossary.md](../glossary.md).

## Current status (post-ticket backlog)

- Package identity: `growthshape` on GitHub (`mbagalman/growthshape`).
- Feature surface for the alpha: four-way model competition (exponential /
  linear / logistic / power-law diagnostic), AICc default with BIC option,
  structured indeterminate reasons, bootstrap weight/K intervals, smoothing
  escape hatch, optional plot helper.
- Immediate release work: publish to PyPI via the existing Trusted Publishing
  workflow (`.github/workflows/release.yml`), triggered by a GitHub Release.

### Suggested post-0.2 backlog

- CLI for CSV-driven workflows.
- Richer sigmoidal families (Gompertz, Richards).
- Domain priors or hard bounds on carrying capacity `K`.
- Further calibration of seasonal/step detectors on real panels.
- Coverage and typecheck jobs in CI; community files (`CONTRIBUTING`,
  `SECURITY`, `CITATION.cff`).

### Done in 0.2.0

- `irregular="tolerate"` soft-monotone path (no cumulative-max), regime and
  seasonality routing, tighter fragility under tolerate mode.

## Project Goal (original MVP framing)

Build a public Python library that compares growth shapes for a positive,
increasing time series and returns approximate model-evidence probabilities
with supporting diagnostics — preferring `indeterminate` over false certainty.

## Frozen MVP Decisions

- Library-first release. No CLI in v1.
- Logistic is the only S-curve proxy mapped to a verdict in v1; power-law is
  diagnostic-only (`indeterminate` when it wins).
- Headline probability is a posterior model weight approximation from AICc
  (default; BIC available) under a shared log-scale observation model.
- Prefer `indeterminate` when evidence is weak or logistic parameters are
  poorly identified.
- v1 input contract is intentionally narrow: univariate, finite, positive,
  nondecreasing data with strictly increasing time (optional smoothing).

## Milestone Checklist

- [x] Create Python package scaffold with `src/` layout
- [x] Implement `fit_exponential`, `fit_logistic`, and `analyze_growth`
- [x] Add dataclass result types for fits, diagnostics, and full analysis output
- [x] Add validation for the v1 data contract
- [x] Add supporting diagnostics and indeterminate-state logic
- [x] Add tests for model recovery, classification, ambiguity, and validation
- [x] Add README, example script, license, and CI workflow
- [x] Publish repository to GitHub
- [x] Add package release workflow and first tagged release
- [ ] First successful PyPI publish

## Open Questions and Risks

- AICc/BIC-derived posterior weights are useful and lightweight, but they are
  still an approximation to full Bayesian model evidence.
- Logistic identifiability remains weak in very early-stage data even when the
  optimizer converges numerically.
- Real-world series with noise, seasonality, step changes, or short pullbacks
  remain only partially in scope (`allow_smoothing=True` is a limited escape).
- The API intentionally avoids domain-specific priors; that may matter for
  practical forecasting use cases.

## Decision Log (abridged)

- 2026-03-21: Library-first MVP; model evidence under explicit assumptions;
  narrow positive/nondecreasing input contract.
- Later tickets: linear and power-law candidates; AICc default; signal-
  agreement and fragile-verdict gates; smoothing; plot helper; rename from
  Verge to GrowthShape.
- See [TICKETS.md](TICKETS.md) for the full per-ticket audit trail.
