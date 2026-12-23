---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Compute drift with PSI in NumPy

Recorded after the fact: the decision was made in commit `70ddd7f`.

## Context and Problem Statement

The service must notice when applicants or scores no longer look like the training data. The Population Stability Index (PSI) is the usual measure in credit scoring. Is it computed here or taken from a library?

## Considered Options

* PSI in a few lines of NumPy
* Evidently

## Decision Outcome

Chosen option: "PSI in a few lines of NumPy", because one formula is enough here, and it adds nothing to the image.

### Consequences

* Good, because the same function feeds the live gauge on `/metrics` and the drift report.
* Good, because the reference shares are stored inside the model, so they always match it.
* Bad, because the bins, the floor for empty bins and the limits (0.10 and 0.25) are maintained here.
* Neutral, because PSI sees inputs and scores only. A change in their relation to default goes unseen without repayment outcomes.

### Confirmation

[test_monitor.py](../../tests/test_monitor.py) checks PSI against a hand calculation, a shift, an unseen category and the exit code of the report.
