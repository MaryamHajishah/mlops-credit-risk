---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Change main only through squash-merged pull requests

## Context and Problem Statement

The first commits were pushed directly to `main`, so nothing had to pass before they landed. Each push to `main` can also publish an image. How does a change reach `main`?

## Considered Options

* Squash-merged pull requests with `test`, `train` and `image` required
* Direct pushes to `main`

## Decision Outcome

Chosen option: "Squash-merged pull requests with `test`, `train` and `image` required", because every change is then checked before it lands, and `main` gets one commit per change.

### Consequences

* Good, because the ruleset has no bypass, so the rule also holds for the owner.
* Good, because `main` cannot be deleted or force pushed, and its history is linear.
* Bad, because a small documentation change also waits for all three jobs.
* Neutral, because the ruleset requires no approving review.

### Confirmation

The `protect-main` ruleset: `gh api repos/MaryamHajishah/mlops-credit-risk/rulesets/29233313` shows the squash-only merge method and the three required checks.
