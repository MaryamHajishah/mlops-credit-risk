---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Leave authentication and rate limits to a gateway, and say so

## Context and Problem Statement

The API answers everyone who can reach its port. It has no authentication, no rate limit and no TLS, and `/metrics`, `/docs` and `/openapi.json` are on the same port as `/predict`. The [assessment against the OWASP API Security Top 10](../api-security.md) finds that five of the ten risks depend on this. What does the service do itself, and what does it leave to something in front of it?

## Considered Options

* Leave authentication and rate limits to a gateway, and say clearly that the service has none
* An API key checked by the service
* Both

## Decision Outcome

Chosen option: "Leave authentication and rate limits to a gateway, and say clearly that the service has none", because this is a worked example without users, and a home-made key check would look like protection it does not give. OWASP also advises to use standards for authentication, and to use API keys only to identify client programs, not users.

| The service does | A gateway has to do |
|---|---|
| refuses unknown fields, unknown categories and numbers out of range | authentication, and who may call what |
| refuses a request body over 16 KiB | rate limits and a time limit for slow clients |
| never repeats a submitted value in an error | TLS |
| writes a new prediction log that only its owner can read | expose `/predict` only, and keep `/metrics`, `/docs` and `/openapi.json` inside |
| loads only skops files with allowed types | an access log that says who asked |

The Kubernetes Service is of type `ClusterIP`, so nothing outside the cluster reaches the API until someone adds a gateway. Everything inside the cluster does.

### Consequences

* Good, because nobody can mistake a demonstration for access control.
* Good, because a lender can use its own identity provider without changing this code.
* Bad, because the service is open to everyone who can reach it. Without a gateway it must not be exposed.
* Bad, because this repository contains no gateway, so the right-hand column is untested here.
* Neutral, because the decision has to be made again before the service gets a user.

### Confirmation

[test_serve.py](../../tests/test_serve.py) checks the left-hand column, and `make smoke` checks from outside that invalid and oversized requests are refused. Nothing checks the right-hand column.
