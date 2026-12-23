---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Keep protected attributes out and audit only groups the data can recover

Supersedes [record 0006](0006-exclude-and-audit-protected-attributes.md).

## Context and Problem Statement

Record 0006 keeps personal status, age and foreign-worker status out of the model and audits the decisions by group. Its audit by sex was not valid. Personal status has four codes, and code 2 means "female: non-single or male: single". It covers 310 of the 1,000 applicants, so sex cannot be recovered from the data. Which groups does the audit report?

## Considered Options

* The groups that the data records: age, foreign worker, and personal status by its four codes
* Age and foreign worker only
* Groups by sex, estimated from the codes

## Decision Outcome

Chosen option: "The groups that the data records", because it hides nothing that the data can show and claims nothing that it cannot.

* The three protected attributes stay out of the model, as in record 0006.
* The audit groups are age (under 26, 26 and over), foreign worker, and personal status by its four codes, with the labels of the code table.
* No figure for men or for women is derived, from any code or combination of codes.
* Every group is shown with its size. A group under 50 rows is marked as too small to judge.

### Consequences

* Good, because every group in the audit is one that the data records.
* Good, because the configuration, the training features and the API still refuse the three attributes.
* Bad, because the project cannot say how its decisions differ by sex. That is a limit of the data and no analysis can remove it.
* Bad, because the foreign-worker group has 37 rows, too few to judge.
* Bad, because proxies remain, and the approval gap by age is reported without a policy on what gap is acceptable.

### Confirmation

`test_the_audit_has_no_sex_group` and `test_a_small_group_is_marked` in [test_evaluate.py](../../tests/test_evaluate.py). The tests that record 0006 names still check that the attributes stay out of the model.
