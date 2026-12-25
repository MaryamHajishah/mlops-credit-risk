# Datasheet: South German Credit

This follows [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (Gebru et al.). Facts about the source come from its [UCI page](https://archive.ics.uci.edu/dataset/522/south+german+credit), code table and R script. Counts were computed from the file.

| | |
|---|---|
| File | https://archive.ics.uci.edu/static/public/522/south+german+credit.zip |
| SHA-256 of the file | `0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551`, checked at each download |
| SHA-256 of the parsed data | `a38ed3a14555988d3ed1182450ddafb884512805f19da88a8054b2955e5e9647`, checked at each training run |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Citation | South German Credit [Dataset]. (2019). UCI Machine Learning Repository. https://doi.org/10.24432/C5X89F |

## Motivation

The dataset was donated to UCI in 2019 to correct the Statlog copy of German Credit, which is widely used and has severe errors in its coding. This project uses it to show how a model is released ([record 0017](decisions/0017-use-the-south-german-credit-release.md)).

## Composition

- 1,000 credits with 20 attributes and an outcome: 700 good (the contract was complied with) and 300 bad.
- No missing values and no duplicate rows. "Unknown" shares a code with "none" in `savings` and `property`.
- No names or direct identifiers. The rows describe real people, so none is committed here or stored in a model.
- Personal status with sex, age, and foreign worker are protected. They are never an input of the model. All three are audited, and age is also used for a penalty in training.

**Bad credits are heavily oversampled.** The 30% base rate and the predicted probabilities do not describe real applicants. The threshold of 1/6 is right only for a population like this sample. For any other, the probabilities have to be corrected first.

**Sex cannot be recovered.** Code 2 of `personal_status_sex` covers non-single women and single men, 310 rows in all. The code table does not list widowed women. No figure for men or for women can be derived ([record 0018](decisions/0018-audit-only-groups-the-data-can-recover.md)).

### Codebook

[schema.py](../src/credit_risk/schema.py) has every column with its German name, codes and labels, and a test compares them with the [published code table](../tests/codetable.txt). The number of rows for each label is in the [longer codebook at v1.1.0](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.1.0/docs/datasheet.md#codebook).

No row has the purpose "education". It is still an accepted value, and such an applicant goes to review.

## Collection

The credits are from 1973 to 1975. The file is a stratified sample of actual credits, based on the same data at Open Data LMU (2010) and on other German sources.

## Preprocessing and labelling

By the maintainers:

- `installment_rate`, `present_residence`, `number_credits` and `people_liable` look like numbers but are discretised scores.
- `amount` went through a monotonic transformation of an unknown type.
- `people_liable` and `foreign_worker` have the opposite codes to the earlier copies, where they were wrong.

By this project, in [data.py](../src/credit_risk/data.py): codes become labels and German names become English ones. An unknown code stops the download. No row is removed, added or changed.

### What the correction changed

990 of the 1,000 rows match a Statlog row on duration, amount, age and class. Many of its labels were wrong. For example, "no checking" (389 rows) is really the best account status, and "real estate" (277) is really "unknown or no property". [All eleven](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.1.0/docs/datasheet.md#what-the-correction-changed).

## Uses

- Suitable for teaching and for testing a pipeline.
- Not suitable for real lending: the data is small, about 50 years old and from one country, and its base rate is artificial.
- Not suitable for any claim about how decisions differ by sex.
- The costs (5 and 1) come with the dataset. They are not a lender's measured costs.

## Distribution

`make data` downloads the dataset from UCI. It is not in this repository. It and the code table are CC BY 4.0, not MIT.

## Maintenance

UCI last updated the record on 29 November 2019. If the file changes, the download stops on the wrong hash. A person then reads the new file, updates the hashes and the codebook, and records the decision.

## What is not known

- The bad rate among the bank's real applicants, and how the good and bad credits were drawn.
- The original credit amounts, and the sex of an applicant.
- Which Statlog rows the 10 unmatched rows correspond to.
- Whether the applicants agreed to this use of their data. The sources do not say.
