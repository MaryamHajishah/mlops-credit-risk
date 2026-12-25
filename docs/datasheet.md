# Datasheet: South German Credit

This follows the sections of [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (Gebru et al.). It describes the data as this project uses it. Facts about the source come from its [UCI page](https://archive.ics.uci.edu/dataset/522/south+german+credit), code table and R script. Counts were computed from the file.

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset 522 |
| File | https://archive.ics.uci.edu/static/public/522/south+german+credit.zip |
| SHA-256 of the file | `0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551`, checked by [data.py](../src/credit_risk/data.py) at each download |
| SHA-256 of the parsed data | `a38ed3a14555988d3ed1182450ddafb884512805f19da88a8054b2955e5e9647`, checked at each training run from [params.yaml](../params.yaml) |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Citation | South German Credit [Dataset]. (2019). UCI Machine Learning Repository. https://doi.org/10.24432/C5X89F |

## Motivation

The dataset was donated to UCI in November 2019 to correct the Statlog copy of German Credit, which is widely used and has severe errors in its coding information. This project uses it to show how a credit model is trained, gated, served and monitored ([record 0017](decisions/0017-use-the-south-german-credit-release.md)).

## Composition

- 1,000 rows. Each row is one credit, with 20 attributes and an outcome.
- 700 good and 300 bad credits. Good means that the contract was complied with.
- No missing values and no duplicate rows. "Unknown" is a published label of `savings` and `property`, where it shares a code with "none".
- No names or direct identifiers. The rows describe real people, so no row is committed to this repository or stored in a model.
- Three attributes are protected: personal status with sex, age, and foreign worker. They are never an input of the model. All three are used for the audit, and age also for a penalty in training ([record 0021](decisions/0021-train-for-equal-opportunity-by-age.md)).

**Bad credits are heavily oversampled.** The 30% base rate is a property of the sample and does not describe real applicants. Neither do the predicted probabilities, which are fitted to that rate. The decision threshold of 1/6 is right only for a population like this sample. For any other, the probabilities have to be corrected for its base rate first.

**Sex cannot be recovered.** Code 2 of `personal_status_sex` covers non-single women and single men, 310 rows in all. The code table does not list widowed women in any category. No figure for men or for women can be derived ([record 0018](decisions/0018-audit-only-groups-the-data-can-recover.md)).

### Codebook

Labels are those of the published code table, tidied in spacing: `x` replaces the dots, and "or" replaces a slash between spaces. The number of rows is in brackets.

| Column | Name in the file | Meaning | Codes and labels |
|---|---|---|---|
| `status` | `laufkont` | checking account at the bank | 1: no checking account (274)<br>2: < 0 DM (269)<br>3: 0 <= x < 200 DM (63)<br>4: >= 200 DM or salary for at least 1 year (394) |
| `duration` | `laufzeit` | months | number, 4 to 72 |
| `credit_history` | `moral` | compliance with earlier or concurrent credit contracts | 0: delay in paying off in the past (40)<br>1: critical account/other credits elsewhere (49)<br>2: no credits taken/all credits paid back duly (530)<br>3: existing credits paid back duly till now (88)<br>4: all credits at this bank paid back duly (293) |
| `purpose` | `verw` | what the credit is for | 0: others (234)<br>1: car (new) (103)<br>2: car (used) (181)<br>3: furniture/equipment (280)<br>4: radio/television (12)<br>5: domestic appliances (22)<br>6: repairs (50)<br>7: education (0)<br>8: vacation (9)<br>9: retraining (97)<br>10: business (12) |
| `amount` | `hoehe` | credit amount in DM, after an unknown monotonic transformation | number, 250 to 18,424 |
| `savings` | `sparkont` | savings | 1: unknown/no savings account (603)<br>2: < 100 DM (103)<br>3: 100 <= x < 500 DM (63)<br>4: 500 <= x < 1000 DM (48)<br>5: >= 1000 DM (183) |
| `employment_duration` | `beszeit` | time with the current employer | 1: unemployed (62)<br>2: < 1 yr (172)<br>3: 1 <= x < 4 yrs (339)<br>4: 4 <= x < 7 yrs (174)<br>5: >= 7 yrs (253) |
| `installment_rate` | `rate` | instalments as a percentage of disposable income | 1: >= 35 (136)<br>2: 25 <= x < 35 (231)<br>3: 20 <= x < 25 (157)<br>4: < 20 (476) |
| `personal_status_sex` | `famges` | sex and marital status combined (protected) | 1: male: divorced/separated (50)<br>2: female: non-single or male: single (310)<br>3: male: married/widowed (548)<br>4: female: single (92) |
| `other_debtors` | `buerge` | another debtor or a guarantor | 1: none (907)<br>2: co-applicant (41)<br>3: guarantor (52) |
| `present_residence` | `wohnzeit` | time in the present home | 1: < 1 yr (130)<br>2: 1 <= x < 4 yrs (308)<br>3: 4 <= x < 7 yrs (149)<br>4: >= 7 yrs (413) |
| `property` | `verm` | most valuable property, the highest code that applies | 1: unknown or no property (282)<br>2: car or other (232)<br>3: building soc. savings agr./life insurance (332)<br>4: real estate (154) |
| `age` | `alter` | years (protected) | number, 19 to 75 |
| `other_installment_plans` | `weitkred` | instalment plans with other providers | 1: bank (139)<br>2: stores (47)<br>3: none (814) |
| `housing` | `wohn` | type of housing | 1: for free (179)<br>2: rent (714)<br>3: own (107) |
| `number_credits` | `bishkred` | credits at this bank, this one included | 1: 1 (633)<br>2: 2-3 (333)<br>3: 4-5 (28)<br>4: >= 6 (6) |
| `job` | `beruf` | quality of the job | 1: unemployed/unskilled - non-resident (22)<br>2: unskilled - resident (200)<br>3: skilled employee/official (630)<br>4: manager/self-empl./highly qualif. employee (148) |
| `people_liable` | `pers` | people who depend on the debtor financially | 1: 3 or more (155)<br>2: 0 to 2 (845) |
| `telephone` | `telef` | landline in the debtor's name | 1: no (596)<br>2: yes (under customer name) (404) |
| `foreign_worker` | `gastarb` | foreign worker (protected) | 1: yes (37)<br>2: no (963) |
| `class` | `kredit` | was the contract complied with | 0: bad (300)<br>1: good (700) |

No row has the purpose "education". It is still an accepted value.

## Collection

The credits are from 1973 to 1975. The file is a stratified sample of actual credits. It is based on the representation of the same data at Open Data LMU (2010) and on other German sources.

## Preprocessing and labelling

By the maintainers:

- Most attributes are codes. Four of them (`installment_rate`, `present_residence`, `number_credits` and `people_liable`) are discretised scores, although they look like numbers.
- `amount` is the result of a monotonic transformation. The original amounts and the type of transformation are unknown.
- `people_liable` and `foreign_worker` have the opposite codes to those in the earlier copies, where they were wrong.

By this project, in [data.py](../src/credit_risk/data.py):

- Codes become labels and German column names become English ones, from the codebook in [schema.py](../src/credit_risk/schema.py). A code that is not in the table stops the download.
- `kredit` is called `class`, with `good` and `bad`.
- No row is removed, added or changed.

### What the correction changed

990 of the 1,000 rows match a row of the Statlog copy (OpenML `credit-g`) exactly on duration, amount, age and class. In those rows the earlier labels were often wrong:

| Earlier label | Rows | Corrected label |
|---|---|---|
| checking "no checking" | 389 | >= 200 DM or salary for at least 1 year |
| checking "<0" | 273 | no checking account |
| savings "<100" | 597 | unknown/no savings account |
| savings "no known savings" | 182 | >= 1000 DM |
| property "real estate" | 277 | unknown or no property |
| property "no known property" | 154 | real estate |
| purpose "new car" | 233 | others |
| purpose "radio/tv" | 275 | furniture/equipment |
| housing "rent" | 179 | for free |
| history "critical/other existing credit" | 289 | all credits at this bank paid back duly |
| foreign worker "yes" | 948 | no |

## Uses

- Suitable for teaching and for testing a pipeline such as this one.
- Not suitable for real lending decisions: the data is small, about 50 years old and from one country, and its base rate is artificial.
- Not suitable for any claim about how decisions differ by sex.
- The cost matrix (5 for approving a bad credit, 1 for reviewing a good one) comes with the dataset. It is not a lender's measured cost.

## Distribution

The dataset is not in this repository. `make data` downloads it from UCI. The code table is copied to [tests/codetable.txt](../tests/codetable.txt), without trailing spaces, under CC BY 4.0. The MIT licence of this repository covers neither.

## Maintenance

UCI hosts the dataset, and its record was last updated on 29 November 2019. If the file changes, the download stops on the wrong hash. A person then reads the new file, updates both hashes and the codebook, and records the decision.

## What is not known

- The bad rate among the bank's real applicants, and how the good and bad credits were drawn. The UCI page gives neither.
- The original credit amounts.
- The sex of an applicant.
- Which rows of the Statlog copy the 10 unmatched rows correspond to.
- Whether the applicants agreed to this use of their data. The sources do not say.
