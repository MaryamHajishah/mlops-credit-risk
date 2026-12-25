"""The data contract: columns, codebook, accepted values and protected attributes.

Decoding the source file, training checks, the API request model and the tests are all built from this
file, so they cannot drift apart. The labels are those of the code table published with the South German
Credit data (https://archive.ics.uci.edu/dataset/522/south+german+credit, CC BY 4.0), tidied in spacing.
"""

TARGET = "class"
POSITIVE = "bad"  # the model predicts the probability of this label
NEGATIVE = "good"

# column: its German name in the source file
SOURCE_NAMES: dict[str, str] = {
    "status": "laufkont",
    "duration": "laufzeit",
    "credit_history": "moral",
    "purpose": "verw",
    "amount": "hoehe",
    "savings": "sparkont",
    "employment_duration": "beszeit",
    "installment_rate": "rate",
    "personal_status_sex": "famges",
    "other_debtors": "buerge",
    "present_residence": "wohnzeit",
    "property": "verm",
    "age": "alter",
    "other_installment_plans": "weitkred",
    "housing": "wohn",
    "number_credits": "bishkred",
    "job": "beruf",
    "people_liable": "pers",
    "telephone": "telef",
    "foreign_worker": "gastarb",
    TARGET: "kredit",
}

# column: (lowest, highest) accepted value
NUMERIC: dict[str, tuple[float, float]] = {
    "duration": (1, 120),
    "amount": (1, 100_000),
    "age": (18, 100),
}

# Counted in whole units: a loan runs for 12 or 13 months. Every row of the data is a whole number too.
WHOLE = ("duration", "age")

# column: source code -> label
CODES: dict[str, dict[int, str]] = {
    "status": {
        1: "no checking account",
        2: "< 0 DM",
        3: "0 <= x < 200 DM",
        4: ">= 200 DM or salary for at least 1 year",
    },
    "credit_history": {
        0: "delay in paying off in the past",
        1: "critical account/other credits elsewhere",
        2: "no credits taken/all credits paid back duly",
        3: "existing credits paid back duly till now",
        4: "all credits at this bank paid back duly",
    },
    "purpose": {
        0: "others",
        1: "car (new)",
        2: "car (used)",
        3: "furniture/equipment",
        4: "radio/television",
        5: "domestic appliances",
        6: "repairs",
        7: "education",
        8: "vacation",
        9: "retraining",
        10: "business",
    },
    "savings": {
        1: "unknown/no savings account",
        2: "< 100 DM",
        3: "100 <= x < 500 DM",
        4: "500 <= x < 1000 DM",
        5: ">= 1000 DM",
    },
    "employment_duration": {
        1: "unemployed",
        2: "< 1 yr",
        3: "1 <= x < 4 yrs",
        4: "4 <= x < 7 yrs",
        5: ">= 7 yrs",
    },
    "installment_rate": {1: ">= 35", 2: "25 <= x < 35", 3: "20 <= x < 25", 4: "< 20"},  # % of income
    "personal_status_sex": {
        1: "male: divorced/separated",
        2: "female: non-single or male: single",  # so sex cannot be recovered: record 0018
        3: "male: married/widowed",
        4: "female: single",
    },
    "other_debtors": {1: "none", 2: "co-applicant", 3: "guarantor"},
    "present_residence": {1: "< 1 yr", 2: "1 <= x < 4 yrs", 3: "4 <= x < 7 yrs", 4: ">= 7 yrs"},
    "property": {
        1: "unknown or no property",
        2: "car or other",
        3: "building soc. savings agr./life insurance",
        4: "real estate",
    },
    "other_installment_plans": {1: "bank", 2: "stores", 3: "none"},
    "housing": {1: "for free", 2: "rent", 3: "own"},
    "number_credits": {1: "1", 2: "2-3", 3: "4-5", 4: ">= 6"},
    "job": {
        1: "unemployed/unskilled - non-resident",
        2: "unskilled - resident",
        3: "skilled employee/official",
        4: "manager/self-empl./highly qualif. employee",
    },
    "people_liable": {1: "3 or more", 2: "0 to 2"},
    "telephone": {1: "no", 2: "yes (under customer name)"},
    "foreign_worker": {1: "yes", 2: "no"},
}
TARGET_CODES = {0: POSITIVE, 1: NEGATIVE}

# column: accepted values
CATEGORICAL: dict[str, list[str]] = {c: list(labels.values()) for c, labels in CODES.items()}

COLUMNS = [*NUMERIC, *CATEGORICAL]

# Personal status with sex, age, and foreign worker. The API never asks for them.
PROTECTED = ("personal_status_sex", "age", "foreign_worker")
FEATURES = [c for c in COLUMNS if c not in PROTECTED]
