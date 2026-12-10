"""The data contract: columns, accepted values and protected attributes.

Training checks, the API request model and the tests are all built from this file, so they
cannot drift apart.
"""

TARGET = "class"
POSITIVE = "bad"  # the model predicts the probability of this label
NEGATIVE = "good"

# column: (lowest, highest) accepted value
NUMERIC: dict[str, tuple[float, float]] = {
    "duration": (1, 120),
    "credit_amount": (1, 100_000),
    "installment_commitment": (1, 4),
    "residence_since": (1, 4),
    "age": (18, 100),
    "existing_credits": (0, 10),
    "num_dependents": (0, 10),
}

# column: accepted values
CATEGORICAL: dict[str, list[str]] = {
    "checking_status": ["<0", "0<=X<200", ">=200", "no checking"],
    "credit_history": [
        "no credits/all paid",
        "all paid",
        "existing paid",
        "delayed previously",
        "critical/other existing credit",
    ],
    "purpose": [
        "new car",
        "used car",
        "furniture/equipment",
        "radio/tv",
        "domestic appliance",
        "repairs",
        "education",
        "retraining",
        "business",
        "other",
    ],
    "savings_status": ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
    "personal_status": ["female div/dep/mar", "male div/sep", "male mar/wid", "male single"],
    "other_parties": ["none", "co applicant", "guarantor"],
    "property_magnitude": ["real estate", "life insurance", "car", "no known property"],
    "other_payment_plans": ["none", "bank", "stores"],
    "housing": ["own", "rent", "for free"],
    "job": ["unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"],
    "own_telephone": ["none", "yes"],
    "foreign_worker": ["no", "yes"],
}

COLUMNS = [*NUMERIC, *CATEGORICAL]

# Sex and marital status, age, and nationality. The API never asks for them.
PROTECTED = ("personal_status", "age", "foreign_worker")
FEATURES = [c for c in COLUMNS if c not in PROTECTED]
