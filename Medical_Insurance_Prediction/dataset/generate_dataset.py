"""
generate_dataset.py
--------------------
Generates a synthetic version of the "Medical Cost Personal Dataset"
(the well-known Kaggle insurance.csv), matching its schema and general
statistical shape (1338 rows, same columns and value ranges).

NOTE: This environment has no internet access, so the real Kaggle file
could not be downloaded directly. Replace dataset/insurance.csv with the
real file downloaded from:
https://www.kaggle.com/datasets/mirichoi0218/insurance
if you want to train on the original data. The generator below produces
data with realistic relationships (smoking, age, BMI increase charges)
so the rest of the pipeline can be built, tested, and demoed immediately.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1338

age = np.random.randint(18, 65, size=N)
sex = np.random.choice(["male", "female"], size=N)
bmi = np.round(np.random.normal(30.6, 6.1, size=N).clip(15, 55), 2)
children = np.random.choice([0, 1, 2, 3, 4, 5], size=N, p=[0.43, 0.24, 0.18, 0.09, 0.04, 0.02])
smoker = np.random.choice(["yes", "no"], size=N, p=[0.205, 0.795])
region = np.random.choice(["southwest", "southeast", "northwest", "northeast"], size=N)

# Build charges with realistic relationships + noise, then clip to a
# plausible range similar to the original dataset (~1,100 to ~63,800).
base = 250 * age + 320 * (bmi - 25).clip(min=0) + 500 * children
smoker_effect = np.where(smoker == "yes", 23000 + 300 * (bmi - 25).clip(min=0), 0)
noise = np.random.normal(0, 2000, size=N)
charges = 1000 + base + smoker_effect + noise
charges = np.round(charges.clip(1121, 63770), 2)

df = pd.DataFrame({
    "age": age,
    "sex": sex,
    "bmi": bmi,
    "children": children,
    "smoker": smoker,
    "region": region,
    "charges": charges,
})

# Introduce a few duplicate rows and missing values so the cleaning step
# in train_model.py has something real to do (mirrors messy real-world data).
dupe_rows = df.sample(5, random_state=1)
df = pd.concat([df, dupe_rows], ignore_index=True)
for col in ["age", "bmi", "children"]:
    idx = df.sample(frac=0.01, random_state=2).index
    df.loc[idx, col] = np.nan

df.to_csv("insurance.csv", index=False)
print(f"Generated insurance.csv with {len(df)} rows at dataset/insurance.csv")
