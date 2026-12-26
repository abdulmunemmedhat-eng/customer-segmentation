"""Core logic for the customer segmentation demo.

No Streamlit in here on purpose: everything below is testable on its own.
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATS = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
K = 5
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "Mall_Customers.csv")

# how far a cluster mean has to sit from the dataset median before it counts as
# "higher" or "lower" rather than "mid"
BAND = {"Age": 4.0, "Annual Income (k$)": 6.0, "Spending Score (1-100)": 6.0}

ACTION = {
    ("higher", "higher"): "Protect and grow: premium support and early access, no discount.",
    ("higher", "lower"): "Targeted win-back on the categories they already buy.",
    ("lower", "higher"): "Bundles and instalments; they spend, but they watch the price.",
    ("lower", "lower"): "Low-cost digital reminders only. Do not spend acquisition money here.",
}
ACTION_MID = "Seasonal mid-tier offer, tested against a control group."


def level(value, median, band):
    if value > median + band:
        return "higher"
    if value < median - band:
        return "lower"
    return "mid"


def label_for(income_level, spend_level):
    if income_level == "mid" or spend_level == "mid":
        return "Mid-market"
    return income_level.capitalize() + " income, " + spend_level + " spend"


def action_for(income_level, spend_level):
    return ACTION.get((income_level, spend_level), ACTION_MID)


class Segments:
    def __init__(self, path=DATA):
        df = pd.read_csv(path)
        self.df = df
        self.median = {c: float(df[c].median()) for c in FEATS}
        self.scaler = StandardScaler().fit(df[FEATS])
        self.model = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(
            self.scaler.transform(df[FEATS]))
        self.centers = self.model.cluster_centers_
        self.profile = self._profile()

    def _profile(self):
        df = self.df.assign(seg=self.model.labels_)
        prof = df.groupby("seg").agg(
            customers=("Age", "size"),
            avg_age=("Age", "mean"),
            avg_income=("Annual Income (k$)", "mean"),
            avg_spending=("Spending Score (1-100)", "mean"),
        )
        prof["share"] = (prof["customers"] / len(df) * 100).round(1)
        prof["income_level"] = [level(r.avg_income, self.median["Annual Income (k$)"],
                                      BAND["Annual Income (k$)"]) for r in prof.itertuples()]
        prof["spend_level"] = [level(r.avg_spending, self.median["Spending Score (1-100)"],
                                     BAND["Spending Score (1-100)"]) for r in prof.itertuples()]
        prof["name"] = [label_for(i, s) for i, s in zip(prof["income_level"], prof["spend_level"])]
        prof["action"] = [action_for(i, s) for i, s in zip(prof["income_level"], prof["spend_level"])]
        return prof.round(1)

    def percentile(self, age, income, spending):
        return {
            "Age": round(float((self.df["Age"] < age).mean() * 100)),
            "Annual income": round(float((self.df["Annual Income (k$)"] < income).mean() * 100)),
            "Spending score": round(float((self.df["Spending Score (1-100)"] < spending).mean() * 100)),
        }

    def predict(self, age, income, spending):
        row = pd.DataFrame([[age, income, spending]], columns=FEATS)
        z = self.scaler.transform(row)[0]
        dists = np.linalg.norm(self.centers - z, axis=1)
        order = np.argsort(dists)
        near, second = int(order[0]), int(order[1])
        d1, d2 = float(dists[near]), float(dists[second])
        gap = d2 - d1
        ambiguous = gap < max(0.25 * d1, 0.15)
        return {
            "segment": near,
            "second": second,
            "name": self.profile.loc[near, "name"],
            "action": self.profile.loc[near, "action"],
            "distance": round(d1, 2),
            "gap": round(gap, 2),
            "ambiguous": bool(ambiguous),
            "far": bool(d1 > 2.0),
            "percentile": self.percentile(age, income, spending),
        }
