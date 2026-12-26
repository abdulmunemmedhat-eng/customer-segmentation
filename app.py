"""Customer segmentation app.

Run with:  streamlit run app.py

Loads Mall_Customers.csv, rebuilds exactly the pipeline from the notebook
(StandardScaler -> KMeans, k=5), and lets you type a customer in to get their
segment and the recommended action. It also flags a customer who sits far from
every segment centre, instead of confidently assigning them to the nearest one.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATS = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
K = 5
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "Mall_Customers.csv")

SEGMENT = {
    0: ("Older, low income, low spend", "low-cost digital reminders"),
    1: ("Young, higher spend", "bundles and instalments"),
    2: ("Premium loyal", "protect: early access, premium support, no discount"),
    3: ("High income, low spend", "test a targeted win-back offer"),
    4: ("Older middle", "seasonal mid-tier offer"),
}


@st.cache_resource
def build_pipeline(path=DATA):
    df = pd.read_csv(path)
    scaler = StandardScaler().fit(df[FEATS])
    model = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(scaler.transform(df[FEATS]))
    return df, scaler, model


def _frame(age, income, spending):
    return pd.DataFrame([[age, income, spending]], columns=FEATS)


def distance_flag(scaler, model, age, income, spending):
    """How far the customer sits from the nearest segment centre, in scaled units."""
    z = scaler.transform(_frame(age, income, spending))[0]
    return float(np.min(np.linalg.norm(model.cluster_centers_ - z, axis=1)))


def predict(scaler, model, age, income, spending, far_threshold=2.0):
    z = scaler.transform(_frame(age, income, spending))
    seg = int(model.predict(z)[0])
    dist = distance_flag(scaler, model, age, income, spending)
    name, action = SEGMENT[seg]
    return dict(segment=seg, name=name, action=action,
                distance=round(dist, 2), is_far=dist > far_threshold)


def main():
    st.set_page_config(page_title="Customer Segmentation", page_icon="*", layout="centered")
    st.title("Customer Segmentation")
    st.caption("KMeans, k=5, on the Mall Customers dataset. Same pipeline as the notebook.")

    if not os.path.exists(DATA):
        st.error("Data file not found next to app.py: " + DATA)
        return

    df, scaler, model = build_pipeline()

    st.subheader("Enter a customer")
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", 15, 90, 35)
    income = c2.number_input("Annual income (k$)", 10, 140, 60)
    spending = c3.number_input("Spending score (1-100)", 1, 100, 50)

    result = predict(scaler, model, age, income, spending)

    st.subheader("Result")
    st.metric("Segment", str(result["segment"]) + " - " + result["name"])
    st.write("**Recommended action:** " + result["action"])
    st.write("Distance to the nearest segment centre: **" + str(result["distance"]) + "** (scaled units)")

    if result["is_far"]:
        st.warning(
            "This customer is far from every segment centre. The nearest one is a weak fit, "
            "so treat this as a new or unusual customer rather than as a confident label."
        )
    else:
        st.info("Within the usual distance of a segment centre. Customers between two segments can still be ambiguous.")

    st.divider()
    st.subheader("The five segments")
    profile = df.assign(seg=model.labels_).groupby("seg").agg(
        customers=("Age", "size"),
        avg_age=("Age", "mean"),
        avg_income=("Annual Income (k$)", "mean"),
        avg_spending=("Spending Score (1-100)", "mean"),
    ).round(1)
    profile["name"] = [SEGMENT[i][0] for i in profile.index]
    st.dataframe(profile, use_container_width=True)

    st.caption(
        "Segments come from the notebook. The action for each segment is a business "
        "recommendation, not a measured effect."
    )


if __name__ == "__main__":
    main()
