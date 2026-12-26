"""Customer segmentation demo.

Run with:  streamlit run app.py

KMeans (k=5) on the Mall Customers dataset. You enter a customer, it tells you
which group they sit closest to, what that group looks like on average, and what
the usual action for that group is. Group names are generated from each group's
own averages at start-up, never typed in, so a name cannot contradict the data.
"""
import os

import pandas as pd
import streamlit as st

from segcore import DATA, FEATS, Segments

st.set_page_config(page_title="Customer segmentation", layout="centered")

st.title("Customer segmentation")
st.caption(
    "KMeans, k=5, on the Mall Customers dataset. Enter a customer and see which "
    "group they sit closest to, and what that group usually needs."
)

if not os.path.exists(DATA):
    st.error("Data file not found next to app.py: " + DATA)
    st.stop()


def ordinal(n):
    n = int(n)
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return str(n) + suffix


@st.cache_resource
def load():
    return Segments()


s = load()

st.subheader("Enter a customer")
c1, c2, c3 = st.columns(3)
age = c1.number_input("Age", 15, 90, 35)
income = c2.number_input("Annual income (k$)", 10, 140, 60)
spending = c3.number_input("Spending score (1-100)", 1, 100, 50)

p = s.predict(age, income, spending)
row = s.profile.loc[p["segment"]]

st.subheader("Result")
st.markdown("**Group " + str(p["segment"]) + " — " + str(p["name"]) + "**")

st.write(
    "This customer sits closest to the *" + str(p["name"]) + "* group. "
    "The group's averages are age " + str(int(round(row["avg_age"]))) +
    ", income " + str(int(round(row["avg_income"]))) + "k" +
    ", spending " + str(int(round(row["avg_spending"]))) + " out of 100."
)

pc = p["percentile"]
st.write(
    "Their own inputs are age " + str(age) + " (" + ordinal(pc["Age"]) + " percentile of this dataset), "
    "income " + str(income) + "k (" + ordinal(pc["Annual income"]) + "), "
    "spending " + str(spending) + " (" + ordinal(pc["Spending score"]) + ")."
)

st.write("**Usual action for this group:** " + str(p["action"]))

st.caption(
    "Distance to the group centre: " + str(p["distance"]) + " in scaled units, "
    "and " + str(p["gap"]) + " to the next closest group."
)

if p["far"]:
    st.warning(
        "This customer is far from every group centre. The nearest one is a weak fit, "
        "so treat them as a new or unusual customer rather than as a confident label."
    )
elif p["ambiguous"]:
    st.info(
        "This customer sits between group " + str(p["segment"]) + " and group " +
        str(p["second"]) + ". Both are plausible, so do not act on the label alone."
    )
else:
    st.success("This customer is a clear fit for this group.")

st.divider()
st.subheader("The five groups")
table = s.profile[["customers", "share", "avg_age", "avg_income", "avg_spending", "name"]].copy()
table.columns = ["customers", "% of base", "avg age", "avg income (k$)", "avg spending", "group name"]
st.dataframe(table, use_container_width=True)

with st.expander("How to read this"):
    st.write(
        "The group name is generated from the group's own average income and spending, "
        "compared with the median of the whole dataset. It describes the group, not the "
        "customer: someone can be in a high-spending group and still have a low score."
    )
    st.write(
        "The action for each group is a business proposal, not a measured effect. Testing "
        "it against a control group is the only way to know whether it works."
    )
    st.write(
        "Mall Customers is a teaching dataset with no transaction history, so this demo "
        "shows how clustering and the reading of a cluster work. It is not the RFM "
        "segmentation, which needs real purchase dates and amounts."
    )
