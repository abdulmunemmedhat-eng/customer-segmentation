# Customer segmentation — two notebooks

| File | What it answers |
|---|---|
| `rfm_segmentation.ipynb` | Who are the customers, who is worth keeping, and does the segmentation actually predict anything? |
| `customer_segmentation.ipynb` | How do you choose k honestly, and when does each clustering algorithm fail? (the Mall Customers notebook) |

`segment_summary.png` is the chart the RFM notebook produces in section 10.

## Data

- **Online Retail II**, UCI Machine Learning Repository, dataset 502.
  https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
  Put `online_retail_II.xlsx` next to the notebook. Prices are in **GBP**.
- **Mall Customers**, included as `Mall_Customers.csv`.

## Headline results

| Question | Answer |
|---|---|
| Rows after cleaning | 802,632 of 1,067,371 (264,739 removed) |
| Customers | 5,837 |
| Net revenue | 16,719,241 GBP |
| Concentration | top 10% of customers = 63.2% of revenue |
| Biggest segment | Champions: 21.8% of customers, 69.0% of revenue |
| Second by revenue | Needs attention: 20.0% of customers, 13.3% of revenue |
| Validation | Champions return at 80.8%, Lost at 13.6% |
| Break-even | about 0.45% response at a 40% margin and a 277.81 GBP order |

## The most important result: the segmentation does not beat a simple ranking

Section 7 segments customers on data before 9 September 2011 and then checks what they did until 9 December 2011. Three tests, all on the same pre-cutoff data.

**1. Can the segments predict who comes back?** Cross-validated AUC, five folds, logistic regression:

| Features | AUC |
|---|---|
| Recency alone | 0.761 |
| R, F and M as continuous scores | 0.786 |
| The seven rule segments | 0.760 |

The rule labels predict no better than recency alone, and the continuous scores beat both.

**2. Does the Champions label beat the obvious alternative?**

| Selection | Share of future revenue captured |
|---|---|
| The Champions segment (1,192 customers) | 66.9% |
| Simply the top 1,192 spenders | 69.6% |

A plain top-spenders list does slightly better.

**3. What the spread between groups looks like**

| Method | Groups | Spread in return rate |
|---|---|---|
| Rule-based segments | 7 | 67.2 points |
| Recency alone | 7 | 65.7 points |
| KMeans | 4 | 64.3 points |

**So what is the segmentation for?** Not ranking. Ranking by recency and spend is a solved problem and the segmentation is not what solves it. What it adds is a named behaviour per customer with a stated action, and groups large enough to run a programme against. A ranked list of the top 1,192 spenders says nothing about what to do with the other 4,000 customers, who account for roughly 30% of the next period's revenue and need a different action for each group.

**A likely explanation for why recency alone gets so close, offered as a hypothesis and not tested here:** a quarter of customers have exactly one order and the median is three, so frequency is coarse. Monetary is heavy-tailed and noisy. Recency is measured on a fine scale and moves smoothly, so it is plausibly the least noisy of the three. What the numbers establish is the outcome, not the reason.

## What the clusters actually are

KMeans on the pre-cutoff data does not produce four recency bands. Reading the cluster composition:

- Cluster 1 is 90% Champions: recent, many orders, high spend.
- Cluster 0 is 70% Loyal: also recent, but three orders and low spend. KMeans split Champions from Loyal by value, not by recency.
- Cluster 3 is 50% Lost and 30% Slipping: old and inactive.
- Cluster 2 is the muddle: 40% Needs attention, 30% At risk, 20% Lost.

That muddled middle is where the rules earn their place: they separate `At risk, was valuable` from `Needs attention` on frequency and spend, and the two have different return rates and different revenue weight.

## How the cleaning works

1. Rows with no Customer ID are dropped — they cannot be attributed to anyone.
2. Rows with price <= 0 are dropped.
3. **Only product codes are kept**: five digits with an optional letter suffix (`85123A` is a real product). Postage, manual adjustments, bank charges and discounts are not revenue.
4. R and F are built from positive quantities only. **Monetary is net**: returns are subtracted, not dropped. Dropping returns leaves the original sale counted, which overstates every customer who sent something back.

The funnel is printed as a sequential table in the notebook, and the cache stores it alongside the cleaned frame so it still displays on a re-run.

## The segment rules

All three scores are used. A name that claims value has to be backed by spend.

| Segment | Rule |
|---|---|
| Champions | R >= 4, F >= 4, M >= 4 |
| Loyal | R >= 4, F >= 2 |
| New / promising | R >= 4 |
| Needs attention | R = 3 |
| At risk, was valuable | R = 2, F >= 3, M >= 3 |
| Slipping | R = 2 |
| Lost | R = 1 |

## What is assumed, and what is measured

- **Cost per contact (0.50 GBP) and margin (40%) are assumptions**, labelled in the notebook. Change them at the top of that cell and the break-even updates.
- **A return rate is not a campaign response rate.** The 13.6% for Lost is how often those customers came back on their own, not what a campaign would win. Any contact to that segment is a small controlled test with a control group, never a full send.
- Returns are netted, not modelled. Customers whose net spend is <= 0 are dropped.

## Run

```
pip install -r requirements.txt openpyxl pyarrow
jupyter notebook rfm_segmentation.ipynb
```

The first run reads the Excel file and takes about a minute. It caches the cleaned frame and the cleaning funnel, so a re-run is instant and the funnel still displays.

## Limits

- One retailer. Around nine in ten rows are from the United Kingdom and the rest are spread thinly, so no non-UK market has enough volume to analyse on its own.
- The holdout is a single window. A real deployment would re-check it every quarter.
- Clustering is included for comparison, not as the deliverable. The actions rest on the rule-based segments.

## Live demo

https://abdo-customer-segments.streamlit.app

The app is three files: `app.py` (the Streamlit page), `segcore.py` (the clustering
and the group naming, with no Streamlit in it) and `test_segcore.py` (the checks:
`python test_segcore.py`).
