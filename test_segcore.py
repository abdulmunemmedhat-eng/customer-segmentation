"""Checks on the segmentation logic. Run: python test_segcore.py"""
import itertools

from segcore import FEATS, Segments, action_for, label_for, level

s = Segments()
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


# 1. every group has a name, an action, and a share that adds up
check(len(s.profile) == 5, "expected 5 groups, got %d" % len(s.profile))
check(s.profile["name"].notna().all(), "a group has no name")
check(s.profile["action"].notna().all(), "a group has no action")
check(abs(s.profile["share"].sum() - 100) < 0.5, "shares do not add to 100")
check(s.profile["customers"].sum() == len(s.df), "group sizes do not add to the row count")

# 2. no group name claims an age band, because age is not what defines a group
for name in s.profile["name"]:
    check("older" not in name.lower() and "young" not in name.lower(),
          "group name claims an age: " + name)

# 3. names are distinct, so two groups cannot be confused
check(s.profile["name"].nunique() == len(s.profile), "two groups share a name")

# 4. a customer sitting exactly on a group centre lands in that group
for i in range(5):
    center = s.scaler.inverse_transform(s.centers[i:i + 1])[0]
    got = s.predict(*[float(v) for v in center])
    check(got["segment"] == i, "centre of group %d predicted as %d" % (i, got["segment"]))
    check(got["distance"] < 0.01, "distance at own centre should be ~0, got %.2f" % got["distance"])

# 5. a grid of inputs never crashes and stays in range
n = 0
for age, inc, sp in itertools.product((15, 20, 36, 55, 90), (10, 30, 61, 100, 140), (1, 25, 50, 75, 100)):
    p = s.predict(age, inc, sp)
    n += 1
    check(0 <= p["segment"] < 5, "segment out of range")
    check(p["distance"] >= 0, "negative distance")
    check(p["gap"] >= 0, "negative gap")
    check(all(0 <= v <= 100 for v in p["percentile"].values()), "percentile out of range")
    check(p["name"] and p["action"], "missing name or action")
    again = s.predict(age, inc, sp)
    check(again["segment"] == p["segment"] and again["distance"] == p["distance"],
          "not deterministic for " + str((age, inc, sp)))

# 6. percentiles behave at the edges
low = s.predict(15, 10, 1)["percentile"]
high = s.predict(90, 140, 100)["percentile"]
check(low["Age"] <= 1 and low["Annual income"] <= 1 and low["Spending score"] <= 1,
      "lowest inputs should be near the 0th percentile: " + str(low))
check(high["Age"] >= 99 and high["Annual income"] >= 99 and high["Spending score"] >= 99,
      "highest inputs should be near the 100th percentile: " + str(high))

# 7. the level helper is consistent with its own band
check(level(10, 50, 5) == "lower", "level lower")
check(level(52, 50, 5) == "mid", "level mid")
check(level(90, 50, 5) == "higher", "level higher")
check(label_for("mid", "higher") == "Mid-market", "mid label")
check(action_for("higher", "lower").startswith("Targeted win-back"), "action lookup")
check(action_for("mid", "mid") == action_for("mid", "higher"), "mid falls back to the default action")

print("inputs checked:", n)
if fails:
    print("FAILED:", len(fails))
    for f in fails:
        print("  -", f)
    raise SystemExit(1)
print("all checks passed")
