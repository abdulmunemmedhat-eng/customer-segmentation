"""UI checks through Streamlit's own test harness. Run: python test_app.py"""
from streamlit.testing.v1 import AppTest

CASES = [
    # age, income, spending, expected group number, expected name fragment, expected banner
    (20, 31, 2, 0, "Lower income, lower spend", "info"),
    (35, 60, 50, 1, "Lower income, higher spend", "success"),
    (70, 137, 18, 3, "Higher income, lower spend", "warning"),
    (55, 55, 50, 4, "Mid-market", "success"),
    (15, 10, 1, 0, "Lower income, lower spend", "warning"),
    (90, 140, 100, 4, "Mid-market", "warning"),
]

fails = []
for age, inc, sp, seg, name, banner in CASES:
    at = AppTest.from_file("app.py", default_timeout=120).run()
    at.number_input[0].set_value(age).run()
    at.number_input[1].set_value(inc).run()
    at.number_input[2].set_value(sp).run()
    if at.exception:
        fails.append("exception for %s: %s" % ((age, inc, sp), at.exception))
        continue
    head = at.markdown[0].value
    if ("Group %d" % seg) not in head:
        fails.append("wrong group for %s: %s" % ((age, inc, sp), head))
    if name not in head:
        fails.append("wrong name for %s: %s" % ((age, inc, sp), head))
    got = "info" if at.info else "warning" if at.warning else "success" if at.success else "none"
    if got != banner:
        fails.append("banner for %s: expected %s got %s" % ((age, inc, sp), banner, got))
    body = " ".join(m.value for m in at.markdown)
    if "percentile of this dataset" not in body:
        fails.append("percentile line missing for %s" % ((age, inc, sp),))
    if "usual action" not in body.lower():
        fails.append("action line missing for %s" % ((age, inc, sp),))

print("cases:", len(CASES))
if fails:
    print("FAILED:", len(fails))
    for f in fails:
        print("  -", f)
    raise SystemExit(1)
print("all UI checks passed")

# property sweep: no exceptions, always one banner, never an age claim in the label
import itertools
grid = list(itertools.product((15, 30, 45, 60, 90), (10, 40, 70, 100, 140), (1, 30, 60, 90, 100)))
bad = 0
for age, inc, sp in grid:
    at = AppTest.from_file("app.py", default_timeout=120).run()
    at.number_input[0].set_value(age).run()
    at.number_input[1].set_value(inc).run()
    at.number_input[2].set_value(sp).run()
    if at.exception:
        bad += 1
        print("exception", (age, inc, sp), at.exception)
        continue
    head = at.markdown[0].value
    if "Group" not in head:
        bad += 1
        print("no group", (age, inc, sp), head)
    low = head.lower()
    if "older" in low or "young" in low:
        bad += 1
        print("age claim", (age, inc, sp), head)
    banners = len(at.info) + len(at.warning) + len(at.success)
    if banners != 1:
        bad += 1
        print("banners", (age, inc, sp), banners)
print("grid cases:", len(grid), "problems:", bad)
if bad:
    raise SystemExit(1)
print("grid sweep passed")
