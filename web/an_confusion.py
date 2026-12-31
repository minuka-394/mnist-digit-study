"""Confusion matrix and per-digit precision and recall."""
from web.common import *
hero("Confusion and each digit", "Which digits does each model mix up?")
f = scores()
c, p = read("confusion"), read("per_digit")
if c is None or p is None: st.info("Run analysis_data.py first."); st.stop()
m = st.selectbox("Model", list(f.model))
only = st.toggle("Show only the mistakes", True)
t = c[c.model == m].pivot(index="true", columns="predicted", values="count").values.copy()
if only: np.fill_diagonal(t, 0)
heat(t, DIGITS, DIGITS, "Test images", "predicted", "true")
off = c[(c.model == m) & (c.true != c.predicted)].sort_values("count", ascending=False).head(5)
st.write("**Most common mix-ups:** " + " · ".join(f"{a} read as {b} ({n} times)" for a, b, n in zip(off.true, off.predicted, off["count"])))

d = p[p.model == m].astype({"digit": str})
g = px.bar(d, x="digit", y=["precision", "recall", "f1"], barmode="group",
           range_y=[max(0, d[["precision", "recall", "f1"]].values.min() - 0.03), 1.005], title="Precision, recall and F1 of each digit")
g.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
chart(g)
st.table(d[["digit", "precision", "recall", "f1"]].set_index("digit").style.format("{:.2%}"))
st.caption("Precision: of the images called this digit, how many really were. Recall: of the real images of this digit, how many were found.")

st.header("What the best model still gets wrong")
n_wrong = int(c[(c.model == "CNN ensemble (deeper)") & (c.true != c.predicted)]["count"].sum())
figure("errors_best", f"All {n_wrong} test mistakes of the CNN ensemble, out of 10,000 images.")

st.header("Every model, every digit")
w = p.pivot(index="model", columns="digit", values="recall").loc[list(f.model)]
g = px.imshow(w.values * 100, x=DIGITS, y=list(w.index), text_auto=".0f", color_continuous_scale="Purples",
              title="Recall (%)", labels=dict(x="digit", y=""), aspect="auto")
chart(g, 760)
