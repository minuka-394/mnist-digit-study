"""ROC curves and area under them."""
from web.common import *
hero("ROC curves and AUC", "How well each model ranks the right digit above the wrong ones.")
f = scores()
r = read("roc_points")
if r is None: st.info("Run analysis_data.py first."); st.stop()
r = r.astype({"digit": str})
st.info("**ROC curve:** true positive rate against false positive rate as the decision threshold moves. "
        "**AUC** is the area under it: 1.0 is perfect, 0.5 is guessing. Each digit is scored against the other nine.")
names = list(f.model)
pick = st.multiselect("Models to compare", names,
                      [m for m in ["CNN ensemble (deeper)", "CNN + augmentation", "SVM (RBF)", "Random Forest", "Logistic Regression", "Decision Tree"] if m in names])
digit = st.selectbox("Digit", ["all digits together"] + DIGITS)
zoom = st.toggle("Zoom into the top-left corner", True)
d = r[r.model.isin(pick) & (r.digit == ("all" if digit.startswith("all") else digit))]
if len(d):
    g = px.line(d, x="fpr", y="tpr", color="model", title=f"ROC curves: {digit}",
                labels={"fpr": "false positive rate", "tpr": "true positive rate"},
                range_x=[0, 0.1] if zoom else [0, 1], range_y=[0.8, 1.005] if zoom else [0, 1.01])
    if not zoom: g.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
    g.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
    chart(g, 620)
else: st.warning("Pick at least one model.")

bars(f, "auc_macro", "Macro AUC (from 0.90)", zoom=[0.9, 1.005], fmt=".4f")
st.write("A single decision tree has a low AUC because it gives very coarse probabilities, so it cannot rank images finely.")

st.header("All ten digits for one model")
m = st.selectbox("Model", names)
g = px.line(r[(r.model == m) & (r.digit != "all")], x="fpr", y="tpr", color="digit", range_x=[0, 0.1], range_y=[0.8, 1.005],
            title=f"{m} (zoomed)", labels={"fpr": "false positive rate", "tpr": "true positive rate"})
chart(g, 560)
