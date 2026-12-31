"""Accuracy, precision, recall and F1 of every model."""
from web.common import *
hero("Accuracy, precision, recall", f"All {len(scores())} models on the 10,000 official test images.")
f = scores()
best = f.iloc[0]
for col, (label, v) in zip(st.columns(2) + st.columns(2),
        [("Accuracy", f"{best.accuracy:.2%}"), ("Precision", f"{best.precision_macro:.2%}"),
         ("Recall", f"{best.recall_macro:.2%}"), ("F1", f"{best.f1_macro:.2%}")]):
    col.metric(label, v)
st.caption(f"Best model, chosen by validation accuracy: {best.model}")

how = st.radio("Averaging", ["macro", "weighted", "micro"], horizontal=True)
st.info({"macro": "**Macro:** work out the score for each digit, then take the plain average. Every digit counts the same.",
         "weighted": "**Weighted:** average over digits, weighted by how many images each digit has.",
         "micro": "**Micro:** pool all images first. With one label per image, precision, recall and F1 all equal accuracy."}[how])
names = {"model": "Model", "accuracy": "Accuracy", f"precision_{how}": "Precision", f"recall_{how}": "Recall", f"f1_{how}": "F1", "auc_macro": "AUC"}
st.table(f[list(names)].rename(columns=names).set_index("Model").style.format("{:.2%}").format("{:.4f}", subset=["AUC"])
         .highlight_max(color="#ddd6fe"))

pick = st.selectbox("Chart", ["Accuracy", "Precision", "Recall", "F1"])
key = "accuracy" if pick == "Accuracy" else f"{pick.lower()}_{how}"
bars(f, key, f"{pick}, test set (from 0.80)", zoom=[0.8, 1.01], fmt=".3f")

st.header("Overfitting and underfitting")
g = px.bar(f, x=["train_acc", "val_acc"], y="model", orientation="h", barmode="group", range_x=[0.8, 1.01],
           title="Training against validation")
g.update_yaxes(title=None, autorange="reversed"); g.update_layout(legend=dict(orientation="h", y=-0.05, title=None))
chart(g, 900)
st.write("A wide gap means **overfitting**. Both bars low means **underfitting**.")
st.table(f[["model", "verdict"]].rename(columns={"model": "Model", "verdict": "Verdict"}).set_index("Model"))
