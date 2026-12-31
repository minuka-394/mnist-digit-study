"""Train one model or all of them on this computer."""
from sklearn.metrics import confusion_matrix, roc_curve
from web.common import *

def train(name, n, params=None, bar=None):
    row, extra = models.run(name, d, params or best_settings(name), n, bar)
    logit = lambda X: models.logits(extra["model"], extra["prep"](X))
    cal, z = logit(d["X_cal"]), logit(d["X_val"])
    T = evaluate.fit_temperature(cal, d["y_cal"])
    thr = evaluate.threshold_for(d["y_cal"], evaluate.probs(cal, T))
    p = evaluate.probs(z, T)
    ab = evaluate.abstain(d["y_val"], p, thr)
    row = {**row, **evaluate.metrics(d["y_val"], extra["pred"], z), "ECE": evaluate.reliability(d["y_val"], p)[0],
           "answered": ab["coverage"], "accuracy_when_answered": ab["accepted_accuracy"]}
    extra.update(logits=z, T=T, threshold=thr, name=name)
    record(row, SITE)
    return row, extra

hero("Train models", "Scores here use the validation set. Every run is saved to results/site_runs.csv.")
d = load()
digits = DIGITS
NAMES = [m for m in models.MODELS if m != "CNN ensemble (deeper)"]   # takes too long to train from the website
one, everything = st.tabs(["One model", "All models"])
with one:
    a, b = st.columns(2)
    name = a.selectbox("Model", NAMES, index=NAMES.index("CNN (PyTorch)"))
    n = b.select_slider("Training images", [2000, 5000, 10000, 20000, 50000], 10000)
    spec = models.MODELS[name]
    g, w = st.columns(2)
    g.success("**Good:** " + spec["good"])
    w.warning("**Bad:** " + spec["bad"])
    chosen = best_settings(name)
    params = {}
    with st.expander("Settings"):
        for col, (k, (dv, ch)) in zip(st.columns(len(spec["p"])), spec["p"].items()):
            v = chosen.get(k, dv)
            ch = ch if v in ch else ch + [v]
            params[k] = col.selectbox(k, ch, index=ch.index(v), key=name + k)
    if st.button("Train this model", type="primary"):
        bar = st.progress(0.0, "Training...")
        row, extra = train(name, n, params, bar.progress)
        bar.progress(1.0, "Done and saved")
        st.session_state.last = (row, extra)
    if "last" in st.session_state:
        r, e = st.session_state.last
        st.subheader(f"{r['model']}: {r['verdict']}")
        for col, (label, val) in zip(st.columns(5), [("Accuracy", f"{r['accuracy']:.2%}"), ("Macro F1", f"{r['f1_macro']:.4f}"),
                ("ROC AUC", f"{r['auc_macro']:.4f}"), ("Train time", f"{r['train_s']:.1f} s"), ("Answered", f"{r['answered']:.1%}")]):
            col.metric(label, val)
        st.table(pd.DataFrame({a: [r[f"precision_{a}"], r[f"recall_{a}"], r[f"f1_{a}"]] for a in ["macro", "weighted", "micro"]},
                              index=["Precision", "Recall", "F1"]))
        left, right = st.columns(2)
        with left:
            heat(confusion_matrix(d["y_val"], e["pred"]), digits, digits, "Confusion matrix", "predicted", "true")
        with right:
            roc = []
            for k in range(10):
                fpr, tpr, _ = roc_curve(d["y_val"] == k, e["logits"][:, k])
                roc.append(pd.DataFrame({"false positive rate": fpr, "true positive rate": tpr, "digit": str(k)}))
            chart(px.line(pd.concat(roc), x="false positive rate", y="true positive rate", color="digit",
                          title="ROC curves (zoomed)", range_x=[0, 0.1], range_y=[0.8, 1]), 520)
        if e["history"]:
            h = pd.DataFrame(e["history"])
            left, right = st.columns(2)
            with left: chart(px.line(h, x="epoch", y=["train_acc", "val_acc"], title="Accuracy per epoch"))
            with right: chart(px.line(h, x="epoch", y=["train_loss", "val_loss"], title="Loss per epoch"))
        wrong = np.where(d["y_val"] != e["pred"])[0][:20]
        st.subheader("Examples of mistakes (true → predicted)")
        pictures(d["X_val"][wrong], [f"{d['y_val'][i]} → {e['pred'][i]}" for i in wrong])
with everything:
    n_all = st.select_slider("Training images for each model", [2000, 10000, 20000, 50000], 50000)
    st.write("Trains every model with the settings chosen on validation. With all 50,000 images this can take well over an hour on a laptop.")
    online = os.path.exists("/mount/src")     # Streamlit Community Cloud: too small for this long job
    if online: st.info("Training all models is switched off on the online demo. Run the site on your computer to use it.")
    if st.button("Train all models", type="primary", disabled=online):
        bar, log = st.progress(0.0), st.empty()
        done = []
        for i, m in enumerate(NAMES):
            bar.progress(i / len(NAMES), f"Training {m} ({i + 1} of {len(NAMES)})")
            row, extra = train(m, n_all)
            done.append({k: row[k] for k in ["model", "accuracy", "f1_macro", "auc_macro", "train_s", "predict_s"]})
            log.dataframe(pd.DataFrame(done), hide_index=True)
            if m == "CNN (PyTorch)": st.session_state.last = (row, extra)
        bar.progress(1.0, "All models trained and saved")
    runs = read(SITE)
    if runs is not None:
        st.subheader("Recorded runs on this computer")
        st.dataframe(runs, hide_index=True)
        st.download_button("Download as CSV", runs.to_csv(index=False), "site_runs.csv")

