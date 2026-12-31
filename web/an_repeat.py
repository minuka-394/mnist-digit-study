"""What happens when a model is trained several times, for longer, or on more images."""
from web.common import *
hero("Training several times", "New random seeds, more epochs, more images: how does accuracy change?")
st.success("**Training again is fine.** A new random seed changes the start weights and the image order. Report the average "
           "and the spread, and never pick the luckiest run using the test set.")

st.header("1 · Same model, different seeds")
r = read("repeated_runs")
if r is not None:
    g = px.line(r.astype({"seed": str}), x="seed", y="val_acc", color="model", markers=True,
                title="Validation accuracy of each run")
    g.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
    chart(g)
    t = r.groupby("model").val_acc.agg(["mean", "std", "min", "max", "count"])
    t.columns = ["Average", "Spread (std)", "Worst", "Best", "Runs"]
    st.table(t.style.format({"Average": "{:.2%}", "Spread (std)": "{:.2%}", "Worst": "{:.2%}", "Best": "{:.2%}"}))

st.header("2 · Try it yourself")
a, b, c = st.columns(3)
names = [m for m in models.MODELS if m != "CNN ensemble (deeper)"]
name = a.selectbox("Model", names, index=names.index("MLP (PyTorch)"))
n = b.select_slider("Training images", [2000, 5000, 10000, 20000], 5000)
times = c.select_slider("Times to train", [2, 3, 5, 8], 3)
if st.button("Train it several times", type="primary"):
    d, bar, rows = load(), st.progress(0.0, "Training..."), []
    for s in range(1, times + 1):
        row, _ = models.run(name, d, best_settings(name), n, seed=s)
        rows.append({"run": str(s), "validation accuracy": row["val_acc"], "train_s": row["train_s"]})
        bar.progress(s / times, f"Run {s} of {times} done")
    st.session_state.again = (name, n, pd.DataFrame(rows))
if "again" in st.session_state:
    name_, n_, t = st.session_state.again
    v = t["validation accuracy"]
    a, b = st.columns(2)
    a.metric("Average", f"{v.mean():.2%}"); b.metric("Spread (std)", f"{v.std():.2%}")
    chart(px.line(t, x="run", y="validation accuracy", markers=True, title=f"{name_}, {n_:,} images"))
    if v.std() == 0: st.info("No change: this method has no random part, so it gives the same model every time.")

st.header("3 · More passes over the data (epochs)")
h = read("history")
if h is not None:
    m = st.selectbox("Network", list(h.model.unique()), index=list(h.model.unique()).index("CNN (PyTorch)"))
    d = h[h.model == m]
    for cols, title in [(["train_acc", "val_acc"], "Accuracy after each epoch"), (["train_loss", "val_loss"], "Loss after each epoch")]:
        g = px.line(d, x="epoch", y=cols, markers=True, title=f"{m}: {title.lower()}")
        g.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
        chart(g)
    st.write("When validation stops improving while training keeps improving, the network starts to overfit. "
             "**Early stopping** keeps the best epoch.")

st.header("4 · More training images")
s = read("size_curve")
if s is not None:
    g = px.line(s, x="images", y="val_acc", color="model", markers=True, title="Learning curve: validation accuracy",
                labels={"val_acc": "validation accuracy", "images": "training images"})
    g.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
    chart(g, 560)
    t = s.pivot(index="model", columns="images", values="val_acc")
    st.table(t.style.format("{:.2%}"))
runs = read(SITE)
if runs is not None:
    st.header("5 · Every run recorded on this computer")
    st.dataframe(runs[["time", "model", "train_images", "accuracy", "f1_macro", "auc_macro", "train_s"]], hide_index=True)
