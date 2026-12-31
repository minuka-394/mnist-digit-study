"""Training time, prediction time and model size."""
from web.common import *
hero("Speed and size", "What does each bit of accuracy cost?")
f = scores()
fast, quick = f.loc[f.train_s.idxmin()], f.loc[f.test_predict_s.idxmin()]
a, b = st.columns(2)
a.metric("Fastest to train", fast.model, f"{fast.train_s:.1f} s", delta_color="off")
b.metric("Fastest to predict", quick.model, f"{quick.test_predict_s:.3f} s", delta_color="off")
bars(f, "train_s", "Training time (s, log)", log=True, fmt=".3g")
bars(f, "test_predict_s", "Time to predict test set (s, log)", log=True, fmt=".3g")
bars(f, "size_mb", "Model size (MB, log)", log=True, fmt=".3g")
g = px.scatter(f, x="train_s", y="accuracy", text="model", log_x=True, title="Accuracy against training time",
               labels={"train_s": "training time (s, log scale)", "accuracy": "test accuracy"})
g.update_traces(textposition="top center", marker_size=13)
chart(g, 650)
st.write("Best choices sit **top-left**: accurate and quick. SVM is a strong trade-off; the CNN ensemble buys the last fraction of a percent with far more time.")
t = f[["model", "accuracy", "train_s", "test_predict_s", "size_mb"]]
t.columns = ["Model", "Accuracy", "Train (s)", "Predict (s)", "Size (MB)"]
st.table(t.set_index("Model").style.format({"Accuracy": "{:.2%}", "Train (s)": "{:.1f}", "Predict (s)": "{:.3f}", "Size (MB)": "{:.2f}"}))
st.caption("These timings come from the two-core machine used for the full experiment, so compare them with each other.")
runs = read(SITE)
if runs is not None:
    st.header("Timed on this computer")
    u = runs.groupby(["model", "train_images"])[["train_s", "predict_s", "accuracy"]].mean().reset_index()
    u.columns = ["Model", "Images", "Train (s)", "Predict (s)", "Validation accuracy"]
    st.table(u.set_index("Model").style.format({"Train (s)": "{:.1f}", "Predict (s)": "{:.3f}", "Validation accuracy": "{:.2%}"}))
