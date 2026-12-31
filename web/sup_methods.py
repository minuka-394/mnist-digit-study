from web.common import *
hero("Supervised learning: what was done", "Models learn from images together with their correct digit.")
st.info("Train on 50,000 → choose settings on 5,000 validation → calibrate on 5,000 → report on 10,000 test images.")
f = read("final_supervised")
if f is not None:
    with st.expander("All models at a glance: good, bad, and is it good enough?"):
        t = f.sort_values("accuracy", ascending=False)
        st.table(pd.DataFrame({"Model": t.model, "Test": [f"{v:.2%}" for v in t.accuracy],
                               "Good": [models.MODELS[m]["good"] for m in t.model],
                               "Bad": [models.MODELS[m]["bad"] for m in t.model],
                               "Verdict": list(t.verdict)}).set_index("Model"))
        st.caption("Rule used (on validation accuracy): 97% or more is good enough, 93% to 97% acceptable, below that not good enough.")
name = st.selectbox("Pick a model to read about", list(models.MODELS))
s = models.MODELS[name]
a, b = st.columns(2)
a.subheader("What it does"); a.write(s["what"]); a.subheader("Why it was tried"); a.write(s["why"])
b.success("**Good:** " + s["good"]); b.warning("**Bad:** " + s["bad"])
if f is not None and name in set(f.model):
    r = f.set_index("model").loc[name]
    st.info(f"**Is it good enough for MNIST?** {r.verdict}. Test accuracy {r.accuracy:.2%}, "
            f"about {round((1 - r.accuracy) * 10000)} mistakes in 10,000.")

@st.cache_resource(show_spinner="Fitting on 10,000 training images...")
def small(name):
    d = load()
    return models.run(name, d, best_settings(name), 10000)[1]

if name == "Logistic Regression" and st.toggle("Show what it learned"):
    w = small(name)["model"].coef_.reshape(10, 28, 28)
    top = np.abs(w).max()
    chart(px.imshow(w, facet_col=0, facet_col_wrap=5, color_continuous_scale="RdBu_r", zmin=-top, zmax=top,
                    title="Pixel weights: red for, blue against")
          .for_each_annotation(lambda a: a.update(text="digit " + a.text.split("=")[1]))
          .update_xaxes(visible=False).update_yaxes(visible=False), 460)
if name == "k-NN" and st.toggle("Show the neighbours it votes with"):
    d = load(); e = small(name)
    i = st.number_input("Validation image number", 0, len(d["X_val"]) - 1, 0)
    _, near = e["model"].kneighbors(e["prep"](d["X_val"][i:i + 1]))
    near = near[0]
    pictures(np.vstack([d["X_val"][i:i + 1], d["X_train"][near]]),
             [f"asked: {d['y_val'][i]}"] + [f"neighbour: {d['y_train'][j]}" for j in near])

tune = read("tuning")
if tune is not None and name in set(tune.model):
    st.subheader("Settings tried (scored on validation)")
    st.dataframe(tune[tune.model == name][["settings", "train_acc", "val_acc", "train_s"]], hide_index=True)
st.subheader("Its code: " + models.SOURCE[name])
st.code(open(models.SOURCE[name], encoding="utf-8").read(), language="python")
