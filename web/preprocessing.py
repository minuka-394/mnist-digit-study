from web.common import *
from ml import preprocessing
hero("Preprocessing", "What happens to an image before a model sees it.")
d = load()
t1, t2, t3, t4 = st.tabs(["Steps", "See the effect", "Which helped?", "PCA and noise"])
with t1:
    st.table(pd.DataFrame([
        ("1. Check", "Shapes, range, no test image inside training", "Prevents leakage"),
        ("2. Scale", "Pixels / 255", "Same range for every pixel; learns nothing from data"),
        ("3. Split", "50k train, 5k validation, 5k calibration, 10k test, stratified", "A separate set for each decision"),
        ("4. Shape", "Flat 784 values; CNN keeps 28x28; RNN reads 28 rows", "Each model type needs its own shape"),
        ("5. PCA-50", "Some models only; fitted on training data", "Faster, with no leakage")],
        columns=["Step", "What", "Why"]).set_index("Step"))
with t2:
    i = st.number_input("Training image number", 0, 49999, 7)
    x = d["X_train"][i:i + 1]
    names = ["Scaled 0-1 (used)", "Binary (1 bit)", "Deskewed"]
    for col, n in zip(st.columns(3), names):
        col.image(preprocessing.STEPS[n](x)[0].reshape(28, 28), caption=n, width=240, clamp=True)
with t3:
    t = read("preprocessing")
    if t is not None:
        chart(px.bar(t, x="preprocessing", y="val_acc", color="model", barmode="group", range_y=[0.7, 1],
                     title="Validation accuracy after each preprocessing (10,000 training images)"))
        st.dataframe(t.pivot(index="preprocessing", columns="model", values="val_acc"))
with t4:
    from sklearn.decomposition import PCA
    v = np.cumsum(PCA(150, random_state=42).fit(d["X_train"][:10000]).explained_variance_ratio_)
    chart(px.line(x=np.arange(1, 151), y=v, title=f"PCA keeps {v[49]:.0%} of the variation with 50 components",
                  labels={"x": "components", "y": "variation kept"}))
    r = read("pca_study")
    if r is not None:
        st.subheader("How many components? (checked on validation)")
        t = r.rename(columns={"variance": "variation kept", "knn": "k-NN", "svm": "SVM (RBF)", "kmeans_ARI": "k-means ARI"})
        chart(px.line(t, x="components", y=["k-NN", "SVM (RBF)"], markers=True, title="Validation accuracy by number of components"))
        st.table(t.set_index("components").style.format("{:.3f}"))
        st.write("Accuracy rises quickly up to about 30 components and then stays flat or falls slightly, so 50 is a safe choice. "
                 "k-means ARI was highest at 20, so the best number depends on the task.")
    st.subheader("Gaussian noise (used to test robustness)")
    s = st.slider("Noise sigma", 0.0, 0.6, 0.2, 0.05)
    pictures(evaluate.add_noise(d["X_train"][:10], s), DIGITS)
