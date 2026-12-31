"""What was done without labels, with a live k-means animation and a place to run methods."""
from sklearn.cluster import kmeans_plusplus
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from ml import clustering
from web.common import *

hero("Unsupervised learning: what was done", "Methods see only the images. Labels are used afterwards, to score.")
d = load()
t1, t2, t3 = st.tabs(["Methods", "Watch k-means learn", "Run it here"])
with t1:
    st.write("Feature types: **raw pixels**, **PCA-50** and **autoencoder codes** (a network that learns to redraw images).")
    st.table(pd.DataFrame([{"method": m, "good": v[0], "bad": v[1]} for m, v in clustering.INFO.items()]).set_index("method"))
with t2:
    Z = PCA(2, random_state=42).fit_transform(d["X_train"][:800])
    C = kmeans_plusplus(Z, 10, random_state=1)[0]
    frames = []
    for step in range(12):
        lab = ((Z[:, None] - C[None]) ** 2).sum(2).argmin(1)
        frames.append(pd.DataFrame(dict(x=Z[:, 0], y=Z[:, 1], cluster=lab.astype(str), step=step)))
        C = np.array([Z[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(10)])
    chart(px.scatter(pd.concat(frames), x="x", y="y", color="cluster", animation_frame="step",
                     category_orders={"cluster": DIGITS}, title="Press play: points change cluster as centres move"), 600)
    st.caption("A 2-D view of 800 images, for illustration only; the reported results use more dimensions.")
with t3:
    a, b, c, e = st.columns(4)
    method = a.selectbox("Method", list(clustering.INFO))
    rep = b.selectbox("Features", ["PCA-50", "Raw pixels", "Autoencoder"])
    k = c.number_input("Clusters k", 2, 30, 10)
    n = e.select_slider("Images", [2000, 5000, 10000], 10000)
    one, every = st.columns(2)
    run_one = one.button("Run this method", type="primary")
    run_all = every.button("Run all methods on these features")
    if run_one or run_all:
        X, y = d["X_train"][:n], d["y_train"][:n]
        with st.spinner("Clustering..."):
            Z = clustering.features(X, rep)
            for m in (list(clustering.INFO) if run_all else [method]):
                row, lab = clustering.cluster(m, Z, int(k))
                row = {"features": rep, **row, **clustering.external_scores(y, lab)}
                record(row, SITE_C)
                if m == method:
                    st.session_state.clast = (row, lab, TSNE(2, random_state=42, init="pca").fit_transform(Z[:2000]), y)
    if "clast" in st.session_state:
        row, lab, E, y = st.session_state.clast
        for col, (label, key) in zip(st.columns(4), [("ARI", "ARI"), ("NMI", "NMI"), ("Silhouette", "silhouette"), ("Clusters found", "clusters")]):
            col.metric(label, row[key] if key == "clusters" else f"{row.get(key, float('nan')):.3f}")
        a, b = st.columns(2)
        with a: chart(px.scatter(x=E[:, 0], y=E[:, 1], color=y[:len(E)].astype(str), category_orders={"color": DIGITS}, title="t-SNE: true digits"))
        with b: chart(px.scatter(x=E[:, 0], y=E[:, 1], color=lab[:len(E)].astype(str), title="t-SNE: clusters"))
        mix = pd.crosstab(pd.Series(lab), pd.Series(y))
        heat(mix.values, [str(v) for v in mix.columns], [str(v) for v in mix.index], "What is inside each cluster", "true digit", "cluster")
    runs = read(SITE_C)
    if runs is not None: st.subheader("Recorded runs"); st.dataframe(runs, hide_index=True)
