from web.common import *
hero("Unsupervised analysis", "How well do the groups match the real digits?")
u = read("final_unsupervised")
if u is None: st.info("Run run_all.py first."); st.stop()
u = u.sort_values("ARI", ascending=False)
t1, t2, t3, t4, t5 = st.tabs(["Scores", "Pictures", "Choosing k and DBSCAN radius", "k-means with a few names", "Unseen images"])
with t1:
    metric = st.radio("Score", ["ARI", "NMI", "silhouette", "seconds"], horizontal=True)
    chart(px.bar(u, x="method", y=metric, color="features", barmode="group"))
    st.dataframe(u, hide_index=True)
with t2:
    m = read("cluster_digits")
    if m is not None:
        m = m.set_index("cluster")
        best = u[u.noise < 0.2].iloc[0]
        st.subheader(f"Cluster sizes and digits inside each cluster ({best['method']}, {best.features})")
        size, top = m.sum(axis=1), m.max(axis=1)
        chart(px.bar(x=m.index.astype(str), y=size, text_auto=True, title="Images in each cluster",
                     labels={"x": "cluster", "y": "images"}), 360)
        t = m.copy()
        t["size"], t["main digit"], t["purity"] = size, m.idxmax(axis=1), (top / size).map("{:.0%}".format)
        st.table(t)
        st.write("Columns 0 to 9 count the true digits in each cluster. Digits with a clear shape get their own cluster; "
                 "4 and 9 share one, 1 is split over several, and 3, 5 and 8 are mixed.")
    for n in ["cluster_tsne", "cluster_umap", "cluster_heatmap", "cluster_examples"]: figure(n)
with t3:
    figure("cluster_k_choice")
    e = read("dbscan_eps")
    if e is not None:
        st.subheader("DBSCAN is very sensitive to its radius"); st.dataframe(e, hide_index=True)
with t4:
    km = read("kmeans_classifier")
    if km is not None:
        chart(px.line(km, x="clusters", y="val_acc", markers=True, title="Cluster first, then name each cluster by its majority digit"))
        st.write("Here labels are used only to name the clusters. More clusters capture more writing styles.")
with t5:
    c = read("clustering_test")
    if c is not None:
        st.write("Each method is fitted on 10,000 training images, then puts the 10,000 **test** images into its clusters. "
                 "Only methods that can place new images are shown. No setting was chosen from these scores.")
        chart(px.bar(c, x="method", y="test_ARI", color="features", barmode="group", title="ARI on the test images"))
        st.dataframe(c, hide_index=True)
