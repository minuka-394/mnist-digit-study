from web.common import *
hero("Final comparison", "Supervised and unsupervised results, kept separate because they are scored differently.")
f, u = read("final_supervised"), read("final_unsupervised")
if f is None or u is None: st.info("Run run_all.py first."); st.stop()
st.header("Supervised ranking (test accuracy)")
s = f.sort_values("accuracy")
chart(px.bar(s, x="accuracy", y="model", orientation="h", range_x=[0.8, 1], text_auto=".2%"), 660)
st.header("Unsupervised ranking (ARI, 1 = perfect)")
u = u.assign(name=u.method + " · " + u.features).sort_values("ARI").tail(10)
chart(px.bar(u, x="ARI", y="name", orientation="h", text_auto=".3f"), 520)

st.header("Which is best? It depends on the goal")
noisy = read("noise")
noisy = noisy[noisy.sigma == 0.3]
rows = [("Highest accuracy", f.loc[f.val_acc.idxmax()].model, f"{f.loc[f.val_acc.idxmax()].accuracy:.2%} on test")]
rows.append(("Fastest to train", f.loc[f.train_s.idxmin()].model, f"{f.train_s.min():.1f} s"))
rows.append(("Fastest to predict 10,000 images", f.loc[f.test_predict_s.idxmin()].model, f"{f.test_predict_s.min()*1000:.0f} ms"))
rows.append(("Smallest model", f.loc[f.size_mb.idxmin()].model, f"{f.size_mb.min()*1000:.0f} KB"))
rows.append(("Best with strong noise (sigma 0.3)", noisy.loc[noisy.accuracy.idxmax()].model, f"{noisy.accuracy.max():.2%}"))
st.table(pd.DataFrame(rows, columns=["Goal", "Model", "Value"]).set_index("Goal"))

st.header("How classification and clustering relate")
c = read("confusion")
pairs = c[(c.model == f.loc[f.val_acc.idxmax()].model) & (c.true != c.predicted)].nlargest(3, "count")
st.write("The clusters mix 4 with 9 and 3 with 5 and 8, because these have similar shapes. A classifier sees the labels, "
         "so it can learn the small strokes that separate them. The best classifier's most common mistakes are: "
         + ", ".join(f"{a} read as {b} ({n})" for a, b, n in zip(pairs.true, pairs.predicted, pairs["count"])) + ".")

st.header("Results we did not expect")
st.markdown("""
- CNN + augmentation is very accurate on clean images, but at noise sigma 0.3 it falls to 67%, below the plain CNN (90%). Shifts and rotations do not teach it about noise.
- A first version of the CNN ensemble, trained without noise, fell to 80% at noise sigma 0.1. Adding noise to half of the training images fixed this (99.38% even at sigma 0.3) and clean test accuracy stayed at 99.70%.
- Autoencoder features gave k-means a better silhouette but a worse ARI than raw pixels: tidy groups are not necessarily digit groups.
- Extra Trees needs about 500 MB, far more than the CNN (under 1 MB), and is less accurate.
""")

st.header("Conclusions")
best = f.loc[f.val_acc.idxmax()]
good = f[f.val_acc >= 0.97].sort_values("val_acc", ascending=False)
st.markdown(f"""
- **Best classifier:** {best.model}, {best.accuracy:.2%} on the test set.
- **Good enough for this dataset** (97% or more on validation): {", ".join(good.model)}.
- **Why the best ones win:** they use neighbouring pixels (CNN) or curved boundaries (SVM, k-NN); linear models cannot.
- **Clustering:** the best ARI is {u.ARI.max():.3f}. Groups follow writing shape, so similar digits mix. It cannot replace labelled training here.
""")
st.subheader("Limitations")
st.markdown("""
- One data split; clustering uses 10,000 images.
- MNIST digits are centred and clean, so results do not carry over directly to photos or your own handwriting.
- Confidence and the "unsure" threshold were fitted on clean images.
- Training times depend on the computer used.
""")
st.subheader("Future work")
st.markdown("""
- Try a harder dataset with the same pipeline (Fashion-MNIST, EMNIST).
- Larger tuning grids.
- Stronger features for clustering (convolutional autoencoder).
""")
