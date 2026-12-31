from web.common import *
hero("Input data", "MNIST: 28 x 28 grey images of handwritten digits.")
d = load()
for col, (k, label) in zip(st.columns(4), [("y_train", "Training"), ("y_val", "Validation"), ("y_cal", "Calibration"), ("y_test", "Test")]):
    col.metric(label, f"{len(d[k]):,}")
t1, t2, t3, t4 = st.tabs(["Show the dataset", "Digit counts", "Pixels as numbers", "Data check"])
with t1:
    a, b, c = st.columns(3)
    which = a.selectbox("Part", ["train", "val", "cal", "test"])
    digit = b.selectbox("Digit", ["all"] + DIGITS)
    page = c.number_input("Page", 1, 500, 1)
    X, y = d["X_" + which], d["y_" + which]
    idx = np.arange(len(y)) if digit == "all" else np.where(y == int(digit))[0]
    idx = idx[(page - 1) * 60: page * 60]
    pictures(X[idx], [f"{y[i]}  (#{i})" for i in idx])
with t2:
    counts = pd.concat([pd.DataFrame({"digit": d[k].astype(str), "set": s}) for k, s in
                        [("y_train", "train"), ("y_val", "validation"), ("y_cal", "calibration"), ("y_test", "test")]])
    chart(px.histogram(counts, x="digit", color="set", barmode="group", category_orders={"digit": DIGITS}))
    st.subheader("Mean image of each digit")
    pictures(np.array([d["X_train"][d["y_train"] == i].mean(0) for i in range(10)]), DIGITS)
with t3:
    i = st.number_input("Training image number", 0, len(d["y_train"]) - 1, 0)
    m = (d["X_train"][i].reshape(28, 28) * 255).round().astype(int)
    chart(px.imshow(m, color_continuous_scale="gray", title=f"Label {d['y_train'][i]}: hover to read each pixel"), 600)

@st.cache_data(show_spinner="Checking every image...")
def check():
    d = load()
    X = np.vstack([d[k] for k in ["X_train", "X_val", "X_cal"]])
    y = np.concatenate([d[k] for k in ["y_train", "y_val", "y_cal"]])
    T = d["X_test"]
    rows = [r.tobytes() for r in X]
    seen = set(rows)
    counts = np.bincount(y, minlength=10)
    return [("Image size", f"{X.shape[1]} values = 28 x 28", "Every image has the same size"),
            ("Missing values", int(np.isnan(X).sum() + np.isnan(T).sum()), "Nothing to fill in"),
            ("Pixel range after scaling", f"{min(X.min(), T.min()):.0f} to {max(X.max(), T.max()):.0f}", "No impossible values"),
            ("Labels found", ", ".join(str(v) for v in np.unique(y)), "Only the ten digits"),
            ("Blank images", int((X.max(1) == 0).sum() + (T.max(1) == 0).sum()), "No empty pictures"),
            ("Repeated images in the 60,000", len(rows) - len(seen), "No copy can sit in two parts"),
            ("Test images also in the 60,000", sum(r.tobytes() in seen for r in T), "No leakage into the test set"),
            ("Smallest and largest digit class", f"{counts.min():,} and {counts.max():,}", "Roughly balanced, so accuracy is meaningful"),
            ("Border pixels that are always zero", int((X.max(0) == 0).sum()), "Why pixels are not standardised one by one")]

with t4:
    st.table(pd.DataFrame([(a, str(b), c) for a, b, c in check()], columns=["Check", "Result", "What it means"]).set_index("Check"))
    st.write("**Cleaning:** no image was removed or filtered. MNIST is already size-normalised and centred, "
             "and hard-to-read digits are part of the problem. **Rotation:** slant correction (deskewing) and "
             "small random rotations were tested on the Preprocessing and training pages.")
