from web.common import *
hero("What else could be tuned", "Settings already covered, and ideas that could still be added.")
st.success("**Yes.** Training again with a different random seed shows how much the result moves. Report the average "
           "and the spread. Never pick the luckiest run using the test set.")
r = read("repeated_runs")
if r is not None:
    g = r.groupby("model").val_acc.agg(["mean", "std", "min", "max", "count"]).reset_index()
    chart(px.strip(r, x="model", y="val_acc", title="Each dot is one run with a different seed"))
    st.dataframe(g, hide_index=True)
st.header("Already covered")
st.write("Hyperparameter search on validation · early stopping · cross-validation · data augmentation · "
         "noise training · deskewing · calibration · abstention · batch normalisation · learning-rate schedule · ensemble")
st.header("Could still be added")
st.table(pd.DataFrame([("Wider search", "More values of learning rate, batch size, layers", "Small gain, much time"),
    ("HOG features", "Edge-direction features for SVM", "Often helps classical models")],
    columns=["Idea", "What", "Expected"]).set_index("Idea"))
