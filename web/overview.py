from web.common import *
hero("Recognising handwritten digits", "Which methods classify digits best, and can clustering find them without labels?")
f, u = read("final_supervised"), read("final_unsupervised")
if f is not None and u is not None:
    best, cl = f.loc[f.val_acc.idxmax()], u.loc[u.ARI.idxmax()]
    a, b = st.columns(2)
    c, e = st.columns(2)
    a.metric("Best classifier", f"{best.accuracy:.2%}"); a.caption(best.model)
    b.metric("Best clustering (ARI)", f"{cl.ARI:.3f}"); b.caption(f"{cl.method}, {cl.features}")
    c.metric("Classifiers", len(f)); c.caption("supervised")
    e.metric("Clustering methods", u.method.nunique()); e.caption("unsupervised")
st.header("The journey")
steps = [("🖼️ Data", "70,000 images of digits 0-9"), ("🧼 Preprocess", "Check, scale, split"),
         ("🧠 Learn", "With labels and without"), ("📊 Analyse", "Accuracy, errors, speed, noise"),
         ("🏆 Decide", "What works and why")]
st.markdown('<div class="journey">' + "".join(f'<div style="animation-delay:{n*.15}s"><b>{h}</b><br>{t}</div>'
            for n, (h, t) in enumerate(steps)) + '</div>', unsafe_allow_html=True)
st.caption("Use the menu on the left. It follows these steps in order.")
