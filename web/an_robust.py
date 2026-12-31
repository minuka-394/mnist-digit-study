"""Noise, calibration, abstention, cross-validation, strengths and weaknesses."""
from web.common import *
hero("Noise and confidence", "Do the models survive noisy images, and do they know when they are unsure?")
nz = read("noise")
if nz is not None:
    g = px.line(nz, x="sigma", y="accuracy", color="model", markers=True, title="Accuracy as Gaussian noise grows")
    g.update_layout(legend=dict(orientation="h", y=-0.2, title=None))
    chart(g, 600)
for title, file, text in [("Calibration", "calibration", "Does '90% sure' mean right 90% of the time? A lower ECE is better."),
                          ("Abstention (saying 'unsure')", "abstention", "The model may refuse to answer when its confidence is low.")]:
    t = read(file)
    if t is not None:
        st.header(title); st.write(text); st.dataframe(t, hide_index=True)
m = st.selectbox("Reliability diagram of", list(scores().model))
figure("reliability_" + m.split(" (")[0].replace(" ", "_").replace(":", ""))
cv = read("crossval")
if cv is not None:
    st.header("Cross-validation")
    g = px.bar(cv, x="model", y="mean", error_y="std", range_y=[0.85, 1], title="5-fold, 10,000 training images")
    chart(g)
    st.dataframe(cv, hide_index=True)
st.header("Good and bad of each model")
st.table(pd.DataFrame([{"model": m, "good": v["good"], "bad": v["bad"]} for m, v in models.MODELS.items()]).set_index("model"))
