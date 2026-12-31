"""Draw a digit, upload one, or take a validation image, and see what a model says."""
import base64, io
from PIL import Image
from ml import preprocessing
from web.common import *
from ml.models.cnn_ensemble import WEIGHTS, load_saved

hero("Try a digit", "Draw with the mouse or finger, upload a picture, or pick a validation image.")

PAD = st.components.v2.component(
    "digit_pad",
    html='<canvas width="280" height="280"></canvas><br><button>Clear</button>',
    css="""canvas{max-width:100%;height:auto;background:#000;border-radius:14px;touch-action:none;cursor:crosshair}
button{margin-top:8px;font-size:1rem;padding:6px 22px;border-radius:8px;border:1px solid #6d28d9;cursor:pointer}""",
    js="""export default function ({ parentElement, setStateValue }) {
  const c = parentElement.querySelector("canvas"), g = c.getContext("2d");
  let down = false;
  const at = e => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height]; };
  c.onpointerdown = e => { down = true; c.setPointerCapture(e.pointerId); g.strokeStyle = "#fff"; g.lineWidth = 22;
    g.lineCap = g.lineJoin = "round"; const [x, y] = at(e); g.beginPath(); g.moveTo(x, y); g.lineTo(x + 0.1, y); g.stroke(); };
  c.onpointermove = e => { if (!down) return; g.lineTo(...at(e)); g.stroke(); };
  c.onpointerup = () => { if (!down) return; down = false; setStateValue("png", c.toDataURL("image/png")); };
  parentElement.querySelector("button").onclick = () => { g.clearRect(0, 0, c.width, c.height); setStateValue("png", ""); };
}""")

@st.cache_resource(show_spinner="Training the model once (about a minute for the CNN)...")
def quick(name, n):
    d = load()
    row, e = models.run(name, d, best_settings(name), n)
    logit = lambda X: models.logits(e["model"], e["prep"](X))
    cal = logit(d["X_cal"])
    T = evaluate.fit_temperature(cal, d["y_cal"])
    e.update(name=name, T=T, threshold=evaluate.threshold_for(d["y_cal"], evaluate.probs(cal, T)), val_acc=row["val_acc"])
    return e

@st.cache_resource(show_spinner="Loading the saved ensemble...")
def saved():
    model = load_saved()
    name = "CNN ensemble (deeper)"
    return dict(model=model, prep=lambda X: X, name=name,
                T=read("calibration").set_index("model").temperature[name],
                threshold=read("abstention").set_index("model").threshold[name])

d = load()
CHOICES = {"CNN (10,000 images)": ("CNN (PyTorch)", 10000), "MLP (20,000 images)": ("MLP (PyTorch)", 20000),
           "k-NN (20,000 images)": ("k-NN", 20000)}
if os.path.exists(WEIGHTS): CHOICES = {"Best: CNN ensemble (saved, all training images)": "saved", **CHOICES}
if "last" in st.session_state: CHOICES = {"The model you trained last": None, **CHOICES}
pick = st.selectbox("Model", list(CHOICES))
source = st.radio("Image", ["Draw it", "Upload a picture", "Validation image"], horizontal=True)

left, right = st.columns([1, 2])
x, truth = None, None
with left:
    if source == "Draw it":
        png = PAD(key="pad", on_png_change=lambda: None).get("png")
        if png:
            rgba = np.asarray(Image.open(io.BytesIO(base64.b64decode(png.split(",")[1]))).convert("RGBA"))
            x = preprocessing.to_mnist(rgba[:, :, 0].astype("float32") * (rgba[:, :, 3] / 255))
    elif source == "Upload a picture":
        up = st.file_uploader("A single digit on a plain background", type=["png", "jpg", "jpeg"])
        if up: x = preprocessing.to_mnist(np.asarray(Image.open(up).convert("L")))
    else:
        i = st.number_input("Validation image number", 0, len(d["X_val"]) - 1, 0)
        x, truth = d["X_val"][i], d["y_val"][i]
    sigma = st.slider("Add Gaussian noise", 0.0, 0.6, 0.0, 0.05)

if x is None or not x.any():
    with right: st.info("Draw or upload a digit to get a prediction.")
else:
    c = CHOICES[pick]
    e = st.session_state.last[1] if c is None else saved() if c == "saved" else quick(*c)
    x = evaluate.add_noise(x.reshape(1, 784), sigma)
    with left: st.image(x.reshape(28, 28), width=200, clamp=True, caption="What the model sees (28 x 28)")
    with right:
        p = evaluate.probs(models.logits(e["model"], e["prep"](x)), e["T"])[0]
        sure = p.max() >= e["threshold"]
        st.metric("Prediction", str(p.argmax()) if sure else f"Unsure (best guess {p.argmax()})")
        st.caption(f"{e['name']}, confidence {p.max():.1%}" + (f", true digit {truth}" if truth is not None else ""))
        chart(px.bar(x=DIGITS, y=p, labels={"x": "digit", "y": "calibrated probability"}))
    st.caption("Your own handwriting differs from MNIST, so accuracy here can be lower than the test-set score.")
