"""Helpers shared by all pages: loading, styling, charts."""
import ast, datetime, os
import numpy as np, pandas as pd, streamlit as st, plotly.express as px
from ml import data, models, evaluate

DIGITS = [str(i) for i in range(10)]
SITE, SITE_C = "results/site_runs.csv", "results/site_clustering.csv"

CSS = """<style>
@keyframes rise {from{opacity:0;transform:translateY(18px)} to{opacity:1;transform:none}}
@keyframes flow {0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%}}
.block-container{padding:2rem 1.2rem;max-width:1250px}
[data-testid="stSidebar"][aria-expanded="true"]{min-width:285px!important;max-width:285px!important}
.block-container [data-testid="stElementContainer"]{animation:rise .5s ease both}
.journey{display:flex;flex-wrap:wrap;gap:14px;margin-bottom:10px}
.journey>div{flex:1 1 190px;background:#fff;border-left:6px solid #6d28d9;border-radius:14px;padding:14px 16px;
      box-shadow:0 4px 14px #6d28d914;animation:rise .6s ease both;transition:transform .25s}
.journey>div:hover{transform:translateY(-6px)}
[data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] *{white-space:normal!important;overflow:visible!important}
[data-testid="stMetricValue"]{font-size:1.8rem}
.hero{border-radius:20px;padding:28px 34px;margin-bottom:18px;color:#fff;
      background:linear-gradient(120deg,#4c1d95,#6d28d9,#0369a1);background-size:220% 220%;animation:flow 12s ease infinite}
.hero h1{color:#fff;margin:0;padding:0;font-size:2.3rem}
.hero p{margin:.4rem 0 0;font-size:1.15rem;opacity:.95}
[data-testid="stMetric"]{background:#fff;border:1px solid #ddd6fe;border-radius:16px;padding:14px 18px;transition:.25s}
[data-testid="stMetric"]:hover{transform:translateY(-5px);box-shadow:0 10px 24px #6d28d926}
button[data-baseweb="tab"] p{font-size:1.1rem;font-weight:700}
[data-baseweb="tab-list"]{flex-wrap:wrap}
[role="tablist"]{flex-wrap:wrap!important;overflow:visible!important;height:auto!important;row-gap:4px}
[data-testid="stTable"]{overflow-x:auto}
[data-testid="stTable"] :is(td,th){font-size:.82rem;padding:.3rem .35rem!important}
@media (prefers-reduced-motion: reduce){*{animation:none!important;transition:none!important}}
</style>"""

def style(): st.markdown(CSS, unsafe_allow_html=True)

def hero(title, text):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading MNIST...")
def load():                      # one shared copy (saves memory); read-only so no page can change it
    d = data.load()
    for a in d.values(): a.flags.writeable = False
    return d

def read(name):
    path = name if name.endswith(".csv") else f"results/{name}.csv"
    return pd.read_csv(path) if os.path.exists(path) else None

def figure(name, caption=None):
    path = f"results/figures/{name}.png"
    if os.path.exists(path): st.image(path, caption=caption)

def record(row, path):
    row = {"time": datetime.datetime.now().strftime("%H:%M:%S"), **row}
    old = read(path)
    new = pd.DataFrame([row])
    pd.concat([old, new] if old is not None else [new]).to_csv(path, index=False)

def chart(fig, height=440):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=55, b=10), font_size=17, title_font_size=21)
    st.plotly_chart(fig)

def heat(m, x, y, title, xl, yl):
    chart(px.imshow(m, text_auto=True, x=x, y=y, color_continuous_scale="Purples", title=title,
                    labels=dict(x=xl, y=yl)).update_xaxes(dtick=1).update_yaxes(dtick=1), 540)

def pictures(X, titles, cols=10):
    for s in range(0, len(X), cols):
        for col, img, t in zip(st.columns(cols), X[s:s + cols], titles[s:s + cols]):
            col.image(img.reshape(28, 28), caption=t, width=80, clamp=True)

def best_settings(name):
    """Settings chosen on validation in the full experiment."""
    final = read("final_supervised")
    if final is not None and name in set(final.model):
        return ast.literal_eval(final.set_index("model").settings[name])
    return {k: v[0] for k, v in models.MODELS[name]["p"].items()}

def scores():
    """Test-set scores of every model, best validation accuracy first."""
    f = read("final_supervised")
    if f is None: st.info("Run run_all.py first."); st.stop()
    return f.sort_values("val_acc", ascending=False)

def bars(df, x, title, log=False, zoom=None, fmt=None):
    """Horizontal bars, largest on top: model names stay readable."""
    fig = px.bar(df.sort_values(x), x=x, y="model", orientation="h", title=title, log_x=log, range_x=zoom,
                 text_auto=fmt or False)
    fig.update_yaxes(title=None); fig.update_xaxes(title=None)
    chart(fig, 110 + 30 * len(df))
