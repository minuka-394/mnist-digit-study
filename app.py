"""Website entry point. Each page is its own file in the web/ folder.
Run:  streamlit run app.py"""
import streamlit as st
from web import common

st.set_page_config(page_title="MNIST Study", page_icon="🔢", layout="wide", initial_sidebar_state=280)
common.style()
P = lambda f, t, i: st.Page(f"web/{f}.py", title=t, icon=i, default=f == "overview")
st.navigation({
    "Start": [P("overview", "Project overview", "🏠")],
    "1 · Data": [P("data", "Input data", "🖼️"), P("preprocessing", "Preprocessing", "🧼")],
    "2 · Supervised": [P("sup_methods", "What was done", "🧠"), P("sup_train", "Train models", "⚙️"),
                       P("an_scores", "Accuracy, precision, recall", "📊"),
                       P("an_roc", "ROC curves and AUC", "📈"), P("an_confusion", "Confusion and each digit", "🔢"),
                       P("an_speed", "Speed and size", "⏱️"), P("an_repeat", "Training several times", "🔁"),
                       P("an_robust", "Noise and confidence", "🌫️")],
    "3 · Unsupervised": [P("unsup_methods", "What was done", "🧩"), P("unsup_analysis", "Analysis", "🔍")],
    "4 · Wrap up": [P("compare", "Final comparison", "🏆"), P("try_digit", "Try a digit", "✍️"),
                    P("checks", "What else could be tuned", "🔧"), P("reasons", "Why these choices", "📝"),
                    P("code_guide", "Code guide", "💻")],
}).run()
