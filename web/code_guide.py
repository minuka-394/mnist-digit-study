from web.common import *
hero("Code guide", "Every part of the project has its own file. Open the folder in VS Code to run them.")
st.markdown(open("PROJECT_GUIDE.md", encoding="utf-8").read())
files = [f for f in sorted(os.listdir(".")) if f.endswith(".py")] + \
        [f"{p}/{f}" for p in ["ml", "ml/models", "web"] for f in sorted(os.listdir(p)) if f.endswith(".py")]
pick = st.selectbox("Read a file", files)
st.code(open(pick, encoding="utf-8").read(), language="python")
