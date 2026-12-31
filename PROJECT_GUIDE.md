| Part | File to open in VS Code | Website page |
|---|---|---|
| 1. Input data | `step1_data.py`, `ml/data.py` | Input data |
| 2. Preprocessing | `step2_preprocessing.py`, `ml/preprocessing.py` | Preprocessing |
| 3. Supervised learning | `step3_supervised.py`, one file per model in `ml/models/`, networks in `ml/nets.py` | What was done, Train models |
| 4. Supervised analysis | `step4_supervised_analysis.py`, `ml/evaluate.py`, `analysis_data.py` | the six analysis pages (`web/an_*.py`) |
| 5. Unsupervised learning | `step5_unsupervised.py`, `ml/clustering.py` | What was done |
| 6. Unsupervised analysis | `step6_unsupervised_analysis.py` | Analysis |
| Extra studies | `extra_experiments.py` | several |
| Reproduce everything | `run_all.py` | - |
| Website | `app.py`, one file per page in `web/` | - |

**Open in VS Code:** File → Open Folder → `mnist_project`. Choose the interpreter in `.venv`.
Press **F5** and pick a step, or click **Run Cell** above any `# %%` line.
