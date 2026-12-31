# Handwritten digit recognition on MNIST

A comparison of 19 supervised classifiers and several clustering methods, with a website that explains every step.

| Result (10,000 official test images) | Value |
|---|---|
| Best classifier: ensemble of three CNNs | 99.70% accuracy |
| Same ensemble with Gaussian noise, sigma 0.3 | 99.38% accuracy |
| Best clustering: Spectral on PCA-50 (10,000 training images) | ARI 0.568 |

The CNN ensemble was added after earlier test results had been seen; its design was checked on validation images.

**To run the website** (Windows): double-click `start_app.bat` (tested with Python 3.14; the first run
downloads the libraries). On other systems: `pip install -r requirements.txt`, then `streamlit run app.py`.
To repeat every experiment, run `python run_all.py`, then `python analysis_data.py`, then `python add_ensemble.py`.
The website itself needs none of these: the results and the best model are already saved in results/.

See PROJECT_GUIDE.md for which file does what. Each classifier has its own file in ml/models/.

Splits: 50,000 train, 5,000 validation, 5,000 calibration, 10,000 official test.
The abstention threshold targets 99.5% accuracy on the calibration set.
Verdict rule (our own): accuracy >= 97% good enough, >= 93% acceptable.
The UMAP figure was made once with umap-learn and is not rebuilt by run_all.py.

The data for the ROC, per-digit, epoch and training-size charts is rebuilt with `python analysis_data.py` (after run_all.py).

cluster_test.py: clusters fitted on training images, then scored on unseen test images.

pca_study.py: effect of the number of PCA components (validation only).
errors_figure.py: draws the test mistakes of the saved best model.
REFERENCES.md: sources and acknowledgement.
add_ensemble.py: trains the best model (CNN ensemble), adds its scores and saves it (about 45 minutes on 2 CPU cores).
