# Procedure and reasons

| Step | Choice | Why | Alternative not chosen |
|---|---|---|---|
| Split | 50k train, 5k validation, 5k calibration, 10k official test | A separate set for each decision | Splitting the test file: little training data, breaks the standard partition |
| Stratify | Same digit proportions in each part | Fair comparison | Plain random split may be uneven |
| Normalise | Pixels / 255 | One fixed scale; learns nothing from data | Standardising: many border pixels never change |
| Flatten | 784 values; CNN keeps 28x28 | Classical models need vectors; CNN uses neighbouring pixels | Row/column sums lose shape (see representations.csv) |
| PCA-50 | k-NN, SVM, Naive Bayes, boosting | Faster; fitted on training data only | All 784 pixels: slower |
| No rotation or filtering | MNIST is already size-normalised and centred | Could remove real information | Rotation augmentation: future work |
| Model families | Linear, probabilistic, distance, margin, tree, ensemble, neural | Different assumptions explain different results | Many similar models add little |
| Tuning | Small grid on validation; early stopping | Limits overfitting and underfitting | Tuning on test would leak |
| Metrics | Accuracy, precision, recall, macro/weighted/micro F1, confusion matrix, ROC, AUC | Each shows something different; micro F1 equals accuracy here | Accuracy alone |
| Calibration | Temperature scaling on calibration set | One parameter; keeps the ranking of digits | Isotonic regression: more parameters |
| Abstention | Threshold aiming at 99.5% accuracy on calibration set | "Unsure" can be safer than a wrong answer | Always answering |
| Gaussian noise | Test copies with sigma 0.1-0.4; one CNN also trained with sigma 0.2 copies | Imitates sensor noise | Clean images only |
| Clustering | Image features only: raw, PCA-50, autoencoder | Labels are used only to score afterwards | Using labels to fit would be supervised |
| Cluster count | k = 10 first, then 5-20 | Ten digits is prior knowledge; other k show writing styles | Fixing k without checking |

Limits: one split; clustering uses 10,000 images; calibration and the abstention threshold come from clean images and may fail on noisy ones; earlier trial runs had already scored the test set, but no setting was chosen from test results.

## Added later
| Choice | Why |
|---|---|
| RNN (LSTM, GRU), rows as a sequence | Compare a sequence model with image models |
| QDA, Linear SVM, Extra Trees | Each tests one assumption of a model already tried |
| Autoencoder + classifier | Value of features learned without labels |
| Shift and rotation augmentation | Handwriting varies in position and slant |
| Deskewing, 5-fold cross-validation | Test a preprocessing idea; check the result does not depend on one split |
| HDBSCAN, BIRCH | A density method and a tree method beyond DBSCAN and k-means |
| PCA size study (10-120 components) | Checks the choice of 50: validation accuracy is flat from 30 components upward |
| CNN ensemble: batch normalisation, one-cycle learning rate, rotate/resize/shift and noise on training images, average of 3 networks | Raise accuracy and stay robust: test 99.70% clean, 99.38% at noise sigma 0.3. A version without noise in training fell to 80% at sigma 0.1 | One augmented CNN (99.42% clean, 67% at sigma 0.3) |

Note: these methods were added after the first test-set results had been seen. Their settings were still chosen on validation only.
