# Breast-Cancer-Project
Pipeline di classificazione (benigno/maligno) sul dataset clinico Breast Cancer Wisconsin (Diagnostic).

## Struttura
```
data/data.csv            dataset (569 pazienti, 30 feature), non versionato
notebooks/common.py      caricamento dati, split, CV e metriche condivisi
notebooks/01_preprocessing.ipynb   2.1 dataset, 2.2 preprocessing
notebooks/02_knn.ipynb             2.3 modello 1: KNN
notebooks/03_modello2.ipynb        2.3 modello 2
notebooks/04_ensemble.ipynb        2.3 Voting + Bagging
notebooks/05_valutazione.ipynb     2.4 metriche e grafici, 2.5 discussione
notebooks/06_bonus.ipynb           2.6 SHAP / UMAP
models/                  modelli salvati (joblib), non versionato
```

## Dati
Il dataset non è nel repository: ognuno deve avere il proprio `data/data.csv` (Breast Cancer Wisconsin Diagnostic, Kaggle/UCI).

## Ordine di esecuzione
01 → 02 e 03 (indipendenti) → 04 → 05 → 06.
02 e 03 salvano i modelli in `models/`, che vengono caricati da 04, 05 e 06.

## Regole comuni
1. I dati si prendono **solo** da `get_split()` di `common.py` (80/20, stratificato, `random_state=42`): tutti usano gli stessi pazienti di train e di test.
2. Il tuning degli iperparametri si fa **solo** con cross-validation sul train (`get_cv()`, metrica `SCORING`). Il test set serve per la valutazione finale in 05.
3. Ogni modello è una `Pipeline` sklearn (`StandardScaler` + modello), così lo scaler viene adattato solo sui dati di training di ogni fold.
4. Le variabili hanno un prefisso per notebook (`knn_`, `m2_`, `ens_`, ...) per poter unire i notebook senza conflitti.
