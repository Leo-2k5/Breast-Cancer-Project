"""
Funzioni e costanti condivise da tutti i notebook del progetto.

Scopo: garantire che TUTTI i notebook usino gli stessi dati, lo stesso split
train/test, la stessa cross-validation e le stesse metriche. Così i risultati
dei diversi modelli sono direttamente confrontabili.

Uso tipico in un notebook:
    from common import get_split, get_cv, evaluate, SCORING, RANDOM_STATE
    X_train, X_test, y_train, y_test = get_split()

Nota: qui NON si fa nessuna standardizzazione. Lo scaler va inserito dentro
la Pipeline di ogni modello, così viene adattato (fit) solo sui dati di
training di ogni fold e si evita il data leakage.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

# Seme fisso per la riproducibilità (split, CV, modelli con componenti casuali)
RANDOM_STATE = 42

# Percorso del dataset, calcolato rispetto a questo file: funziona da qualsiasi
# cartella venga lanciato il notebook
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data.csv"

# Cartella dove i notebook dei modelli salvano i modelli addestrati (joblib)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Metrica usata da GridSearchCV per scegliere gli iperparametri.
# F1 sulla classe positiva (1 = maligno): bilancia precision e recall ed è
# più informativa dell'accuracy con classi sbilanciate (~63% B, ~37% M).
SCORING = "f1"

# Proporzione del test set
TEST_SIZE = 0.2


def load_data():
    """Legge il CSV e restituisce feature X (DataFrame) e target y (Series).

    - rimuove la colonna 'id' (identificativo, nessuna informazione utile)
    - rimuove eventuali colonne completamente vuote (es. 'Unnamed: 32' nella
      versione Kaggle del dataset)
    - codifica la diagnosi: B (benigno) = 0, M (maligno) = 1
    """
    df = pd.read_csv(DATA_PATH)

    df = df.drop(columns=["id"], errors="ignore")
    df = df.dropna(axis=1, how="all")

    y = df["diagnosis"].map({"B": 0, "M": 1})
    X = df.drop(columns=["diagnosis"])
    return X, y


def get_split():
    """Split train/test 80/20 stratificato e riproducibile.

    stratify=y mantiene la stessa proporzione di benigni/maligni in train e
    test. Restituisce X_train, X_test, y_train, y_test.
    """
    X, y = load_data()
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def get_cv(n_splits=5):
    """Cross-validation stratificata da usare in GridSearchCV / cross_val_score."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def evaluate(model, X_test, y_test, name="modello"):
    """Calcola le metriche di classificazione su un modello già addestrato.

    Restituisce un dizionario con le stesse chiavi per tutti i modelli, così
    in 05_valutazione si possono mettere in un'unica tabella con
    pd.DataFrame([evaluate(m1, ...), evaluate(m2, ...)]).
    """
    y_pred = model.predict(X_test)
    results = {
        "modello": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }
    # La ROC-AUC richiede le probabilità (o un punteggio continuo)
    if hasattr(model, "predict_proba"):
        results["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    elif hasattr(model, "decision_function"):
        results["roc_auc"] = roc_auc_score(y_test, model.decision_function(X_test))
    return results
