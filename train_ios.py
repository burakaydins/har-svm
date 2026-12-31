"""iPhone'da çalışacak küçük modeli eğitir ve Swift tarafına aktarır.

Kullanım:
    python train_ios.py "UCI HAR Dataset"
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from features import extract

HERE = Path(__file__).parent
CORE = HERE / "ios" / "HARCore"
CHANNELS = ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]


def load(root, split):
    folder = root / split
    windows = np.stack(
        [np.loadtxt(folder / "Inertial Signals" / f"{c}_{split}.txt") for c in CHANNELS], axis=2
    )
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int)
    subject = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    return windows, y, subject


def smooth(decision, subject, k):
    """Son k pencerenin karar skorlarını ortalar (yalnızca geçmişe bakar)."""
    out = np.empty_like(decision)
    start = 0
    for i in range(len(decision)):
        if i and subject[i] != subject[i - 1]:
            start = i
        out[i] = decision[max(start, i - k + 1) : i + 1].mean(axis=0)
    return out


def main():
    root = Path(sys.argv[1])
    w_train, y_train, s_train = load(root, "train")
    w_test, y_test, s_test = load(root, "test")
    x_train, x_test = extract(w_train), extract(w_test)
    cv = GroupKFold(5)

    search = GridSearchCV(
        make_pipeline(StandardScaler(), LinearSVC(max_iter=50000, random_state=42)),
        {"linearsvc__C": [0.001, 0.01, 0.1, 1]},
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    search.fit(x_train, y_train, groups=s_train)
    model = search.best_estimator_
    scaler, svm = model[0], model[1]
    pred = model.predict(x_test)

    # karşılaştırma için: aynı özniteliklerle RBF
    rbf = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")).fit(x_train, y_train)

    # yumuşatma penceresi yalnızca eğitim kümesinde seçiliyor
    train_decision = cross_val_predict(
        model, x_train, y_train, groups=s_train, cv=cv, method="decision_function"
    )
    candidates = {
        k: accuracy_score(y_train, svm.classes_[smooth(train_decision, s_train, k).argmax(1)])
        for k in (1, 2, 3, 4, 5)
    }
    k = max(candidates, key=candidates.get)
    smoothed = svm.classes_[smooth(model.decision_function(x_test), s_test, k).argmax(1)]

    def report(p):
        matrix = confusion_matrix(y_test, p)
        return {
            "accuracy": accuracy_score(y_test, p),
            "f1": f1_score(y_test, p, average="macro"),
            "sit_as_stand": int(matrix[3, 4]),
            "stand_as_sit": int(matrix[4, 3]),
        }

    results = {
        "features": x_train.shape[1],
        "C": search.best_params_["linearsvc__C"],
        "cv_f1": search.best_score_,
        "linear": report(pred),
        "rbf_reference": report(rbf.predict(x_test)),
        "smoothing_cv": candidates,
        "smoothing_k": k,
        "linear_smoothed": report(smoothed),
    }
    (HERE / "results" / "ios_model.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    resources = CORE / "Sources" / "HARCore" / "Resources"
    resources.mkdir(parents=True, exist_ok=True)
    (resources / "model.json").write_text(
        json.dumps(
            {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "weights": svm.coef_.tolist(),
                "bias": svm.intercept_.tolist(),
                "smoothing": k,
            }
        )
    )

    # Swift testi: her sınıftan test pencereleri, Python'un öznitelikleri ve skorları
    picks = np.concatenate([np.where(y_test == c)[0][10:14] for c in range(1, 7)])
    fixtures = [
        {
            "window": w_test[i].tolist(),
            "features": x_test[i].tolist(),
            "scores": model.decision_function(x_test[i : i + 1])[0].tolist(),
            "label": int(y_test[i]) - 1,
        }
        for i in picks
    ]
    tests = CORE / "Tests" / "HARCoreTests" / "Resources"
    tests.mkdir(parents=True, exist_ok=True)
    (tests / "fixtures.json").write_text(json.dumps(fixtures))
    (resources / "demo.json").write_text(
        json.dumps([np.round(f["window"], 6).tolist() for f in fixtures])
    )


if __name__ == "__main__":
    main()
