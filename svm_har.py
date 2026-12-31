"""UCI HAR veri setinde SVM ile aktivite tanıma.

Kullanım:
    python svm_har.py "UCI HAR Dataset" results
"""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC, LinearSVC

SEED = 42
LABELS = [1, 2, 3, 4, 5, 6]
NAMES = ["Yürüme", "Merdiven Çıkma", "Merdiven İnme", "Oturma", "Ayakta Durma", "Uzanma"]


def load(root):
    names = pd.read_csv(root / "features.txt", sep=r"\s+", header=None)[1]
    # bazı bandsEnergy adları tekrar ediyor, sonek ekleyip ayırıyoruz
    repeat = names.groupby(names).cumcount()
    columns = [n if r == 0 else f"{n}.{r}" for n, r in zip(names, repeat)]
    duplicated_names = int((names.value_counts() > 1).sum())

    parts = {}
    for split in ("train", "test"):
        folder = root / split
        x = pd.read_csv(folder / f"X_{split}.txt", sep=r"\s+", header=None)
        x.columns = columns
        y = np.loadtxt(folder / f"y_{split}.txt", dtype=int)
        subject = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
        parts[split] = (x, y, subject)
    return parts, duplicated_names


def make_model(**params):
    params = {"kernel": "rbf", "C": 100, "gamma": 1e-4, **params}
    return Pipeline([("scaler", StandardScaler()), ("svc", SVC(**params))])


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f}


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def explore(parts, out):
    x_train, y_train, s_train = parts["train"]
    x_test, y_test, s_test = parts["test"]
    x = pd.concat([x_train, x_test], ignore_index=True)
    y = np.concatenate([y_train, y_test])
    subject = np.concatenate([s_train, s_test])

    # sınıf dağılımı
    counts = pd.DataFrame(
        {
            "Eğitim": pd.Series(y_train).value_counts().sort_index(),
            "Test": pd.Series(y_test).value_counts().sort_index(),
        }
    )
    counts.index = NAMES
    ax = counts.plot.bar(figsize=(8, 4), rot=20)
    ax.set_ylabel("Pencere sayısı")
    save(ax.figure, out, "01_sinif_dagilimi.png")

    # denek başına pencere
    per_subject = pd.Series(subject).value_counts().sort_index()
    colors = ["tab:orange" if i in set(s_test) else "tab:blue" for i in per_subject.index]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(per_subject.index.astype(str), per_subject.values, color=colors)
    ax.set_xlabel("Denek (mavi: eğitim, turuncu: test)")
    save(fig, out, "02_denek_dagilimi.png")

    # kutu grafikleri
    chosen = ["tBodyAccMag-mean()", "angle(X,gravityMean)", "tGravityAcc-mean()-X"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, column in zip(axes, chosen):
        sns.boxplot(x=pd.Series(y).map(dict(zip(LABELS, NAMES))), y=x[column], order=NAMES, ax=ax)
        ax.set_title(column)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=60)
    save(fig, out, "03_kutu_grafikleri.png")

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(x.iloc[:, :40].corr(), cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    save(fig, out, "04_korelasyon.png")

    corr = np.abs(np.corrcoef(x.values, rowvar=False))
    upper = corr[np.triu_indices_from(corr, k=1)]
    z = np.abs((x - x.mean()) / x.std())
    outlier_ratio = (z > 3).mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(upper, bins=50)
    axes[0].set_xlabel("|r|")
    axes[1].hist(outlier_ratio, bins=40)
    axes[1].set_xlabel("Öznitelik başına aykırı değer oranı (|z| > 3)")
    save(fig, out, "05_korelasyon_ve_aykiri.png")

    scaled = StandardScaler().fit_transform(x_train)
    pca = PCA(random_state=SEED).fit(scaled)
    ratio = np.cumsum(pca.explained_variance_ratio_)
    points = pca.transform(scaled)[:, :2]
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, name in zip(LABELS, NAMES):
        mask = y_train == label
        ax.scatter(points[mask, 0], points[mask, 1], s=4, alpha=0.5, label=name)
    ax.set_xlabel("1. bileşen")
    ax.set_ylabel("2. bileşen")
    ax.legend(markerscale=3)
    save(fig, out, "06_pca.png")

    selected = [
        "tBodyAcc-mean()-X",
        "tBodyAcc-std()-X",
        "tGravityAcc-mean()-X",
        "tBodyAccMag-mean()",
        "tBodyGyroMag-mean()",
        "fBodyAcc-energy()-X",
        "angle(X,gravityMean)",
        "tBodyAccJerk-std()-X",
    ]
    return {
        "samples": len(x),
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "features": x.shape[1],
        "missing_values": int(x.isna().sum().sum()),
        "duplicated_rows": int(x.duplicated().sum()),
        "pairs_above_095": int((upper > 0.95).sum()),
        "outlier_cell_ratio": float(outlier_ratio.mean()),
        "pca_first_two": pca.explained_variance_ratio_[:2].tolist(),
        "pca_components_95": int(np.searchsorted(ratio, 0.95) + 1),
        "pca_components_99": int(np.searchsorted(ratio, 0.99) + 1),
        "describe": x[selected].describe().T.to_dict(orient="index"),
    }


def search(x, y, groups, out):
    grid = [
        {"svc__kernel": ["linear"], "svc__C": [0.001, 0.01, 0.1, 1, 10]},
        {"svc__kernel": ["rbf"], "svc__C": [1, 10, 100, 1000], "svc__gamma": ["scale", 1e-3, 1e-4, 1e-5]},
        {"svc__kernel": ["poly"], "svc__C": [1, 10], "svc__degree": [2, 3], "svc__gamma": ["scale"]},
    ]
    gs = GridSearchCV(make_model(), grid, cv=GroupKFold(5), scoring="f1_macro", n_jobs=-1, refit=False)
    gs.fit(x, y, groups=groups)
    table = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score")
    table[["params", "mean_test_score", "std_test_score"]].to_csv(out / "izgara_aramasi.csv", index=False)

    rbf = table[(table.param_svc__kernel == "rbf") & (table.param_svc__gamma != "scale")]
    pivot = rbf.pivot_table(
        index=rbf.param_svc__C.astype(float), columns=rbf.param_svc__gamma.astype(float), values="mean_test_score"
    )
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="viridis", ax=ax)
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    save(fig, out, "07_izgara.png")

    best = {}
    for kernel in ("linear", "rbf", "poly"):
        row = table[table.param_svc__kernel == kernel].iloc[0]
        best[kernel] = {
            "params": {k.removeprefix("svc__"): v for k, v in row["params"].items()},
            "cv_f1": float(row.mean_test_score),
        }
    return best


def holdout(parts, best, out):
    x_train, y_train, _ = parts["train"]
    x_test, y_test, _ = parts["test"]
    for info in best.values():
        model = make_model(**info["params"]).fit(x_train, y_train)
        info.update(scores(y_test, model.predict(x_test)))
        info["support_vectors"] = int(model["svc"].n_support_.sum())

    # nihai model test sonucuna göre değil, çapraz geçerleme skoruna göre seçiliyor
    chosen = max(best, key=lambda k: best[k]["cv_f1"])
    model = make_model(**best[chosen]["params"]).fit(x_train, y_train)
    pred = model.predict(x_test)
    report = classification_report(y_test, pred, target_names=NAMES, output_dict=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, norm, fmt in zip(axes, (None, "true"), ("d", ".2f")):
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=NAMES, normalize=norm, values_format=fmt,
            xticks_rotation=45, ax=ax, colorbar=False, cmap="Blues",
        )
    save(fig, out, "08_karmasiklik_matrisi.png")

    decision = model.decision_function(x_test)
    truth = label_binarize(y_test, classes=LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    aucs, aps = {}, {}
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(truth[:, i], decision[:, i])
        prec, rec, _ = precision_recall_curve(truth[:, i], decision[:, i])
        aucs[name] = auc(fpr, tpr)
        aps[name] = average_precision_score(truth[:, i], decision[:, i])
        axes[0].plot(fpr, tpr, label=f"{name} ({aucs[name]:.4f})")
        axes[1].plot(rec, prec, label=f"{name} ({aps[name]:.4f})")
    fpr, tpr, _ = roc_curve(truth.ravel(), decision.ravel())
    axes[0].set_title("ROC (bire karşı hepsi)")
    axes[1].set_title("Precision-Recall")
    for ax in axes:
        ax.legend(loc="lower center")
    save(fig, out, "09_roc_pr.png")

    return model, {
        "kernel": chosen,
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "per_class": {n: report[n] for n in NAMES},
        "auc": aucs,
        "ap": aps,
        "micro_auc": auc(fpr, tpr),
        **scores(y_test, pred),
    }


def cross_validate(x, y, groups, out):
    scenarios = {
        "B_stratified": StratifiedKFold(10, shuffle=True, random_state=SEED).split(x, y),
        "C_group": GroupKFold(10).split(x, y, groups),
    }
    results, folds_acc = {}, {}
    for name, splits in scenarios.items():
        folds, pooled_true, pooled_pred = [], [], []
        for train, test in splits:
            model = make_model().fit(x.iloc[train], y[train])
            pred = model.predict(x.iloc[test])
            folds.append(scores(y[test], pred))
            pooled_true.extend(y[test])
            pooled_pred.extend(pred)
        frame = pd.DataFrame(folds)
        folds_acc[name] = frame.accuracy.values
        results[name] = {
            "mean": frame.mean().to_dict(),
            "std": frame.std(ddof=0).to_dict(),
            "min_accuracy": frame.accuracy.min(),
            "max_accuracy": frame.accuracy.max(),
            "confusion_matrix": confusion_matrix(pooled_true, pooled_pred).tolist(),
        }

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(list(folds_acc.values()), tick_labels=["B: rastgele", "C: denek gruplu"])
    ax.set_ylabel("Doğruluk")
    save(fig, out, "10_senaryolar.png")

    ConfusionMatrixDisplay(
        np.array(results["B_stratified"]["confusion_matrix"]), display_labels=NAMES
    ).plot(xticks_rotation=45, cmap="Blues", colorbar=False)
    save(plt.gcf(), out, "11_senaryo_b_matrisi.png")
    return results


def preprocessing(parts):
    x_train, y_train, _ = parts["train"]
    x_test, y_test, _ = parts["test"]

    corr = np.abs(np.corrcoef(x_train.values, rowvar=False))
    drop = np.where((np.triu(corr, k=1) > 0.95).any(axis=0))[0]
    kept = x_train.columns.delete(drop)

    svc = lambda: SVC(kernel="rbf", C=100, gamma=1e-4)
    variants = {
        "olceksiz": (Pipeline([("svc", svc())]), x_train.columns),
        "standart": (make_model(), x_train.columns),
        "korelasyon_filtresi": (make_model(), kept),
        "pca_95": (
            Pipeline([("scaler", StandardScaler()), ("pca", PCA(0.95, random_state=SEED)), ("svc", svc())]),
            x_train.columns,
        ),
    }
    results = {}
    for name, (model, columns) in variants.items():
        start = time.perf_counter()
        model.fit(x_train[columns], y_train)
        fit_time = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(x_test[columns])
        predict_time = time.perf_counter() - start
        features = model["pca"].n_components_ if name == "pca_95" else len(columns)
        results[name] = {
            "features": int(features),
            "fit_seconds": fit_time,
            "predict_seconds": predict_time,
            **scores(y_test, pred),
        }
    return results


def learning_and_importance(parts, out):
    x_train, y_train, _ = parts["train"]
    x_test, y_test, _ = parts["test"]

    curve = []
    for fraction in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        if fraction < 1:
            x, _, y, _ = train_test_split(
                x_train, y_train, train_size=fraction, stratify=y_train, random_state=SEED
            )
        else:
            x, y = x_train, y_train
        model = make_model().fit(x, y)
        curve.append((len(x), model.score(x, y), model.score(x_test, y_test)))
    sizes, train_acc, test_acc = zip(*curve)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, train_acc, "o-", label="Eğitim")
    ax.plot(sizes, test_acc, "o-", label="Test")
    ax.set_xlabel("Eğitim örneği")
    ax.set_ylabel("Doğruluk")
    ax.legend()
    save(fig, out, "12_ogrenme_egrisi.png")

    scaled = StandardScaler().fit_transform(x_train)
    linear = LinearSVC(C=0.01, random_state=SEED, max_iter=20000).fit(scaled, y_train)
    weight = pd.Series(np.abs(linear.coef_).mean(axis=0), index=x_train.columns)
    top = weight.nlargest(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index[::-1], top.values[::-1])
    ax.set_xlabel("Ortalama |ağırlık|")
    save(fig, out, "13_oznitelik_onemi.png")

    return {
        "learning_curve": [{"samples": n, "train": a, "test": b} for n, a, b in curve],
        "top_features": top.to_dict(),
    }


def main():
    if len(sys.argv) != 3:
        sys.exit('kullanım: python svm_har.py "UCI HAR Dataset" results')
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)

    parts, duplicated_names = load(root)
    x_train, y_train, s_train = parts["train"]
    x_test, y_test, s_test = parts["test"]

    results = {"data": explore(parts, out)}
    results["data"]["duplicated_feature_names"] = duplicated_names

    best = search(x_train, y_train, s_train, out)
    model, results["final"] = holdout(parts, best, out)
    results["kernels"] = best

    x = pd.concat([x_train, x_test], ignore_index=True)
    y = np.concatenate([y_train, y_test])
    groups = np.concatenate([s_train, s_test])
    results["cross_validation"] = cross_validate(x, y, groups, out)
    results["preprocessing"] = preprocessing(parts)
    results.update(learning_and_importance(parts, out))

    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float))
    print(f"test doğruluğu: {results['final']['accuracy']:.4f}  ->  {out}/results.json")


if __name__ == "__main__":
    main()
