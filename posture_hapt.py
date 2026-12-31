"""Oturma / ayakta durma karışıklığı için deney: duruş geçişlerini takip etmek.

HAPT veri setinin kesintisiz kayıtlarında iki yaklaşım karşılaştırılır:
  1) her pencereyi tek başına sınıflandırmak
  2) geçişleri (otur -> kalk vb.) de öğrenip son bilinen duruşu hatırlamak

Kullanım:
    python posture_hapt.py "HAPT klasörü"
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from features import SIZE, extract

TEST_SUBJECTS = {2, 4, 9, 10, 12, 13, 18, 20, 24}  # UCI HAR ile aynı ayrım
STEP = SIZE // 2
WALKING, UPSTAIRS, DOWNSTAIRS, SITTING, STANDING, LAYING = 1, 2, 3, 4, 5, 6
# geçiş sınıfı -> geçiş bitince beklenen duruş
AFTER = {7: SITTING, 8: STANDING, 9: LAYING, 10: SITTING, 11: LAYING, 12: STANDING}


def load(root):
    labels = np.loadtxt(root / "RawData" / "labels.txt", dtype=int)
    sessions = []
    for exp, user in sorted({(r[0], r[1]) for r in labels}):
        name = f"exp{exp:02d}_user{user:02d}.txt"
        acc = np.loadtxt(root / "RawData" / f"acc_{name}")
        gyro = np.loadtxt(root / "RawData" / f"gyro_{name}")
        stream = np.hstack([acc, gyro])
        truth = np.zeros(len(stream), dtype=int)
        for _, _, activity, start, end in labels[labels[:, 0] == exp]:
            truth[start - 1 : end] = activity
        windows, y = [], []
        for start in range(0, len(stream) - SIZE + 1, STEP):
            counts = np.bincount(truth[start : start + SIZE], minlength=13)
            label = counts[1:].argmax() + 1
            windows.append(stream[start : start + SIZE])
            # yarısından azı etiketli pencereler skora katılmıyor (0)
            y.append(label if counts[label] >= SIZE // 2 else 0)
        sessions.append((user, extract(np.stack(windows)), np.array(y)))
    return sessions


def track(predictions):
    """Son bilinen duruşu hatırlar; yalnızca geçmişe bakar."""
    posture, out = None, []
    for p in predictions:
        if p in AFTER:
            posture = AFTER[p]
        elif p in (WALKING, UPSTAIRS, DOWNSTAIRS):
            posture = STANDING  # yürüyen biri ayaktadır
        elif p == LAYING:
            posture = LAYING
        elif p in (SITTING, STANDING) and posture in (SITTING, STANDING):
            p = posture
        elif p in (SITTING, STANDING):
            posture = p
        out.append(p)
    return np.array(out)


def main():
    sessions = load(Path(sys.argv[1]))
    train = [s for s in sessions if s[0] not in TEST_SUBJECTS]
    test = [s for s in sessions if s[0] in TEST_SUBJECTS]
    x = np.vstack([f[y > 0] for _, f, y in train])
    labels = np.concatenate([y[y > 0] for _, _, y in train])
    model = make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=50000, random_state=42))
    model.fit(x, labels)

    raw = [model.predict(f) for _, f, _ in test]
    truth = np.concatenate([y for _, _, y in test])
    static = np.isin(truth, (SITTING, STANDING))

    def report(predictions):
        p = np.concatenate(predictions)
        matrix = confusion_matrix(truth[static], p[static], labels=list(range(1, 13)))
        basic = np.isin(truth, range(1, 7))
        return {
            "six_class_accuracy": accuracy_score(truth[basic], p[basic]),
            "sit_stand_accuracy": accuracy_score(truth[static], p[static]),
            "sit_as_stand": int(matrix[3, 4]),
            "stand_as_sit": int(matrix[4, 3]),
        }

    results = {"window_by_window": report(raw), "with_posture_memory": report([track(p) for p in raw])}
    out = Path(__file__).parent / "results" / "posture_hapt.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
