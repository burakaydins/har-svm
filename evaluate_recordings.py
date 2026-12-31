"""Uygulamanın kaydettiği CSV dosyalarında telefon modelini sınar.

Kullanım:
    python evaluate_recordings.py kayitlar/
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import SIZE, extract

NAMES = ["Yürüme", "Merdiven çıkma", "Merdiven inme", "Oturma", "Ayakta durma", "Uzanma"]
MODEL = Path(__file__).parent / "ios/HARCore/Sources/HARCore/Resources/model.json"


def main():
    model = {k: np.array(v) for k, v in json.loads(MODEL.read_text()).items()}
    results = {}
    for path in sorted(Path(sys.argv[1]).glob("*.csv")):
        data = pd.read_csv(path)
        values = data[["ax", "ay", "az", "gx", "gy", "gz"]].to_numpy()
        starts = range(0, len(values) - SIZE + 1, SIZE // 2)
        if not starts:
            print(f"{path.name}: çok kısa, atlandı")
            continue
        x = (extract(np.stack([values[s : s + SIZE] for s in starts])) - model["mean"]) / model["scale"]
        predicted = (x @ model["weights"].T + model["bias"]).argmax(axis=1)
        truth = int(data.label.iloc[0])
        key = (data.position.iloc[0], truth)
        hit, count = results.get(key, (0, 0))
        results[key] = (hit + int((predicted == truth).sum()), count + len(predicted))

    for (position, truth), (hit, count) in sorted(results.items()):
        print(f"{position:4} {NAMES[truth]:16} %{100 * hit / count:5.1f}  ({count} pencere)")


if __name__ == "__main__":
    main()
