"""Ham pencereden öznitelik çıkarma.

ios/HARCore/Sources/HARCore/Features.swift bu dosyanın birebir karşılığı.
Birinde bir şey değişirse diğerinde de değişmeli (testler bunu yakalar).

Girdi: (pencere sayısı, 128, 6) -> ivme x, y, z (g, yerçekimi dahil) ve jiroskop x, y, z (rad/sn).
"""

import numpy as np

RATE = 50
SIZE = 128
# frekans bantları, DFT kutu aralıkları (1 kutu = 50/128 Hz)
BANDS = [(1, 8), (8, 21), (21, 65)]


def _series(windows):
    acc, gyro = windows[..., :3], windows[..., 3:]
    body = acc - acc.mean(axis=1, keepdims=True)
    jerk = np.diff(acc, axis=1, prepend=acc[:, :1])
    return [
        *(acc[..., i] for i in range(3)),
        *(gyro[..., i] for i in range(3)),
        np.linalg.norm(body, axis=2),
        np.linalg.norm(gyro, axis=2),
        np.linalg.norm(jerk, axis=2),
    ]


def _stats(x):
    mean = x.mean(axis=1, keepdims=True)
    centered = x - mean
    ordered = np.sort(x, axis=1)
    power = np.abs(np.fft.rfft(centered, axis=1)) ** 2 / SIZE
    power[:, 0] = 0
    total = power.sum(axis=1)
    share = power / (total[:, None] + 1e-12)
    return [
        mean[:, 0],
        np.sqrt((centered**2).mean(axis=1)),
        np.abs(centered).mean(axis=1),
        ordered[:, 0],
        ordered[:, -1],
        ordered[:, 96] - ordered[:, 32],
        (x**2).mean(axis=1),
        *(power[:, a:b].sum(axis=1) for a, b in BANDS),
        # tepe frekans ve spektral entropi; hareketsiz pencerede anlamsız ama zararsız
        power.argmax(axis=1) * RATE / SIZE,
        -(share * np.log(share + 1e-12)).sum(axis=1),
    ]


def _correlation(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / (np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1)) + 1e-12)


def extract(windows):
    series = _series(windows)
    columns = [value for x in series for value in _stats(x)]
    for first in (0, 3):  # ivme eksenleri, sonra jiroskop eksenleri
        for i, j in ((0, 1), (0, 2), (1, 2)):
            columns.append(_correlation(series[first + i], series[first + j]))
    gravity = windows[..., :3].mean(axis=1)
    gravity = gravity / (np.linalg.norm(gravity, axis=1, keepdims=True) + 1e-12)
    columns.extend(gravity[:, i] for i in range(3))
    return np.column_stack(columns)
