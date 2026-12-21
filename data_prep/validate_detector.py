"""
validate_detector.py — проверка детектора R-пиков на тестовом сигнале.

Сравнивает индексы, найденные signal_processor.detect_events, с эталонными
R-пиками из аннотаций MIT-BIH (допуск 150 мс) и печатает чувствительность (Se),
положительную прогностическую ценность (PPV) и рассчитанные признаки.

Запуск (из корня проекта):
    python data_prep/validate_detector.py
"""
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import FS_TEST                      # noqa: E402
from signal_processor import process_biosignal  # noqa: E402

TOLERANCE_S = 0.15   # допуск совпадения пика с эталоном, с


def count_matches(detected: list, reference: list, tol_samples: int) -> int:
    """Число эталонных пиков, для которых найден единственный ближайший обнаруженный пик."""
    matched = 0
    used = set()
    for ref in reference:
        for i, det in enumerate(detected):
            if i not in used and abs(det - ref) <= tol_samples:
                used.add(i)
                matched += 1
                break
    return matched


def main() -> None:
    raw = np.loadtxt(PROJECT_DIR / "test_data" / "raw_signal.txt")
    result = process_biosignal(raw.tolist(), fs=FS_TEST)
    detected = result["detected_events"]
    features = result["calculated_features"]

    reference = json.loads((Path(__file__).resolve().parent / "reference_r_peaks.json").read_text())
    ref_peaks = reference["r_peak_samples"]
    tp = count_matches(detected, ref_peaks, int(round(TOLERANCE_S * FS_TEST)))
    sensitivity = tp / len(ref_peaks)
    ppv = tp / len(detected) if detected else 0.0

    print(f"Эталонных R-пиков: {len(ref_peaks)}; обнаружено: {len(detected)}; совпало (±{TOLERANCE_S:g} с): {tp}")
    print(f"Чувствительность Se = {sensitivity:.4f}; PPV = {ppv:.4f}")
    print("Признаки:")
    for key, value in features.items():
        print(f"  {key:28s} = {value}")


if __name__ == "__main__":
    main()
