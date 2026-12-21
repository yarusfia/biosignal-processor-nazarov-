"""
prepare_test_data.py — подготовка тестового сигнала для варианта 9.

Скачивает запись 100 базы аритмий MIT-BIH (PhysioNet, fs = 360 Гц), берёт
первые 60 секунд отведения MLII и инвертирует сигнал (умножает на −1),
моделируя ошибочное наложение электродов, при котором зубец R направлен вниз.
Отсчёты сохраняются в test_data/raw_signal.txt в милливольтах, одно число в строке.

Дополнительно сохраняются эталонные R-пики из аннотаций записи
(data_prep/reference_r_peaks.json) для проверки детектора скриптом validate_detector.py.

Запуск (из корня проекта):
    pip install wfdb          # библиотека чтения формата PhysioNet, нужна только этому скрипту
    python data_prep/prepare_test_data.py
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import wfdb

RECORD = "100"
LEAD = "MLII"
FS = 360                    # Гц, частота дискретизации записи MIT-BIH
DURATION_S = 60             # длительность фрагмента, с
BASE_URL = "https://physionet.org/files/mitdb/1.0.0"
# Символы аннотаций, не являющиеся сердечными сокращениями (смена ритма, качества сигнала и т.п.)
NON_BEAT_SYMBOLS = set("+~|[]!")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "mitdb"
TEST_DIR = SCRIPT_DIR.parents[0] / "test_data"   # корень проекта / test_data


def download(record: str) -> None:
    """Загружает файлы записи (.dat, .hea, .atr) в каталог data_prep/mitdb, если их ещё нет."""
    DATA_DIR.mkdir(exist_ok=True)
    for ext in ("dat", "hea", "atr"):
        target = DATA_DIR / f"{record}.{ext}"
        if target.exists():
            continue
        with urllib.request.urlopen(f"{BASE_URL}/{record}.{ext}") as response:
            target.write_bytes(response.read())


def main() -> None:
    download(RECORD)
    record = wfdb.rdrecord(str(DATA_DIR / RECORD), sampfrom=0, sampto=FS * DURATION_S)
    assert record.fs == FS and record.sig_name[0] == LEAD and record.units[0] == "mV"

    upright = record.p_signal[:, 0]        # мВ, нормальная полярность (R вверх)
    inverted = -upright                          # модель ошибочного наложения электродов (R вниз)

    TEST_DIR.mkdir(exist_ok=True)
    np.savetxt(TEST_DIR / "raw_signal.txt", inverted, fmt="%.6f")
    np.savetxt(SCRIPT_DIR / "raw_signal_upright.txt", upright, fmt="%.6f")  # для сравнения, не коммитится

    ann = wfdb.rdann(str(DATA_DIR / RECORD), "atr", sampfrom=0, sampto=FS * DURATION_S)
    r_peaks = sorted(int(s) for s, sym in zip(ann.sample, ann.symbol) if sym not in NON_BEAT_SYMBOLS)
    reference = {"record": RECORD, "lead": LEAD, "fs": FS, "r_peak_samples": r_peaks}
    (SCRIPT_DIR / "reference_r_peaks.json").write_text(json.dumps(reference, indent=2))

    rr = np.diff(r_peaks) / FS
    print(f"Запись {RECORD} ({LEAD}), {DURATION_S} с, fs={FS} Гц: {len(inverted)} отсчётов")
    print(f"  диапазон сигнала: {inverted.min():.3f} … {inverted.max():.3f} мВ")
    print(f"  эталонных R-пиков: {len(r_peaks)}, средняя ЧСС по аннотациям: {60 / rr.mean():.1f} уд/мин")


if __name__ == "__main__":
    main()
