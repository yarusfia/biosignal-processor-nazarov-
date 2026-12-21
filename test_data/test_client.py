"""
test_client.py — клиент автоматического тестирования API и визуализации.

Отправляет POST-запрос с файлом test_data/raw_signal.txt на локальный сервер,
выводит рассчитанные признаки и строит два графика:
    plot_raw.png      — исходный (инвертированный) сигнал ЭКГ;
    plot_filtered.png — сигнал после фильтра Бесселя 0.5–45 Гц с метками R-пиков.

Запуск (сервер должен быть запущен):  python test_data/test_client.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import requests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR.parent))
from config import FS_TEST  # noqa: E402

BASE_URL = "http://127.0.0.1:8000"
FILE_PATH = TEST_DIR / "raw_signal.txt"

plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    with open(FILE_PATH, "rb") as f:
        response = requests.post(
            f"{BASE_URL}/analyze",
            files={"file": (FILE_PATH.name, f, "text/plain")},
            params={"fs": FS_TEST},
        )
    response.raise_for_status()
    data = response.json()

    features = data["calculated_features"]
    events = data["detected_events"]
    print(f"status={data['status']}  fs={data['fs']}  отсчётов={len(data['raw_signal'])}")
    print(f"R-пиков: {features['total_beats']} | средняя ЧСС: {features['mean_hr_bpm']} уд/мин")
    print(f"дисперсия амплитуд пиков: {features['peak_amplitude_dispersion']} мВ² | СКО: {features['peak_amplitude_std']} мВ")

    raw = np.array(data["raw_signal"])
    filtered = np.array(data["filtered_signal"])
    t = np.arange(len(raw)) / FS_TEST

    # График 1 — исходный инвертированный сигнал
    plt.figure(figsize=(12, 4))
    plt.plot(t, raw, lw=0.5, color="0.35")
    plt.title("Исходный инвертированный сигнал ЭКГ (запись 100 MIT-BIH, 60 с)")
    plt.xlabel("Время, с")
    plt.ylabel("мВ")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(TEST_DIR / "plot_raw.png", dpi=150)
    plt.close()

    # График 2 — сигнал после фильтра Бесселя с метками R-пиков
    plt.figure(figsize=(12, 4))
    plt.plot(t, filtered, lw=0.6, color="tab:blue", label="Фильтр Бесселя 4-го порядка, 0.5–45 Гц")
    if events:
        plt.scatter([i / FS_TEST for i in events], [filtered[i] for i in events],
                    color="red", s=18, zorder=5, label="Обнаруженные R-пики")
    plt.title("Сигнал после фильтрации с метками R-пиков (зубец R направлен вниз)")
    plt.xlabel("Время, с")
    plt.ylabel("мВ")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(TEST_DIR / "plot_filtered.png", dpi=150)
    plt.close()
    print("Графики сохранены: plot_raw.png, plot_filtered.png")


if __name__ == "__main__":
    main()
