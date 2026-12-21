"""
signal_processor.py — ядро обработки сигнала.

Содержит только «чистые» функции вычислений: модули веб-фреймворка
(FastAPI, Flask) сюда не импортируются.
"""
import numpy as np


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Полосовой фильтр Бесселя 4-го порядка (0.5–45 Гц) — минимизация искажений формы волны."""
    filtered_data = raw_data.copy()
    # ----------------------------------------------------
    # МЕСТО ДЛЯ КОДА (SciPy / NumPy алгоритмы)
    # ----------------------------------------------------
    return filtered_data


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    """Индексы R-пиков инвертированного сигнала ЭКГ (зубец R направлен вниз)."""
    event_indices: list[int] = []
    # ----------------------------------------------------
    # МЕСТО ДЛЯ КОДА (поиск пиков)
    # ----------------------------------------------------
    return event_indices


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    """Средняя ЧСС и дисперсия амплитуд пиков."""
    features = {
        "mean_amplitude": float(np.mean(filtered_data)),
        "std_amplitude": float(np.std(filtered_data)),
    }
    # ----------------------------------------------------
    # МЕСТО ДЛЯ КОДА
    # ----------------------------------------------------
    return features


def process_biosignal(raw_signal_list: list, fs: float = 250.0) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)
    filtered_np = filter_signal(raw_np, fs)      # Этап 1: очистка от шумов
    events = detect_events(filtered_np, fs)      # Этап 2: поиск событий
    features = extract_features(filtered_np, events, fs)  # Этап 3: расчёт признаков
    return {"raw_signal": raw_np.tolist(),
            "filtered_signal": filtered_np.tolist(),
            "detected_events": events,
            "calculated_features": features}
