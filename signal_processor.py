"""
signal_processor.py — ядро обработки сигнала (вариант 9).

Содержит только «чистые» функции вычислений: модули веб-фреймворка
(FastAPI, Flask) сюда не импортируются. Все параметры — в config.py.

Конвейер process_biosignal:
    1. filter_signal    — полосовой фильтр Бесселя 4-го порядка (0.5–45 Гц);
    2. detect_events     — индексы R-пиков инвертированного сигнала ЭКГ;
    3. extract_features — средняя ЧСС и дисперсия амплитуд пиков.
"""
import numpy as np
from scipy.signal import bessel, find_peaks, sosfiltfilt

from config import (
    BANDPASS_HIGH,
    BANDPASS_LOW,
    BESSEL_ORDER,
    MIN_PEAK_DISTANCE_SEC,
    PEAK_AMP_RATIO,
    PEAK_PROM_RATIO,
)


def design_bandpass_bessel(fs: float) -> np.ndarray:
    """Коэффициенты полосового фильтра Бесселя в виде каскадов second-order sections.

    Частоты среза задаются в герцах, нормирование к частоте Найквиста
    (fн = fc / (fs / 2)) выполняет scipy при передаче fs.
    """
    return bessel(BESSEL_ORDER, [BANDPASS_LOW, BANDPASS_HIGH], btype="band", output="sos", fs=fs)


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Полосовой фильтр Бесселя 4-го порядка (0.5–45 Гц) для минимизации искажений формы волны.

    Фильтр Бесселя обладает максимально плоской групповой задержкой, т.е. почти
    линейной фазочастотной характеристикой: все спектральные составляющие
    QRS-комплекса задерживаются одинаково, и форма зубцов сохраняется.
    Фильтрация выполняется в прямом и обратном направлении (sosfiltfilt),
    поэтому суммарный фазовый сдвиг равен нулю и R-пики не смещаются по времени.
    """
    sos = design_bandpass_bessel(fs)
    # Минимальная длина сигнала, при которой sosfiltfilt может экстраполировать края
    padlen = 3 * (2 * len(sos) + 1)
    if len(raw_data) <= padlen:
        raise ValueError(f"сигнал слишком короткий для фильтрации: требуется более {padlen} отсчётов")
    return sosfiltfilt(sos, raw_data)


def detect_events(filtered_data: np.ndarray, fs: float, inverted: bool = True, **kwargs) -> list:
    """Индексы R-пиков инвертированного сигнала ЭКГ.

    При ошибочном наложении электродов зубец R направлен вниз, поэтому
    R-пики ищутся как максимумы инвертированного сигнала (-x), т.е. как
    наиболее глубокие минимумы отфильтрованной записи. Порог амплитуды и
    выраженность задаются как доли от max|x|; минимальное расстояние между
    пиками исключает T-зубцы и дубликаты.

    inverted=True — R-зубцы направлены вниз (вариант 9);
    inverted=False — обычная полярность (R-зубцы вверх).
    """
    data = np.asarray(filtered_data, dtype=float)
    if data.size < 2:
        return []

    search_data = -data if inverted else data
    abs_max = float(np.max(np.abs(data)))
    if abs_max == 0:
        return []

    amp_threshold = PEAK_AMP_RATIO * abs_max
    min_distance = max(1, int(round(MIN_PEAK_DISTANCE_SEC * fs)))

    peaks, _ = find_peaks(
        search_data,
        height=amp_threshold,
        prominence=PEAK_PROM_RATIO * amp_threshold,
        distance=min_distance,
    )
    return [int(index) for index in peaks]


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    """Средняя ЧСС и дисперсия амплитуд R-пиков.

    mean_hr_bpm               = 60 / RR̄, RR̄ — средний RR-интервал, с;
    peak_amplitude_dispersion = D = (1/N)·Σ(Ai − Ā)² — дисперсия амплитуд пиков;
    peak_amplitude_std        = √D — среднее квадратичное отклонение амплитуд;
    peak_amplitude_cv_percent = √D / |Ā| · 100 % — коэффициент вариации.
    """
    peaks = np.asarray(event_indices, dtype=int)
    total_beats = int(peaks.size)

    features = {
        "total_beats": total_beats,
        "mean_hr_bpm": 0.0,
        "rr_mean_ms": 0.0,
        "rr_std_ms": 0.0,
        "mean_peak_amplitude": 0.0,
        "peak_amplitude_dispersion": 0.0,
        "peak_amplitude_std": 0.0,
        "peak_amplitude_cv_percent": 0.0,
    }
    if total_beats == 0:
        return features

    amplitudes = np.asarray(filtered_data, dtype=float)[peaks]
    mean_amp = float(np.mean(amplitudes))
    dispersion = float(np.var(amplitudes))
    std = float(np.sqrt(dispersion))

    features.update({
        "mean_peak_amplitude": round(mean_amp, 6),
        "peak_amplitude_dispersion": round(dispersion, 8),
        "peak_amplitude_std": round(std, 6),
        "peak_amplitude_cv_percent": round(std / abs(mean_amp) * 100.0, 3) if mean_amp != 0.0 else 0.0,
    })

    if total_beats >= 2:
        rr_seconds = np.diff(peaks) / float(fs)
        rr_mean = float(np.mean(rr_seconds))
        features.update({
            "mean_hr_bpm": round(60.0 / rr_mean, 2),
            "rr_mean_ms": round(rr_mean * 1000.0, 2),
            "rr_std_ms": round(float(np.std(rr_seconds)) * 1000.0, 2),
        })
    return features


def process_biosignal(raw_signal_list: list, fs: float = 250.0) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)
    filtered_np = filter_signal(raw_np, fs)              # Этап 1: очистка от шумов
    events = detect_events(filtered_np, fs)              # Этап 2: поиск событий (R-пики)
    features = extract_features(filtered_np, events, fs)  # Этап 3: расчёт признаков
    return {
        "raw_signal": raw_np.tolist(),
        "filtered_signal": filtered_np.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }
