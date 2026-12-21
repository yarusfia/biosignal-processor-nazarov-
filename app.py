"""
app.py — точка входа веб-сервера (FastAPI).

Маршрут POST /analyze:
    file — файл .txt/.csv с отсчётами сигнала (одно число в строке;
           для многостолбцового CSV берётся первый столбец);
    fs   — частота дискретизации, Гц (query-параметр, по умолчанию 250).

Ответ JSON: status, fs, raw_signal, filtered_signal, detected_events, calculated_features.
Интерактивная документация: http://127.0.0.1:8000/docs
"""
import math

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from config import FS_DEFAULT, MIN_FS
from signal_processor import process_biosignal

ALLOWED_EXTENSIONS = (".txt", ".csv")

app = FastAPI(
    title="Universal Bio-Signal Processing Server",
    version="1.0.0",
    description=(
        "REST API для фильтрации и извлечения диагностических параметров "
        "физиологических сигналов.\n\n"
        "**Вариант 9:** полосовой фильтр Бесселя 4-го порядка (0.5–45 Гц) "
        "для минимизации искажений формы волны; детекция индексов R-пиков "
        "инвертированного сигнала ЭКГ (модель ошибочного наложения электродов, "
        "когда зубец R направлен вниз); расчёт средней ЧСС и дисперсии амплитуд пиков."
    ),
)


def parse_signal_file(contents: bytes) -> list[float]:
    """Декодирует содержимое файла и превращает строки в список вещественных чисел."""
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("файл должен быть в кодировке UTF-8") from exc

    raw_signal: list[float] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Первый столбец (для CSV с несколькими столбцами), разделители , ; или пробел
        token = line.replace(";", " ").replace(",", " ").split()[0]
        try:
            raw_signal.append(float(token))
        except ValueError as exc:
            raise ValueError(f"не удалось прочитать число в строке «{line}»") from exc

    if not raw_signal:
        raise ValueError("файл пуст или не содержит числовых данных")
    if not all(math.isfinite(value) for value in raw_signal):
        raise ValueError("файл содержит нечисловые значения (NaN или inf)")
    return raw_signal


def log_result(filename: str, fs: float, n_samples: int, result: dict) -> None:
    """Выводит в консоль сервера параметры запроса и рассчитанные признаки."""
    features = result["calculated_features"]
    print("=" * 64)
    print(f"[{filename}]  fs={fs:g} Гц  отсчётов={n_samples}")
    print(f"  R-пиков (total_beats)                   : {features['total_beats']}")
    print(f"  Средняя ЧСС (mean_hr_bpm)               : {features['mean_hr_bpm']:.1f}")
    print(f"  Дисперсия амплитуд пиков (peak_amplitude_dispersion) : "
          f"{features['peak_amplitude_dispersion']:.6f}")
    print("=" * 64)


RESPONSE_EXAMPLE = {
    "status": "success",
    "fs": 360.0,
    "raw_signal": [0.145, 0.145, 0.145],
    "filtered_signal": [0.0, 0.0012, 0.0031],
    "detected_events": [77, 370, 662],
    "calculated_features": {
        "total_beats": 74,
        "mean_hr_bpm": 73.87,
        "rr_mean_ms": 812.25,
        "rr_std_ms": 37.63,
        "mean_peak_amplitude": -0.958483,
        "peak_amplitude_dispersion": 0.00578727,
        "peak_amplitude_std": 0.076074,
        "peak_amplitude_cv_percent": 7.937,
    },
}


@app.post("/analyze", summary="Обработать загруженный файл с сигналом", responses={200: {"description": "Успешная обработка", "content": {"application/json": {"example": RESPONSE_EXAMPLE}}}})
async def analyze_signal(
    file: UploadFile = File(..., description="Файл .txt или .csv с отсчётами сигнала (одно число в строке)"),
    fs: float = Query(FS_DEFAULT, gt=0, description="Частота дискретизации сигнала в Гц (не ниже 100)"),
):
    # Валидация расширения файла
    if not (file.filename or "").lower().endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(status_code=400, detail="Неверный формат файла. Разрешены только .txt и .csv")

    # Валидация частоты дискретизации: частота среза 45 Гц должна быть ниже fs/2
    if fs < MIN_FS:
        raise HTTPException(
            status_code=400,
            detail=f"fs должна быть не менее {MIN_FS:g} Гц: верхняя частота среза фильтра 45 Гц "
                   "должна лежать ниже частоты Найквиста fs/2",
        )

    # Чтение и разбор файла
    contents = await file.read()
    try:
        raw_signal = parse_signal_file(contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка при парсинге файла: {exc}") from exc

    # Конвейер обработки биосигнала (ошибки вычислений, например слишком короткий сигнал, — тоже 400)
    try:
        analysis_result = process_biosignal(raw_signal, fs=fs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Ошибка при обработке сигнала: {exc}") from exc
    log_result(file.filename, fs, len(raw_signal), analysis_result)
    return {"status": "success", "fs": fs, **analysis_result}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
