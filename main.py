"""
Система обнаружения нарушений парковки
=======================================
Обнаружение нарушений парковки в реальном времени с камер Hikvision RTSP.
TensorRT + CUDA + ByteTrack + PolygonZone + Распознавание ГРЗ (Nomeroff-net).

Использование:
    1. Нарисуйте зоны:  python draw_zone.py
    2. Запустите систему: python main.py

Зависимости:
    pip install -r requirements.txt
"""

import cv2
import numpy as np
import json
import os
import sys
import time
import csv
import threading

# Windows cp1251 encoding fix for Kazakh/Russian characters
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
from datetime import datetime
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor
from PIL import ImageFont, ImageDraw, Image

try:
    from ultralytics import YOLO
except ImportError:
    print("[ОШИБКА] ultralytics не установлен! Установка: pip install ultralytics")
    sys.exit(1)

try:
    import supervision as sv

    print(f"[OK] Supervision v{sv.__version__} загружен.")
except ImportError:
    print("[ОШИБКА] supervision не установлен! Установка: pip install supervision")
    sys.exit(1)

import torch

# EasyOCR (распознавание ГРЗ)
EASYOCR_AVAILABLE = False
try:
    import easyocr

    EASYOCR_AVAILABLE = True
    print("[OK] EasyOCR загружен (распознавание ГРЗ).")
except ImportError:
    print("[ПРЕДУПР] easyocr не установлен. Распознавание ГРЗ отключено.")

from violation_card import ViolationCard


# ─── Константы ──────────────────────────────────────────────────────────────────
CONFIG_PATH = "config.json"
ZONES_PATH = "zones_cam001.json"
VIOLATIONS_DIR = "violations"
VIOLATIONS_LOG = os.path.join(VIOLATIONS_DIR, "violations_log.csv")
WINDOW_NAME = "Тұрақ бұзушылықтарын анықтау жүйесі"

# ─── Shared State (для Dashboard) ───────────────────────────────────────────────
import threading as _th

_lock = _th.Lock()
shared_state = {
    "cameras": {},     # camera_id -> {jpeg_bytes, fps, inference_ms, in_zone_count, camera_name}
    "total_violations": 0,
    "engine_type": "CPU",
    "plate_ready": False,
    "running": False,
}

# ─── WebSocket broadcast ─────────────────────────────────────────────────────────
# Per-camera WebSocket client queues
_ws_clients: dict = {}  # camera_id -> list[Queue]
_ws_clients_lock = _th.Lock()


def _broadcast_jpeg(camera_id: str, jpeg_bytes: bytes):
    """Push JPEG bytes to all WebSocket clients subscribed to this camera."""
    with _ws_clients_lock:
        clients = _ws_clients.get(camera_id, [])
        for q in clients:
            if q.full():
                try:
                    q.get_nowait()
                except Empty:
                    pass
            try:
                q.put_nowait(jpeg_bytes)
            except Exception:
                pass

VEHICLE_CLASS_MAP = {
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}

VEHICLE_CLASS_NAMES_RU = {
    0: "Человек",
    1: "Велосипед",
    2: "Легковой",
    3: "Мотоцикл",
    4: "Самолёт",
    5: "Автобус",
    6: "Поезд",
    7: "Грузовой",
    8: "Лодка",
    9: "Светофор",
    10: "Пожарный гидрант",
    11: "Стоп-знак",
    12: "Паркомат",
    13: "Скамейка",
    14: "Птица",
    15: "Кот",
    16: "Собака",
    17: "Лошадь",
    18: "Овца",
    19: "Корова",
    20: "Слон",
    21: "Медведь",
    22: "Зебра",
    23: "Жираф",
    24: "Рюкзак",
    25: "Зонт",
    26: "Сумка",
    27: "Галстук",
    28: "Чемодан",
    29: "Фрисби",
    30: "Лыжи",
    31: "Сноуборд",
    32: "Мяч",
    33: "Воздушный змей",
    34: "Бита",
    35: "Перчатка",
    36: "Скейтборд",
    37: "Серфборд",
    38: "Теннисная ракетка",
    39: "Бутылка",
    40: "Бокал",
    41: "Чашка",
    42: "Вилка",
    43: "Нож",
    44: "Ложка",
    45: "Миска",
    46: "Банан",
    47: "Яблоко",
    48: "Сэндвич",
    49: "Апельсин",
    50: "Брокколи",
    51: "Морковь",
    52: "Хот-дог",
    53: "Пицца",
    54: "Пончик",
    55: "Торт",
    56: "Стул",
    57: "Диван",
    58: "Растение",
    59: "Кровать",
    60: "Стол",
    61: "Туалет",
    62: "Монитор",
    63: "Ноутбук",
    64: "Мышка",
    65: "Пульт",
    66: "Клавиатура",
    67: "Телефон",
    68: "Микроволновка",
    69: "Духовка",
    70: "Тостер",
    71: "Раковина",
    72: "Холодильник",
    73: "Книга",
    74: "Часы",
    75: "Ваза",
    76: "Ножницы",
    77: "Медвежонок",
    78: "Фен",
    79: "Зубная щётка",
}

VEHICLE_CLASS_NAMES_KZ = {
    0: "Адам",
    1: "Велосипед",
    2: "Жеңіл автокөлік",
    3: "Мотоцикл",
    4: "Ұшақ",
    5: "Автобус",
    6: "Пойыз",
    7: "Жүк автокөлігі",
    8: "Қайық",
    9: "Бағдаршам",
    10: "Өрт гидранты",
    11: "Тоқта белгісі",
    12: "Паркомат",
    13: "Орындық",
    14: "Құс",
    15: "Мысық",
    16: "Ит",
    17: "Жылқы",
    18: "Қой",
    19: "Сиыр",
    20: "Піл",
    21: "Аю",
    22: "Зебра",
    23: "Жираф",
}


# ─── Вспомогательные функции ────────────────────────────────────────────────────

# Кэш шрифтов PIL
_font_cache = {}


def _get_font(size: int):
    """Получить шрифт с поддержкой Кириллицы."""
    if size in _font_cache:
        return _font_cache[size]
    # Пробуем системные шрифты Windows с Кириллицей
    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, size)
                _font_cache[size] = font
                return font
            except Exception:
                continue
    font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def pil_put_text(img, text, pos, font_size=20, color=(255, 255, 255)):
    """Отрисовка текста с Кириллицей (оптимизированная — мини-overlay).

    Вместо конвертации всего кадра, создаёт маленький overlay
    только вокруг текста → 10-50x быстрее на больших кадрах.
    """
    font = _get_font(font_size)
    bbox = font.getbbox(text)
    tw = bbox[2] - bbox[0] + 4
    th = bbox[3] - bbox[1] + 4
    x, y = int(pos[0]), int(pos[1])

    # RGB цвет (из BGR)
    rgb_color = (color[2], color[1], color[0])

    # Создаём маленький RGBA overlay
    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.text((-bbox[0] + 2, -bbox[1] + 2), text, font=font, fill=rgb_color + (255,))

    # Конвертируем overlay в numpy
    ov_arr = np.array(overlay)
    alpha = ov_arr[:, :, 3] / 255.0

    # Границы на исходном кадре
    h, w = img.shape[:2]
    y1 = max(0, y)
    y2 = min(h, y + th)
    x1 = max(0, x)
    x2 = min(w, x + tw)
    oy1 = y1 - y
    oy2 = oy1 + (y2 - y1)
    ox1 = x1 - x
    ox2 = ox1 + (x2 - x1)

    if y2 <= y1 or x2 <= x1:
        return img

    a = alpha[oy1:oy2, ox1:ox2, np.newaxis]
    # BGR overlay (из RGB)
    ov_bgr = ov_arr[oy1:oy2, ox1:ox2, :3][:, :, ::-1]
    img[y1:y2, x1:x2] = (ov_bgr * a + img[y1:y2, x1:x2] * (1 - a)).astype(np.uint8)
    return img


def pil_text_size(text, font_size=20):
    """Получить размер текста (ш, в)."""
    font = _get_font(font_size)
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def load_json(path: str) -> dict:
    """Загрузить JSON файл."""
    if not os.path.exists(path):
        print(f"[ҚАТЕ] {path} табылмады!")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"[ҚАТЕ] {path} файлында JSON синтаксис қатесі: {e}")
        print(f"[ҚАТЕ] Файлды тексеріңіз және дұрыстаңыз.")
        return {}
    except Exception as e:
        print(f"[ҚАТЕ] {path} файлын оқу қатесі: {e}")
        return {}


def _normalize_config(config: dict) -> dict:
    """Backward compatibility: convert old single-camera config to multi-camera format.
    Кері үйлесімділік: ескі бір камералы конфигурацияны көп камералы форматқа түрлендіру.
    """
    if "cameras" in config:
        return config
    # Old format with single rtsp_url — wrap into cameras array
    camera = {
        "id": config.get("camera_name", "cam-001").lower().replace(" ", "-"),
        "name": config.get("camera_name", "CAM-001"),
        "rtsp_url": config.get("rtsp_url", ""),
        "zones_file": "zones_cam001.json",
        "location": config.get("location", ""),
        "gps_coords": config.get("gps_coords", ""),
    }
    config["cameras"] = [camera]
    return config


# ─── GStreamer NVDEC pipeline builder ───────────────────────────────────────────

def _gstreamer_available() -> bool:
    """Проверка доступности GStreamer в OpenCV сборке."""
    return "GStreamer" in cv2.getBuildInformation()


def _build_nvdec_pipeline(rtsp_url: str) -> str:
    """
    Формирует GStreamer pipeline с аппаратным декодированием NVDEC.

    Linux/Jetson (DeepStream-style):
        nvv4l2decoder → nvvidconv → BGR

    Windows (NVDEC через GStreamer nvdec плагин):
        nvdec → videoconvert → BGR

    Fallback (CPU FFmpeg):
        cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    """
    import platform
    if platform.system() == "Linux":
        return (
            f"rtspsrc location={rtsp_url} latency=50 buffer-mode=0 "
            f"protocols=tcp ! rtph264depay ! h264parse ! "
            f"nvv4l2decoder ! nvvidconv ! "
            f"video/x-raw,format=BGRx ! videoconvert ! "
            f"video/x-raw,format=BGR ! "
            f"appsink name=sink max-buffers=1 drop=true sync=false emit-signals=false"
        )
    else:
        # Windows — требует GStreamer NVDEC плагин (gst-plugins-bad + CUDA)
        return (
            f"rtspsrc location={rtsp_url} latency=50 "
            f"protocols=tcp ! rtph264depay ! h264parse ! "
            f"nvdec ! videoconvert ! "
            f"video/x-raw,format=BGR ! "
            f"appsink name=sink max-buffers=1 drop=true sync=false emit-signals=false"
        )


# ─── Потоковый RTSP ридер ───────────────────────────────────────────────────────


class RTSPReader:
    """
    Потоковый RTSP ридер с приоритетом NVDEC hardware decode.

    Порядок попыток подключения:
    1. GStreamer + NVDEC (аппаратный decode, минимальная задержка)
    2. GStreamer + CPU decode (fallback если нет NVDEC плагина)
    3. OpenCV FFmpeg (последний резерв)
    """

    def __init__(self, rtsp_url: str, queue_size: int = 3):
        self.rtsp_url = rtsp_url
        self.cap = None
        self.queue = Queue(maxsize=queue_size)
        self.running = False
        self.thread = None
        self.connected = False
        self._decode_backend = "unknown"

    def connect(self):
        print("[ИНФО] Подключение к RTSP...")
        gst_ok = _gstreamer_available()
        if gst_ok:
            print("[ИНФО] GStreamer обнаружен в OpenCV — пробуем NVDEC pipeline...")

        while True:
            cap = None

            # ── Попытка 1: GStreamer NVDEC (аппаратный decode) ──
            if gst_ok:
                try:
                    pipeline = _build_nvdec_pipeline(self.rtsp_url)
                    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            self.cap = cap
                            self.connected = True
                            self._decode_backend = "GStreamer-NVDEC"
                            print("[OK] RTSP подключен через GStreamer NVDEC (аппаратный decode)!")
                            return
                    if cap:
                        cap.release()
                except Exception as e:
                    print(f"[ПРЕДУПР] GStreamer NVDEC ошибка: {e}")
                    if cap:
                        cap.release()

                # ── Попытка 2: GStreamer CPU decode ──
                try:
                    cpu_pipeline = (
                        f"rtspsrc location={self.rtsp_url} latency=50 protocols=tcp ! "
                        f"decodebin ! videoconvert ! "
                        f"video/x-raw,format=BGR ! "
                        f"appsink max-buffers=1 drop=true sync=false"
                    )
                    cap = cv2.VideoCapture(cpu_pipeline, cv2.CAP_GSTREAMER)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            self.cap = cap
                            self.connected = True
                            self._decode_backend = "GStreamer-CPU"
                            print("[OK] RTSP подключен через GStreamer CPU decode.")
                            return
                    if cap:
                        cap.release()
                except Exception as e:
                    print(f"[ПРЕДУПР] GStreamer CPU ошибка: {e}")
                    if cap:
                        cap.release()

            # ── Попытка 3: OpenCV FFmpeg (fallback) ──
            try:
                cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        self.cap = cap
                        self.connected = True
                        self._decode_backend = "FFmpeg-CPU"
                        print("[OK] RTSP подключен через OpenCV FFmpeg (CPU decode).")
                        print("[ПРЕДУПР] Для аппаратного ускорения установите OpenCV с GStreamer+NVDEC.")
                        return
                if cap:
                    cap.release()
            except Exception as e:
                print(f"[ПРЕДУПР] FFmpeg ошибка: {e}")
                if cap:
                    cap.release()

            print("[ПРЕДУПР] Все методы подключения не удались, повтор через 3с...")
            time.sleep(3)

    def start(self):
        if not self.connected:
            self.connect()
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()
        print("[OK] Потоковый RTSP ридер запущен.")

    def _reader_loop(self):
        consecutive_failures = 0
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                self.connect()
                consecutive_failures = 0
            ret, frame = self.cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    print(f"[ПРЕДУПР] {consecutive_failures} неудачных кадров подряд, переподключение...")
                    self.cap.release()
                    self.connected = False
                    time.sleep(1)
                    self.connect()
                    consecutive_failures = 0
                continue
            consecutive_failures = 0
            # Дропаем устаревшие кадры — берём только последний
            while not self.queue.empty():
                try:
                    self.queue.get_nowait()
                except Empty:
                    break
            self.queue.put(frame)

    def read(self):
        if self.queue.empty():
            return None
        return self.queue.get()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=3)
        if self.cap:
            self.cap.release()


# ─── Менеджер моделей TensorRT ──────────────────────────────────────────────────


class ModelManager:
    """Загрузка YOLO модели: TensorRT > CUDA > CPU."""

    @staticmethod
    def get_model(model_name: str, confidence: float) -> YOLO:
        cuda_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else "Нет"
        print(f"  CUDA           : {cuda_available}")
        print(f"  GPU            : {gpu_name}")

        engine_name = model_name.replace(".pt", ".engine")

        if os.path.exists(engine_name):
            print(f"[OK] TensorRT engine найден: {engine_name}")
            model = YOLO(engine_name, task="detect")
            print("[OK] TensorRT модель загружена! (САМАЯ БЫСТРАЯ)")
            return model

        print(f"[ИНФО] Загрузка YOLO модели: {model_name}")
        model = YOLO(model_name)

        if not cuda_available:
            print("[ПРЕДУПР] CUDA не найден, работа в CPU режиме.")
            return model

        try:
            import tensorrt

            trt_version = tensorrt.__version__
            print(f"[ИНФО] TensorRT v{trt_version} найден.")
            print(f"[ИНФО] Создание TensorRT engine... (первый раз может быть долго)")
            print(f"[ИНФО] Это может занять 1-3 минуты, подождите...")

            model.export(
                format="engine",
                device=0,
                half=True,
                simplify=True,
                workspace=4,
            )

            if os.path.exists(engine_name):
                model = YOLO(engine_name, task="detect")
                print("[OK] TensorRT FP16 engine создан и загружен!")
                return model
            else:
                print("[ПРЕДУПР] Engine не создан, используется PyTorch+CUDA.")
                model = YOLO(model_name)
                return model

        except ImportError:
            print("[ПРЕДУПР] TensorRT не установлен, используется PyTorch+CUDA.")
            return model
        except Exception as e:
            print(f"[ПРЕДУПР] Ошибка TensorRT: {e}")
            print("[ПРЕДУПР] Продолжение в режиме PyTorch+CUDA.")
            model = YOLO(model_name)
            return model


# ─── Распознавание ГРЗ ──────────────────────────────────────────────────────────


class PlateRecognizer:
    """МТН танудың (EasyOCR — Қазақстан Кириллица+Латиница).
    Распознавание гос. номеров (EasyOCR — Казахстан Кириллица+Латиница)."""

    INIT_TIMEOUT = 120  # секунд — EasyOCR бірінші жолы ~200МБ модель жүктейді

    def __init__(self):
        self.reader = None
        self.ready = False

        if not EASYOCR_AVAILABLE:
            print("[ЕСКЕРТУ] EasyOCR қол жетімді емес. МТН тану өшірілді.")
            return

        self._init_easyocr_with_timeout()

    def _init_easyocr_with_timeout(self):
        """EasyOCR инициализациясы timeout-пен (бірінші жолы модель жүктеу ұзақ)."""
        use_gpu = torch.cuda.is_available()
        print(f"[АҚПАРАТ] EasyOCR инициализациясы (GPU: {use_gpu})...")
        print(f"[АҚПАРАТ] Бірінші рет іске қосу кезінде ~200МБ модель жүктеледі. "
              f"Күтіңіз (макс. {self.INIT_TIMEOUT}с)...")

        init_result = {"reader": None, "error": None}

        def _do_init():
            try:
                init_result["reader"] = easyocr.Reader(
                    ["en", "ru"],
                    gpu=use_gpu,
                    verbose=False,
                )
            except Exception as e:
                init_result["error"] = e

        init_thread = threading.Thread(target=_do_init, daemon=True)
        init_thread.start()
        init_thread.join(timeout=self.INIT_TIMEOUT)

        if init_thread.is_alive():
            print(f"[ЕСКЕРТУ] EasyOCR инициализациясы {self.INIT_TIMEOUT}с ішінде аяқталмады.")
            print("[ЕСКЕРТУ] МТН тану өшірілді. Желі қосылымын тексеріңіз.")
            self.ready = False
            return

        if init_result["error"]:
            print(f"[ЕСКЕРТУ] EasyOCR қатесі: {init_result['error']}")
            self.ready = False
            return

        self.reader = init_result["reader"]
        self.ready = True
        print(f"[OK] EasyOCR дайын (GPU: {use_gpu}).")

    def recognize(self, vehicle_crop: np.ndarray) -> str:
        """
        Распознать ГРЗ из кропа ТС.

        Args:
            vehicle_crop: Кадрированное изображение ТС

        Returns:
            Текст номера или пустая строка
        """
        if not self.ready or self.reader is None:
            return ""

        try:
            # Предобработка: увеличиваем контраст для лучшего распознавания
            gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            results = self.reader.readtext(
                gray,
                detail=1,
                paragraph=False,
                min_size=20,
                text_threshold=0.5,
            )

            if not results:
                return ""

            # Фильтруем результаты по паттерну номера (цифры + буквы)
            best_plate = ""
            best_conf = 0.0

            for bbox, text, conf in results:
                clean = text.strip().upper().replace(" ", "")
                # Казахстан: 413AZN13, 777ABC01 и т.д.
                alpha_count = sum(1 for c in clean if c.isalpha())
                digit_count = sum(1 for c in clean if c.isdigit())

                if (
                    len(clean) >= 4
                    and alpha_count >= 1
                    and digit_count >= 2
                    and conf > best_conf
                ):
                    best_plate = clean
                    best_conf = conf

            # Форматируем: добавляем пробелы (413 AZN 13)
            if len(best_plate) >= 7:
                # Попытка форматирования казахстанского номера
                formatted = self._format_kz_plate(best_plate)
                return formatted if formatted else best_plate

            return best_plate
        except Exception as e:
            print(f"[ПРЕДУПР] Ошибка распознавания ГРЗ: {e}")
            return ""

    def _format_kz_plate(self, plate: str) -> str:
        """Форматирование казахстанского номера: 413AZN13 → 413 AZN 13"""
        # Ищем паттерн: цифры + буквы + цифры
        digits_start = ""
        letters = ""
        digits_end = ""
        state = 0  # 0=начальные цифры, 1=буквы, 2=конечные цифры

        for ch in plate:
            if state == 0:
                if ch.isdigit():
                    digits_start += ch
                elif ch.isalpha():
                    letters += ch
                    state = 1
            elif state == 1:
                if ch.isalpha():
                    letters += ch
                elif ch.isdigit():
                    digits_end += ch
                    state = 2
            elif state == 2:
                if ch.isdigit():
                    digits_end += ch

        if digits_start and letters and digits_end:
            return f"{digits_start} {letters} {digits_end}"
        return plate


# ─── Основной класс детектора ───────────────────────────────────────────────────


class ParkingViolationDetector:
    """
    TensorRT + CUDA + Supervision + EasyOCR.
    Потоковое чтение RTSP — нулевые задержки.
    """

    def __init__(self, config_path: str = CONFIG_PATH, zones_path: str = None):
        print("=" * 60)
        print("  ТҰРАҚ БҰЗУШЫЛЫҚТАРЫН АНЫҚТАУ ЖҮЙЕСІ")
        print("  СИСТЕМА ОБНАРУЖЕНИЯ НАРУШЕНИЙ ПАРКОВКИ")
        print("  TensorRT + CUDA + ByteTrack + EasyOCR")
        print("=" * 60)

        # ── Конфигурация ──
        raw_config = load_json(config_path)
        if not raw_config:
            print("[ҚАТЕ] config.json жүктелмеді. Файлды тексеріңіз. Шығу.")
            sys.exit(1)

        # Normalize for backward compat, then extract single camera info
        normalized = _normalize_config(raw_config)
        cam_cfg = normalized["cameras"][0]
        self.config = raw_config  # Keep original for compat

        # Zones path: explicit arg > config cameras[0].zones_file > default
        if zones_path is None:
            zones_path = cam_cfg.get("zones_file", ZONES_PATH)
        self._zones_path = zones_path

        self.rtsp_url = cam_cfg.get("rtsp_url", raw_config.get("rtsp_url", ""))
        self.violation_duration = raw_config.get("violation_duration", 7)
        self.model_name = raw_config.get("yolo_model", "yolov8n.pt")
        self.vehicle_classes = raw_config.get(
            "vehicle_classes", ["car", "truck", "bus", "motorcycle"]
        )
        self.confidence_threshold = raw_config.get("confidence_threshold", 0.4)
        self.frame_skip = raw_config.get("frame_skip", 2)
        self.save_photos = raw_config.get("save_violation_photos", True)
        self.camera_name = cam_cfg.get("name", raw_config.get("camera_name", "CAM-001"))
        self.location = cam_cfg.get("location", raw_config.get("location", "Не указан"))
        self.gps_coords = cam_cfg.get("gps_coords", raw_config.get("gps_coords", ""))

        print(f"  RTSP URL       : {self.rtsp_url}")
        print(f"  Порог нарушения: {self.violation_duration} сек")
        print(f"  YOLO модель    : {self.model_name}")
        print(f"  Классы ТС      : {self.vehicle_classes}")
        print(f"  Порог доверия  : {self.confidence_threshold}")
        print(f"  Пропуск кадров : {self.frame_skip}")
        print(f"  Камера         : {self.camera_name}")
        print(f"  Адрес          : {self.location}")

        # ── Фильтр классов ──
        self.target_class_ids = np.array(
            [
                VEHICLE_CLASS_MAP[vc.lower()]
                for vc in self.vehicle_classes
                if vc.lower() in VEHICLE_CLASS_MAP
            ]
        )

        # ── YOLO модель ──
        self.model = ModelManager.get_model(self.model_name, self.confidence_threshold)

        model_path = (
            str(self.model.ckpt_path)
            if hasattr(self.model, "ckpt_path")
            else self.model_name
        )
        self.using_tensorrt = model_path.endswith(".engine")
        if self.using_tensorrt:
            print("[ИНФО] Инференс: TensorRT FP16 (САМЫЙ БЫСТРЫЙ)")
        elif torch.cuda.is_available():
            print("[ИНФО] Инференс: PyTorch + CUDA GPU")
        else:
            print("[ИНФО] Инференс: CPU (медленно)")

        # ── ByteTrack ──
        self.tracker = sv.ByteTrack(
            track_activation_threshold=self.confidence_threshold,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )
        print("[OK] ByteTrack трекер готов.")

        # ── Зоны ──
        zones_data = load_json(self._zones_path)
        self.zone_configs = zones_data.get("zones", [])
        self.polygon_zones = []
        self.zone_annotators = []
        self.zone_names = []

        if not self.zone_configs:
            print("\n[ПРЕДУПР] Зоны не определены!")
            print("[ПРЕДУПР] Сначала запустите 'python draw_zone.py'.\n")
        else:
            for zone_cfg in self.zone_configs:
                polygon = np.array(zone_cfg["points"], dtype=np.int32)
                color_bgr = zone_cfg.get("color", [0, 0, 255])
                zone_name = zone_cfg.get("name", f"ZONE_{len(self.polygon_zones)+1}")

                pz = sv.PolygonZone(polygon=polygon)
                self.polygon_zones.append(pz)
                self.zone_names.append(zone_name)

                color_sv = sv.Color(r=color_bgr[2], g=color_bgr[1], b=color_bgr[0])
                zone_ann = sv.PolygonZoneAnnotator(
                    zone=pz,
                    color=color_sv,
                    thickness=2,
                )
                self.zone_annotators.append(zone_ann)

            print(f"  Кол-во зон     : {len(self.polygon_zones)}")

        # ── Аннотаторы ──
        self.bbox_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.5,
            text_thickness=1,
            text_padding=5,
        )

        # ── Распознавание ГРЗ ──
        self.plate_recognizer = PlateRecognizer()

        # ── Генератор карточек ──
        self.card_generator = ViolationCard(card_width=800)

        # ── Отслеживание времени ──
        self.time_tracker = {}
        self.total_violations = 0

        # ── Каталог нарушений и CSV ──
        os.makedirs(VIOLATIONS_DIR, exist_ok=True)
        if not os.path.exists(VIOLATIONS_LOG):
            with open(VIOLATIONS_LOG, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "Дата/время",
                        "ID_ТС",
                        "Класс_ТС",
                        "ГРЗ",
                        "Зона",
                        "Длительность_сек",
                        "Камера",
                        "Фото",
                    ]
                )

        # ── FPS / Производительность ──
        self.fps = 0.0
        self.frame_count = 0
        self.fps_timer = time.time()
        self.inference_ms = 0.0

        print("\n" + "=" * 60)

    # ─── Детекция + Трекинг ──────────────────────────────────────────────────

    def process_frame(self, frame):
        """Конвейер YOLO + ByteTrack + PolygonZone."""
        t0 = time.time()

        infer_kwargs = {"verbose": False, "conf": self.confidence_threshold}
        if torch.cuda.is_available():
            infer_kwargs["device"] = 0
        results = self.model(frame, **infer_kwargs)
        detections = sv.Detections.from_ultralytics(results[0])

        self.inference_ms = (time.time() - t0) * 1000

        if len(detections) > 0 and detections.class_id is not None:
            vehicle_mask = np.isin(detections.class_id, self.target_class_ids)
            detections = detections[vehicle_mask]

        if len(detections) > 0:
            detections = self.tracker.update_with_detections(detections)

        zone_masks = []
        for pz in self.polygon_zones:
            if len(detections) > 0:
                mask = pz.trigger(detections)
            else:
                mask = np.array([], dtype=bool)
            zone_masks.append(mask)

        return detections, zone_masks

    # ─── Отслеживание времени + Нарушения ────────────────────────────────────

    def update_time_tracking(self, frame, detections, zone_masks):
        """Отслеживание времени по tracker_id."""
        if detections.tracker_id is None or len(detections) == 0:
            return

        now = time.time()
        active_tracker_ids = set()

        for zone_idx, mask in enumerate(zone_masks):
            if len(mask) == 0:
                continue
            zone_name = (
                self.zone_names[zone_idx]
                if zone_idx < len(self.zone_names)
                else f"ZONE_{zone_idx+1}"
            )

            in_zone_indices = np.where(mask)[0]
            for idx in in_zone_indices:
                tracker_id = int(detections.tracker_id[idx])
                active_tracker_ids.add(tracker_id)

                if tracker_id not in self.time_tracker:
                    self.time_tracker[tracker_id] = {
                        "zone_enter_time": now,
                        "zone_name": zone_name,
                        "reported": False,
                        "class_id": (
                            int(detections.class_id[idx])
                            if detections.class_id is not None
                            else -1
                        ),
                    }
                else:
                    entry = self.time_tracker[tracker_id]
                    duration = now - entry["zone_enter_time"]
                    if duration >= self.violation_duration and not entry["reported"]:
                        class_id = entry["class_id"]
                        class_name = self._get_class_name(class_id)
                        class_name_ru = VEHICLE_CLASS_NAMES_RU.get(class_id, class_name)
                        self._save_violation(
                            frame,
                            detections,
                            idx,
                            tracker_id,
                            class_name,
                            class_name_ru,
                            entry["zone_name"],
                            duration,
                        )
                        entry["reported"] = True
                        self.total_violations += 1

        stale_ids = [tid for tid in self.time_tracker if tid not in active_tracker_ids]
        for tid in stale_ids:
            del self.time_tracker[tid]

    def _get_class_name(self, class_id):
        """Класс атауын алу — RU сөздігінен, содан кейін YOLO моделінен."""
        if class_id in VEHICLE_CLASS_NAMES_RU:
            return VEHICLE_CLASS_NAMES_RU[class_id]
        if class_id in self.model.names:
            return self.model.names[class_id]
        return "белгісіз"

    # ─── Сохранение нарушения ────────────────────────────────────────────────

    def _save_violation(
        self,
        frame,
        detections,
        det_idx,
        tracker_id,
        class_name,
        class_name_ru,
        zone_name,
        duration,
    ):
        """Сохранить карточку нарушения + CSV лог."""
        now = datetime.now()
        timestamp_str = now.strftime("%Y%m%d_%H%M%S")
        timestamp_full = now.strftime("%Y-%m-%d %H:%M:%S")
        duration_rounded = round(duration, 1)
        vehicle_id = f"ТС_{tracker_id:04d}"
        bbox = detections.xyxy[det_idx]

        # ── Распознавание ГРЗ ──
        plate_text = ""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if crop.size > 0:
            plate_text = self.plate_recognizer.recognize(crop)

        plate_display = plate_text if plate_text else "АНЫҚТАЛМАДЫ"

        # ── Карточка нарушения ──
        photo_path = ""
        if self.save_photos:
            photo_name = f"violation_{timestamp_str}_{vehicle_id}.jpg"
            photo_path = os.path.join(VIOLATIONS_DIR, photo_name)

            card = self.card_generator.create_card(
                frame=frame,
                vehicle_bbox=bbox,
                plate_text=plate_text,
                timestamp=now,
                camera_name=self.camera_name,
                location=self.location,
                gps_coords=self.gps_coords,
                duration=duration_rounded,
                vehicle_class=class_name_ru,
                violation_duration_limit=self.violation_duration,
            )
            cv2.imwrite(photo_path, card)

        # ── CSV лог ──
        with open(VIOLATIONS_LOG, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    timestamp_full,
                    vehicle_id,
                    class_name_ru,
                    plate_display,
                    zone_name,
                    duration_rounded,
                    self.camera_name,
                    photo_path,
                ]
            )

        print(
            f"[БҰЗУШЫЛЫҚ] {vehicle_id} | {class_name_ru} | МТН: {plate_display} | "
            f"Аймақ: {zone_name} | Уақыт: {duration_rounded}с | Фото: {photo_path}"
        )

    # ─── Визуализация ────────────────────────────────────────────────────────

    def _get_scale(self, frame):
        """Масштаб на основе разрешения кадра (эталон 1080p)."""
        return max(frame.shape[0] / 1080.0, 1.0)

    def annotate_frame(self, frame, detections, zone_masks):
        """Оптимизированная отрисовка: зоны на оригинале, текст на 1080p."""
        annotated = frame.copy()

        # 1) Зоны на оригинальном кадре (cv2, быстро)
        for zone_ann in self.zone_annotators:
            try:
                annotated = zone_ann.annotate(scene=annotated)
            except Exception:
                pass

        # 2) Сразу уменьшаем до 1080p (PIL будет работать на маленьком кадре)
        annotated = self._resize_for_display(annotated)
        h_disp, w_disp = annotated.shape[:2]
        scale_x = w_disp / frame.shape[1]
        scale_y = h_disp / frame.shape[0]

        if len(detections) == 0:
            self._draw_info_panel(annotated)
            return annotated

        labels = []
        now = time.time()

        for i in range(len(detections)):
            tracker_id = (
                int(detections.tracker_id[i])
                if detections.tracker_id is not None
                else -1
            )
            class_id = (
                int(detections.class_id[i]) if detections.class_id is not None else -1
            )
            class_name_ru = VEHICLE_CLASS_NAMES_RU.get(
                class_id, self._get_class_name(class_id)
            )

            in_any_zone = any(len(mask) > i and mask[i] for mask in zone_masks)

            if in_any_zone and tracker_id in self.time_tracker:
                entry = self.time_tracker[tracker_id]
                duration = round(now - entry["zone_enter_time"], 1)
                if entry["reported"]:
                    labels.append(
                        f"#{tracker_id} {class_name_ru} БҰЗУШЫЛЫҚ! {duration}с"
                    )
                else:
                    labels.append(f"#{tracker_id} {class_name_ru} {duration}с")
            else:
                labels.append(f"#{tracker_id} {class_name_ru}")

        font_size = 18
        box_thick = 2
        box_thick_viol = 3
        pad = 8

        for i in range(len(detections)):
            # Масштабируем bbox к дисплейному размеру
            x1, y1, x2, y2 = detections.xyxy[i]
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)

            tracker_id = (
                int(detections.tracker_id[i])
                if detections.tracker_id is not None
                else -1
            )

            if tracker_id in self.time_tracker and self.time_tracker[tracker_id].get(
                "reported"
            ):
                bgr, thickness = (0, 0, 255), box_thick_viol
            elif tracker_id in self.time_tracker:
                bgr, thickness = (0, 165, 255), box_thick
            else:
                bgr, thickness = (0, 255, 0), box_thick

            cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, thickness)

            label = labels[i]
            tw, th = pil_text_size(label, font_size)
            cv2.rectangle(
                annotated, (x1, y1 - th - pad * 2), (x1 + tw + pad * 2, y1), bgr, -1
            )
            pil_put_text(
                annotated, label, (x1 + pad, y1 - th - pad), font_size, (255, 255, 255)
            )

        self._draw_info_panel(annotated)
        return annotated

    def _draw_info_panel(self, frame):
        """Информационная панель (левый верхний угол, PIL, всегда 1080p)."""
        in_zone_count = len(self.time_tracker)
        engine_label = (
            "TensorRT FP16"
            if self.using_tensorrt
            else "CUDA" if torch.cuda.is_available() else "CPU"
        )
        plate_status = "Қосулы" if self.plate_recognizer.ready else "Өшірулі"
        info_lines = [
            f"FPS: {self.fps:.1f} | Инференс: {self.inference_ms:.0f}мс",
            f"Қозғалтқыш: {engine_label} | МТН: {plate_status}",
            f"Аймақта: {in_zone_count} АК",
            f"Бұзушылықтар: {self.total_violations}",
            f"Шек: {self.violation_duration}с | Камера: {self.camera_name}",
        ]
        info_colors = []
        for line in info_lines:
            if "Бұзушылықтар" in line and self.total_violations > 0:
                info_colors.append((0, 0, 255))
            elif "Аймақта" in line and in_zone_count > 0:
                info_colors.append((0, 165, 255))
            else:
                info_colors.append((0, 255, 0))

        font_size = 18
        line_h = 28
        pad_p = 12
        panel_w = 460
        panel_h = len(info_lines) * line_h + pad_p * 2

        cv2.rectangle(frame, (pad_p, pad_p), (panel_w, panel_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (pad_p, pad_p), (panel_w, panel_h), (0, 255, 0), 1)

        for k, line in enumerate(info_lines):
            y_pos = pad_p + 6 + k * line_h
            pil_put_text(frame, line, (pad_p + 8, y_pos), font_size, info_colors[k])

        if in_zone_count > 0:
            alert_font = 24
            alert = f"АЙМАҚТА: {in_zone_count} АК"
            tw, th = pil_text_size(alert, alert_font)
            fw = frame.shape[1]
            alert_h = th + 16
            ax = fw - tw - 30
            cv2.rectangle(
                frame, (ax, pad_p), (fw - pad_p, pad_p + alert_h), (0, 0, 200), -1
            )
            pil_put_text(
                frame,
                alert,
                (ax + 8, pad_p + 4),
                alert_font,
                (255, 255, 255),
            )

    def _resize_for_display(self, frame):
        """Уменьшить кадр для отображения (макс 1080p)."""
        h, w = frame.shape[:2]
        max_h = 1080
        if h > max_h:
            ratio = max_h / h
            return cv2.resize(
                frame, (int(w * ratio), max_h), interpolation=cv2.INTER_AREA
            )
        return frame

    # ─── FPS ─────────────────────────────────────────────────────────────────

    def update_fps(self):
        self.frame_count += 1
        elapsed = time.time() - self.fps_timer
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_timer = time.time()

    # ─── Главный цикл ───────────────────────────────────────────────────────

    def run(self, headless=False):
        """Запуск системы — потоковый RTSP + TensorRT.
        headless=True: без окна cv2 (для Dashboard).
        """
        reader = RTSPReader(self.rtsp_url, queue_size=2)
        reader.start()

        if not headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        print(
            "\n[ИНФО] Система запущена."
            + ("" if headless else " Для выхода нажмите 'Q'.")
            + "\n"
        )

        while reader.read() is None:
            time.sleep(0.1)

        # Определяем размер отображения (макс 1920x1080)
        sample = reader.read()
        if sample is not None:
            orig_h, orig_w = sample.shape[:2]
            display_w = min(orig_w, 1920)
            display_h = int(orig_h * (display_w / orig_w))
            if not headless:
                cv2.resizeWindow(WINDOW_NAME, display_w, display_h)
            print(
                f"[ИНФО] Кадр: {orig_w}x{orig_h} → Отображение: {display_w}x{display_h}"
            )

        skip_counter = 0
        last_detections = sv.Detections.empty()
        last_zone_masks = [np.array([], dtype=bool)] * len(self.polygon_zones)
        last_display = None

        print(f"[ИНФО] Decode backend: {reader._decode_backend}")
        print("[ИНФО] Прогрев GPU...")
        warmup_frame = reader.read()
        if warmup_frame is not None:
            warmup_kwargs = {"verbose": False, "conf": self.confidence_threshold}
            if torch.cuda.is_available():
                warmup_kwargs["device"] = 0
            _ = self.model(warmup_frame, **warmup_kwargs)
        print("[OK] Прогрев GPU завершён.\n")

        while True:
            frame = reader.read()
            if frame is None:
                time.sleep(0.001)
                continue

            skip_counter += 1

            # Адаптивный frame_skip: нет объектов → пропускаем больше
            active_skip = self.frame_skip
            idle = len(self.time_tracker) == 0 and len(last_detections) == 0
            if idle:
                active_skip = max(self.frame_skip, 4)

            if skip_counter % max(1, active_skip) != 0:
                # Пропущенный кадр — показываем последний дисплей
                if not headless and last_display is not None:
                    cv2.imshow(WINDOW_NAME, last_display)
                self.update_fps()
                if not headless:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == ord("Q"):
                        break
                continue

            detections, zone_masks = self.process_frame(frame)
            last_detections = detections
            last_zone_masks = zone_masks

            self.update_time_tracking(frame, detections, zone_masks)

            display = self.annotate_frame(frame, detections, zone_masks)
            last_display = display

            # Pre-encode JPEG для WebSocket стрима (один раз, в inference thread)
            _, jpeg_buf = cv2.imencode(
                ".jpg", display,
                [cv2.IMWRITE_JPEG_QUALITY, 78, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
            )
            jpeg_bytes = jpeg_buf.tobytes()

            # Обновляем shared state для Dashboard (per-camera format)
            cam_id = self.camera_name.lower().replace(" ", "-")
            with _lock:
                shared_state["cameras"][cam_id] = {
                    "jpeg_bytes": jpeg_bytes,
                    "fps": self.fps,
                    "inference_ms": self.inference_ms,
                    "in_zone_count": len(self.time_tracker),
                    "camera_name": self.camera_name,
                    "camera_id": cam_id,
                }
                shared_state["total_violations"] = self.total_violations
                shared_state["running"] = True

            # Отправляем кадр всем WebSocket клиентам (non-blocking)
            _broadcast_jpeg(cam_id, jpeg_bytes)

            if not headless:
                cv2.imshow(WINDOW_NAME, display)

            self.update_fps()

            if not headless:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    print("[ИНФО] Завершение работы...")
                    break

        reader.stop()
        if not headless:
            cv2.destroyAllWindows()

        print(f"\n[ИНФО] Всего нарушений: {self.total_violations}")
        print(f"[ИНФО] Лог файл: {VIOLATIONS_LOG}")
        print("[ИНФО] Система остановлена.")


# ─── Көп камералы детектор / Мульти-камерный детектор ─────────────────────────────


class MultiCameraDetector:
    """
    Көп камералы детектор — Batch TensorRT инференс.
    Мульти-камерный детектор — Batch TensorRT инференция.

    3 RTSP камераны бір YOLO моделімен пакеттік инференспен өңдейді.
    Обрабатывает 3 RTSP камеры одной YOLO моделью с батч инференсом.
    """

    def __init__(self, config_path: str = CONFIG_PATH):
        print("=" * 60)
        print("  КӨП КАМЕРАЛЫ ТҰРАҚ БҰЗУШЫЛЫҚТАРЫН АНЫҚТАУ ЖҮЙЕСІ")
        print("  МУЛЬТИ-КАМЕРНАЯ СИСТЕМА ОБНАРУЖЕНИЯ НАРУШЕНИЙ ПАРКОВКИ")
        print("  Batch TensorRT + CUDA + ByteTrack + EasyOCR")
        print("=" * 60)

        # Load and normalize config
        self.config = _normalize_config(load_json(config_path))
        if not self.config:
            print("[ҚАТЕ] config.json жүктелмеді. Шығу.")
            sys.exit(1)

        self.camera_configs = self.config.get("cameras", [])
        if not self.camera_configs:
            print("[ҚАТЕ] Камералар конфигурацияда көрсетілмеген!")
            sys.exit(1)

        # Global settings
        self.model_name = self.config.get("yolo_model", "yolov8n.pt")
        self.vehicle_classes = self.config.get("vehicle_classes", ["car", "truck", "bus", "motorcycle"])
        self.confidence_threshold = self.config.get("confidence_threshold", 0.4)
        self.frame_skip = self.config.get("frame_skip", 2)
        self.save_photos = self.config.get("save_violation_photos", True)
        self.violation_duration = self.config.get("violation_duration", 300)
        self.batch_size = self.config.get("batch_size", len(self.camera_configs))

        # Vehicle class filter
        self.target_class_ids = np.array(
            [VEHICLE_CLASS_MAP[vc.lower()] for vc in self.vehicle_classes if vc.lower() in VEHICLE_CLASS_MAP]
        )

        # Single YOLO model (shared across all cameras)
        print(f"\n  Камералар саны  : {len(self.camera_configs)}")
        print(f"  YOLO модель     : {self.model_name}")
        print(f"  Пакет мөлшері   : {self.batch_size}")
        self.model = ModelManager.get_model(self.model_name, self.confidence_threshold)

        model_path = str(self.model.ckpt_path) if hasattr(self.model, "ckpt_path") else self.model_name
        self.using_tensorrt = model_path.endswith(".engine")
        if self.using_tensorrt:
            print("[АҚПАРАТ] Инференс: TensorRT FP16 (ЕҢ ЖЫЛДАМ)")
        elif torch.cuda.is_available():
            print("[АҚПАРАТ] Инференс: PyTorch + CUDA GPU")
        else:
            print("[АҚПАРАТ] Инференс: CPU (баяу)")

        # Single plate recognizer (shared)
        self.plate_recognizer = PlateRecognizer()

        # Single card generator (shared)
        self.card_generator = ViolationCard(card_width=800)

        # Per-camera state
        self.cameras = {}  # cam_id -> {reader, tracker, polygon_zones, zone_annotators, zone_names, time_tracker, ...}

        for cam_cfg in self.camera_configs:
            cam_id = cam_cfg["id"]
            cam_name = cam_cfg.get("name", cam_id)
            rtsp_url = cam_cfg["rtsp_url"]
            zones_file = cam_cfg.get("zones_file", "zones_cam001.json")
            location = cam_cfg.get("location", "")
            gps_coords = cam_cfg.get("gps_coords", "")

            print(f"\n  ── Камера: {cam_name} ({cam_id}) ──")
            print(f"  RTSP: {rtsp_url}")
            print(f"  Аймақтар: {zones_file}")

            # RTSPReader
            reader = RTSPReader(rtsp_url, queue_size=2)

            # ByteTrack (per camera)
            tracker = sv.ByteTrack(
                track_activation_threshold=self.confidence_threshold,
                lost_track_buffer=30,
                minimum_matching_threshold=0.8,
                frame_rate=30,
            )

            # Zones (per camera)
            zones_data = load_json(zones_file)
            zone_configs = zones_data.get("zones", [])
            polygon_zones = []
            zone_annotators = []
            zone_names = []

            if not zone_configs:
                print(f"  [ЕСКЕРТУ] {cam_name} үшін аймақтар анықталмаған!")
            else:
                for zone_cfg in zone_configs:
                    polygon = np.array(zone_cfg["points"], dtype=np.int32)
                    color_bgr = zone_cfg.get("color", [0, 0, 255])
                    zone_name = zone_cfg.get("name", f"ZONE_{len(polygon_zones)+1}")

                    pz = sv.PolygonZone(polygon=polygon)
                    polygon_zones.append(pz)
                    zone_names.append(zone_name)

                    color_sv = sv.Color(r=color_bgr[2], g=color_bgr[1], b=color_bgr[0])
                    zone_ann = sv.PolygonZoneAnnotator(zone=pz, color=color_sv, thickness=2)
                    zone_annotators.append(zone_ann)

                print(f"  Аймақтар саны   : {len(polygon_zones)}")

            # Annotators (per camera)
            bbox_annotator = sv.BoxAnnotator(thickness=2)
            label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1, text_padding=5)

            # Initialize shared_state for this camera
            with _lock:
                shared_state["cameras"][cam_id] = {
                    "jpeg_bytes": None,
                    "fps": 0.0,
                    "inference_ms": 0.0,
                    "in_zone_count": 0,
                    "camera_name": cam_name,
                    "camera_id": cam_id,
                }

            self.cameras[cam_id] = {
                "config": cam_cfg,
                "reader": reader,
                "tracker": tracker,
                "polygon_zones": polygon_zones,
                "zone_annotators": zone_annotators,
                "zone_names": zone_names,
                "bbox_annotator": bbox_annotator,
                "label_annotator": label_annotator,
                "time_tracker": {},
                "camera_name": cam_name,
                "location": location,
                "gps_coords": gps_coords,
                "fps": 0.0,
                "frame_count": 0,
                "fps_timer": time.time(),
                "inference_ms": 0.0,
                "last_detections": sv.Detections.empty(),
                "last_zone_masks": [],
                "last_display": None,
                "skip_counter": 0,
            }

        # Global state
        self.total_violations = 0

        # JPEG encoding thread pool
        self._jpeg_pool = ThreadPoolExecutor(max_workers=len(self.camera_configs), thread_name_prefix="jpeg")

        # CSV setup
        os.makedirs(VIOLATIONS_DIR, exist_ok=True)
        if not os.path.exists(VIOLATIONS_LOG):
            with open(VIOLATIONS_LOG, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Дата/время", "ID_ТС", "Класс_ТС", "ГРЗ", "Зона", "Длительность_сек", "Камера", "Фото"])

        print("\n" + "=" * 60)
        print(f"  {len(self.cameras)} камера дайын. Жүйе іске қосылуда...")
        print("=" * 60 + "\n")

    def _process_batch(self, frames_dict: dict) -> dict:
        """
        Batch YOLO inference for multiple cameras.
        Бірнеше камера үшін пакеттік YOLO инференс.
        frames_dict: {cam_id: frame}
        Returns: {cam_id: (detections, zone_masks, inference_ms)}
        """
        cam_ids = list(frames_dict.keys())
        frame_list = [frames_dict[cid] for cid in cam_ids]

        t0 = time.time()

        # YOLO batch inference
        infer_kwargs = {"verbose": False, "conf": self.confidence_threshold}
        if torch.cuda.is_available():
            infer_kwargs["device"] = 0

        results = self.model(frame_list, **infer_kwargs)

        batch_inference_ms = (time.time() - t0) * 1000
        per_cam_ms = batch_inference_ms / len(cam_ids)

        output = {}
        for i, cam_id in enumerate(cam_ids):
            cam = self.cameras[cam_id]
            detections = sv.Detections.from_ultralytics(results[i])

            # Filter vehicle classes
            if len(detections) > 0 and detections.class_id is not None:
                vehicle_mask = np.isin(detections.class_id, self.target_class_ids)
                detections = detections[vehicle_mask]

            # ByteTrack update (per-camera tracker)
            if len(detections) > 0:
                detections = cam["tracker"].update_with_detections(detections)

            # Zone check (per-camera zones)
            zone_masks = []
            for pz in cam["polygon_zones"]:
                if len(detections) > 0:
                    mask = pz.trigger(detections)
                else:
                    mask = np.array([], dtype=bool)
                zone_masks.append(mask)

            output[cam_id] = (detections, zone_masks, per_cam_ms)

        return output

    def _update_time_tracking(self, cam_id: str, frame, detections, zone_masks):
        """Per-camera time tracking and violation detection.
        Камера бойынша уақытты бақылау және бұзушылықтарды анықтау."""
        cam = self.cameras[cam_id]
        time_tracker = cam["time_tracker"]

        if detections.tracker_id is None or len(detections) == 0:
            return

        now = time.time()
        active_tracker_ids = set()

        for zone_idx, mask in enumerate(zone_masks):
            if len(mask) == 0:
                continue
            zone_name = cam["zone_names"][zone_idx] if zone_idx < len(cam["zone_names"]) else f"ZONE_{zone_idx+1}"

            in_zone_indices = np.where(mask)[0]
            for idx in in_zone_indices:
                tracker_id = int(detections.tracker_id[idx])
                active_tracker_ids.add(tracker_id)

                if tracker_id not in time_tracker:
                    time_tracker[tracker_id] = {
                        "zone_enter_time": now,
                        "zone_name": zone_name,
                        "reported": False,
                        "class_id": int(detections.class_id[idx]) if detections.class_id is not None else -1,
                    }
                else:
                    entry = time_tracker[tracker_id]
                    duration = now - entry["zone_enter_time"]
                    if duration >= self.violation_duration and not entry["reported"]:
                        class_id = entry["class_id"]
                        class_name = VEHICLE_CLASS_NAMES_RU.get(class_id, "белгісіз")
                        class_name_ru = VEHICLE_CLASS_NAMES_RU.get(class_id, class_name)
                        self._save_violation(
                            cam_id, frame, detections, idx, tracker_id,
                            class_name, class_name_ru, entry["zone_name"], duration,
                        )
                        entry["reported"] = True
                        self.total_violations += 1

        stale_ids = [tid for tid in time_tracker if tid not in active_tracker_ids]
        for tid in stale_ids:
            del time_tracker[tid]

    def _save_violation(self, cam_id, frame, detections, det_idx, tracker_id, class_name, class_name_ru, zone_name, duration):
        """Save violation card + CSV log for a specific camera.
        Нақты камера үшін бұзушылық карточкасын + CSV журналын сақтау."""
        cam = self.cameras[cam_id]
        now = datetime.now()
        timestamp_str = now.strftime("%Y%m%d_%H%M%S")
        timestamp_full = now.strftime("%Y-%m-%d %H:%M:%S")
        duration_rounded = round(duration, 1)
        vehicle_id = f"ТС_{tracker_id:04d}"
        bbox = detections.xyxy[det_idx]

        # Plate recognition
        plate_text = ""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size > 0:
            plate_text = self.plate_recognizer.recognize(crop)

        plate_display = plate_text if plate_text else "АНЫҚТАЛМАДЫ"

        # Violation card
        photo_path = ""
        if self.save_photos:
            photo_name = f"violation_{cam_id}_{timestamp_str}_{vehicle_id}.jpg"
            photo_path = os.path.join(VIOLATIONS_DIR, photo_name)

            card = self.card_generator.create_card(
                frame=frame, vehicle_bbox=bbox, plate_text=plate_text,
                timestamp=now, camera_name=cam["camera_name"],
                location=cam["location"], gps_coords=cam["gps_coords"],
                duration=duration_rounded, vehicle_class=class_name_ru,
                violation_duration_limit=self.violation_duration,
            )
            cv2.imwrite(photo_path, card)

        # CSV log
        with open(VIOLATIONS_LOG, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp_full, vehicle_id, class_name_ru, plate_display,
                zone_name, duration_rounded, cam["camera_name"], photo_path,
            ])

        cam_name_safe = cam["camera_name"]
        print(
            f"[БҰЗУШЫЛЫҚ] [{cam_name_safe}] {vehicle_id} | {class_name_ru} | МТН: {plate_display} | "
            f"Аймақ: {zone_name} | Уақыт: {duration_rounded}с"
        )

    def _annotate_frame(self, cam_id: str, frame, detections, zone_masks):
        """Annotate frame for a specific camera (same as ParkingViolationDetector.annotate_frame).
        Нақты камера үшін кадрды аннотациялау."""
        cam = self.cameras[cam_id]
        annotated = frame.copy()

        # Draw zones
        for zone_ann in cam["zone_annotators"]:
            try:
                annotated = zone_ann.annotate(scene=annotated)
            except Exception:
                pass

        # Resize to 1080p
        annotated = self._resize_for_display(annotated)
        h_disp, w_disp = annotated.shape[:2]
        scale_x = w_disp / frame.shape[1]
        scale_y = h_disp / frame.shape[0]

        if len(detections) == 0:
            self._draw_info_panel(cam_id, annotated)
            return annotated

        labels = []
        now = time.time()
        time_tracker = cam["time_tracker"]

        for i in range(len(detections)):
            tracker_id = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
            class_id = int(detections.class_id[i]) if detections.class_id is not None else -1
            class_name_ru = VEHICLE_CLASS_NAMES_RU.get(class_id, "белгісіз")

            in_any_zone = any(len(mask) > i and mask[i] for mask in zone_masks)

            if in_any_zone and tracker_id in time_tracker:
                entry = time_tracker[tracker_id]
                duration = round(now - entry["zone_enter_time"], 1)
                if entry["reported"]:
                    labels.append(f"#{tracker_id} {class_name_ru} БҰЗУШЫЛЫҚ! {duration}с")
                else:
                    labels.append(f"#{tracker_id} {class_name_ru} {duration}с")
            else:
                labels.append(f"#{tracker_id} {class_name_ru}")

        font_size = 18
        box_thick = 2
        box_thick_viol = 3
        pad = 8

        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i]
            x1, y1, x2, y2 = int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)

            tracker_id = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1

            if tracker_id in time_tracker and time_tracker[tracker_id].get("reported"):
                bgr, thickness = (0, 0, 255), box_thick_viol
            elif tracker_id in time_tracker:
                bgr, thickness = (0, 165, 255), box_thick
            else:
                bgr, thickness = (0, 255, 0), box_thick

            cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, thickness)

            label = labels[i]
            tw, th = pil_text_size(label, font_size)
            cv2.rectangle(annotated, (x1, y1 - th - pad * 2), (x1 + tw + pad * 2, y1), bgr, -1)
            pil_put_text(annotated, label, (x1 + pad, y1 - th - pad), font_size, (255, 255, 255))

        self._draw_info_panel(cam_id, annotated)
        return annotated

    def _draw_info_panel(self, cam_id: str, frame):
        """Info panel for a specific camera.
        Нақты камера үшін ақпарат панелі."""
        cam = self.cameras[cam_id]
        in_zone_count = len(cam["time_tracker"])
        engine_label = "TensorRT FP16" if self.using_tensorrt else "CUDA" if torch.cuda.is_available() else "CPU"
        plate_status = "Қосулы" if self.plate_recognizer.ready else "Өшірулі"

        info_lines = [
            f"FPS: {cam['fps']:.1f} | Инференс: {cam['inference_ms']:.0f}мс",
            f"Қозғалтқыш: {engine_label} | МТН: {plate_status}",
            f"Аймақта: {in_zone_count} АК",
            f"Бұзушылықтар: {self.total_violations}",
            f"Камера: {cam['camera_name']}",
        ]
        info_colors = []
        for line in info_lines:
            if "Бұзушылықтар" in line and self.total_violations > 0:
                info_colors.append((0, 0, 255))
            elif "Аймақта" in line and in_zone_count > 0:
                info_colors.append((0, 165, 255))
            else:
                info_colors.append((0, 255, 0))

        font_size = 18
        line_h = 28
        pad_p = 12
        panel_w = 460
        panel_h = len(info_lines) * line_h + pad_p * 2

        cv2.rectangle(frame, (pad_p, pad_p), (panel_w, panel_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (pad_p, pad_p), (panel_w, panel_h), (0, 255, 0), 1)

        for k, line in enumerate(info_lines):
            y_pos = pad_p + 6 + k * line_h
            pil_put_text(frame, line, (pad_p + 8, y_pos), font_size, info_colors[k])

        if in_zone_count > 0:
            alert_font = 24
            alert = f"АЙМАҚТА: {in_zone_count} АК"
            tw, th = pil_text_size(alert, alert_font)
            fw = frame.shape[1]
            alert_h = th + 16
            ax = fw - tw - 30
            cv2.rectangle(frame, (ax, pad_p), (fw - pad_p, pad_p + alert_h), (0, 0, 200), -1)
            pil_put_text(frame, alert, (ax + 8, pad_p + 4), alert_font, (255, 255, 255))

    def _resize_for_display(self, frame):
        """Resize frame for display (max 1080p).
        Көрсету үшін кадрды өзгерту (макс 1080p)."""
        h, w = frame.shape[:2]
        max_h = 1080
        if h > max_h:
            ratio = max_h / h
            return cv2.resize(frame, (int(w * ratio), max_h), interpolation=cv2.INTER_AREA)
        return frame

    def _update_fps(self, cam_id: str):
        """Update FPS counter for a specific camera.
        Нақты камера үшін FPS есептегішін жаңарту."""
        cam = self.cameras[cam_id]
        cam["frame_count"] += 1
        elapsed = time.time() - cam["fps_timer"]
        if elapsed >= 1.0:
            cam["fps"] = cam["frame_count"] / elapsed
            cam["frame_count"] = 0
            cam["fps_timer"] = time.time()

    def _encode_and_broadcast(self, cam_id: str, display_frame):
        """JPEG encode and broadcast to WebSocket clients (runs in thread pool).
        JPEG кодтау және WebSocket клиенттерге жіберу (ағын пулінде орындалады)."""
        _, jpeg_buf = cv2.imencode(
            ".jpg", display_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 78, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
        )
        jpeg_bytes = jpeg_buf.tobytes()

        with _lock:
            cam_state = shared_state["cameras"].get(cam_id, {})
            cam_state["jpeg_bytes"] = jpeg_bytes
            cam_state["fps"] = self.cameras[cam_id]["fps"]
            cam_state["inference_ms"] = self.cameras[cam_id]["inference_ms"]
            cam_state["in_zone_count"] = len(self.cameras[cam_id]["time_tracker"])
            shared_state["cameras"][cam_id] = cam_state
            shared_state["total_violations"] = self.total_violations
            shared_state["running"] = True

        _broadcast_jpeg(cam_id, jpeg_bytes)

    def run(self, headless=False):
        """
        Main loop — batch inference across all cameras.
        Негізгі цикл — барлық камералар бойынша пакеттік инференс.
        headless=True: no cv2 window (for Dashboard mode).
        """
        # Start all RTSP readers
        for cam_id, cam in self.cameras.items():
            print(f"[АҚПАРАТ] {cam['camera_name']} RTSP қосылуда...")
            cam["reader"].start()

        print("\n[АҚПАРАТ] Барлық камералар қосылды. GPU прогреві...")

        # Wait for first frame from any camera
        import time as _time
        for attempt in range(100):
            got_frame = False
            for cam_id, cam in self.cameras.items():
                if cam["reader"].read() is not None:
                    got_frame = True
                    break
            if got_frame:
                break
            _time.sleep(0.1)

        # GPU warmup
        warmup_frame = None
        for cam_id, cam in self.cameras.items():
            warmup_frame = cam["reader"].read()
            if warmup_frame is not None:
                break

        if warmup_frame is not None:
            warmup_kwargs = {"verbose": False, "conf": self.confidence_threshold}
            if torch.cuda.is_available():
                warmup_kwargs["device"] = 0
            _ = self.model(warmup_frame, **warmup_kwargs)
            print("[OK] GPU прогреві аяқталды.\n")

        print("[АҚПАРАТ] Жүйе іске қосылды — барлық камералар белсенді.\n")

        while True:
            # Collect frames from all cameras
            frames_to_process = {}

            for cam_id, cam in self.cameras.items():
                cam["skip_counter"] += 1

                frame = cam["reader"].read()
                if frame is None:
                    continue

                # Adaptive frame skip
                active_skip = self.frame_skip
                idle = len(cam["time_tracker"]) == 0 and len(cam["last_detections"]) == 0
                if idle:
                    active_skip = max(self.frame_skip, 4)

                if cam["skip_counter"] % max(1, active_skip) != 0:
                    # Skipped frame — re-broadcast cached JPEG (no re-encoding)
                    with _lock:
                        cached = shared_state["cameras"].get(cam_id, {}).get("jpeg_bytes")
                    if cached:
                        _broadcast_jpeg(cam_id, cached)
                    self._update_fps(cam_id)
                    continue

                frames_to_process[cam_id] = frame

            if not frames_to_process:
                time.sleep(0.001)
                continue

            # Batch inference
            results = self._process_batch(frames_to_process)

            # Per-camera post-processing
            for cam_id, (detections, zone_masks, inf_ms) in results.items():
                cam = self.cameras[cam_id]
                frame = frames_to_process[cam_id]

                cam["inference_ms"] = inf_ms
                cam["last_detections"] = detections
                cam["last_zone_masks"] = zone_masks

                # Time tracking & violations
                self._update_time_tracking(cam_id, frame, detections, zone_masks)

                # Annotate
                display = self._annotate_frame(cam_id, frame, detections, zone_masks)
                cam["last_display"] = display

                # JPEG encode & broadcast (async in thread pool)
                self._jpeg_pool.submit(self._encode_and_broadcast, cam_id, display.copy())

                self._update_fps(cam_id)

    def stop(self):
        """Stop all cameras and clean up.
        Барлық камераларды тоқтату және тазалау."""
        for cam_id, cam in self.cameras.items():
            cam["reader"].stop()
        self._jpeg_pool.shutdown(wait=False)
        print(f"\n[АҚПАРАТ] Барлық камералар тоқтатылды. Бұзушылықтар: {self.total_violations}")


# ─── Точка входа ─────────────────────────────────────────────────────────────────


def main():
    config = _normalize_config(load_json(CONFIG_PATH))
    if len(config.get("cameras", [])) > 1:
        detector = MultiCameraDetector()
        try:
            detector.run()
        except KeyboardInterrupt:
            detector.stop()
    else:
        # Backward compatibility: single camera mode
        # Кері үйлесімділік: бір камера режимі
        detector = ParkingViolationDetector()
        detector.run()


if __name__ == "__main__":
    main()
