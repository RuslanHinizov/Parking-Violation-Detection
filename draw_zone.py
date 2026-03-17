"""
Тұрақ бұзушылықтарын анықтау жүйесі — Аймақ сызу құралы (көп камералы)
========================================================================
Система обнаружения нарушений парковки — Инструмент рисования зон (мульти-камера)

RTSP камера кескінінде тыйым салынған тұрақ аймақтарын сызу.
Рисование запретных зон парковки на изображении RTSP камеры.

Қолдану / Использование:
    python draw_zone.py                   # Камераны таңдау менюі
    python draw_zone.py --camera cam-001  # Нақты камера

Тінтуір / Мышь:
    Сол батырма   → Полигон нүктесін қосу
    Оң батырма    → Полигонды аяқтау

Пернелер / Клавиши:
    S → Аймақтарды сақтау (камераның zones файлына)
    C → Соңғы полигонды жою
    R → Барлық полигондарды қалпына келтіру
    Q → Шығу
"""

import cv2
import numpy as np
import json
import os
import sys
import argparse

# ─── Тұрақтылар / Константы ─────────────────────────────────────────────────
CONFIG_PATH = "config.json"
WINDOW_NAME = "Аймақ сызу құралы — Сол: Нүкте | Оң: Аяқтау | S: Сақтау | Q: Шығу"

# Цвета полигонов (BGR) / Полигон түстері
ZONE_COLORS = [
    (0, 0, 255),      # Красный / Қызыл
    (0, 165, 255),    # Оранжевый / Қоңыр сары
    (0, 255, 255),    # Жёлтый / Сары
    (255, 0, 255),    # Пурпурный / Күлгін
    (255, 0, 0),      # Синий / Көк
    (0, 255, 0),      # Зелёный / Жасыл
    (128, 0, 128),    # Фиолетовый / Күлгін
    (255, 255, 0),    # Голубой / Көгілдір
]


def _segments_intersect(p1, p2, p3, p4):
    """Екі кесінді қиылысатынын тексеру (шеттік нүктелерді қоспағанда).
    Проверка пересечения двух отрезков (не считая общих вершин)."""
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    return False


def _is_polygon_self_intersecting(points):
    """Полигон өзін-өзі қиып өтетінін тексеру.
    Проверка самопересечения полигона."""
    n = len(points)
    if n < 4:
        return False
    for i in range(n):
        p1 = points[i]
        p2 = points[(i + 1) % n]
        for j in range(i + 2, n):
            if j == (i - 1) % n or j == i or (i == 0 and j == n - 1):
                continue
            p3 = points[j]
            p4 = points[(j + 1) % n]
            if _segments_intersect(p1, p2, p3, p4):
                return True
    return False


def _normalize_config(config: dict) -> dict:
    """Ескі бір камералы конфигурацияны көп камералы форматқа түрлендіру.
    Конвертация старого формата в мульти-камерный."""
    if "cameras" in config:
        return config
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


class ZoneDrawer:
    """Тінтуірмен полигональды аймақтарды сызу құралы (көп камералы).
    Инструмент рисования полигональных зон мышью (мульти-камера)."""

    def __init__(self, config_path: str = CONFIG_PATH, camera_id: str = None):
        self.config_path = config_path
        self.config = self._load_config()

        # Камераны таңдау / Выбор камеры
        self.camera_cfg = self._select_camera(camera_id)
        self.zones_path = self.camera_cfg.get("zones_file", "zones_cam001.json")
        self.camera_name = self.camera_cfg.get("name", self.camera_cfg.get("id", "CAM"))

        print(f"[АҚПАРАТ] Камера: {self.camera_name} ({self.camera_cfg['id']})")
        print(f"[АҚПАРАТ] Аймақтар файлы: {self.zones_path}")

        # Аяқталған полигондар / Завершённые полигоны
        self.completed_zones: list[dict] = []
        # Ағымдағы полигон нүктелері / Текущие точки полигона
        self.current_points: list[list[int]] = []
        # Фондық кадр / Фоновый кадр
        self.base_frame: np.ndarray | None = None

        # Бар аймақтарды жүктеу / Загрузить существующие зоны
        self._load_existing_zones()

    def _load_config(self) -> dict:
        """config.json файлын жүктеу / Загрузить config.json."""
        if not os.path.exists(self.config_path):
            print(f"[ҚАТЕ] {self.config_path} табылмады!")
            sys.exit(1)
        with open(self.config_path, "r", encoding="utf-8") as f:
            return _normalize_config(json.load(f))

    def _select_camera(self, camera_id: str = None) -> dict:
        """Камераны таңдау — аргументтен немесе интерактивті тізімнен.
        Выбор камеры — из аргумента или интерактивного списка."""
        cameras = self.config.get("cameras", [])
        if not cameras:
            print("[ҚАТЕ] Конфигурацияда камералар жоқ!")
            sys.exit(1)

        # Аргументтен берілген камера / Камера из аргумента
        if camera_id:
            for cam in cameras:
                if cam["id"] == camera_id:
                    return cam
            print(f"[ҚАТЕ] '{camera_id}' камерасы табылмады!")
            print(f"[АҚПАРАТ] Қол жетімді камералар: {', '.join(c['id'] for c in cameras)}")
            sys.exit(1)

        # Бір камера болса, автоматты таңдау / Авто-выбор для одной камеры
        if len(cameras) == 1:
            return cameras[0]

        # Интерактивті таңдау / Интерактивный выбор
        print("\n  Қол жетімді камералар / Доступные камеры:")
        print("  " + "-" * 50)
        for i, cam in enumerate(cameras):
            print(f"  {i + 1}. {cam.get('name', cam['id'])} ({cam['id']})")
        print()

        while True:
            try:
                choice = input("  Камера нөмірін таңдаңыз / Выберите номер камеры: ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(cameras):
                    return cameras[idx]
                print(f"  [ҚАТЕ] 1 мен {len(cameras)} арасындағы санды енгізіңіз!")
            except (ValueError, EOFError):
                print(f"  [ҚАТЕ] 1 мен {len(cameras)} арасындағы санды енгізіңіз!")

    def _load_existing_zones(self):
        """Бар аймақтарды жүктеу / Загрузить существующие зоны."""
        if os.path.exists(self.zones_path):
            try:
                with open(self.zones_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.completed_zones = data.get("zones", [])
                    if self.completed_zones:
                        print(f"[АҚПАРАТ] {len(self.completed_zones)} бар аймақ жүктелді.")
            except (json.JSONDecodeError, KeyError):
                self.completed_zones = []

    def _get_color(self, index: int) -> tuple:
        """Получить цвет по индексу полигона / Полигон индексі бойынша түс алу."""
        return ZONE_COLORS[index % len(ZONE_COLORS)]

    def _mouse_callback(self, event, x, y, flags, param):
        """Обработка событий мыши / Тінтуір оқиғаларын өңдеу."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Левая кнопка: добавить точку / Сол батырма: нүкте қосу
            self.current_points.append([x, y])
            print(f"  Нүкте қосылды: ({x}, {y}) | Барлығы: {len(self.current_points)}")

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Правая кнопка: завершить полигон / Оң батырма: полигонды аяқтау
            if len(self.current_points) >= 3:
                if _is_polygon_self_intersecting(self.current_points):
                    print("[ЕСКЕРТУ] Полигон өзін-өзі қиып өтеді! Нүктелерді қайта сызыңыз.")
                    print("[ЕСКЕРТУ] Полигон самопересекается! Перерисуйте точки.")
                else:
                    zone_index = len(self.completed_zones) + 1
                    color = self._get_color(len(self.completed_zones))
                    zone = {
                        "id": zone_index,
                        "name": f"ТЫЙЫМ_АЙМАҒЫ_{zone_index}",
                        "points": self.current_points.copy(),
                        "color": list(color),
                    }
                    self.completed_zones.append(zone)
                    self.current_points.clear()
                    print(f"[OK] Аймақ {zone_index} аяқталды ({len(zone['points'])} нүкте)")
            else:
                print("[ЕСКЕРТУ] Полигон үшін кем дегенде 3 нүкте қажет!")

    def _draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Отрисовать полигоны и точки на кадре.
        Кадрге полигондар мен нүктелерді сызу."""
        overlay = frame.copy()

        # Завершённые зоны / Аяқталған аймақтар
        for i, zone in enumerate(self.completed_zones):
            pts = np.array(zone["points"], dtype=np.int32)
            color = tuple(zone.get("color", self._get_color(i)))

            # Полупрозрачная заливка / Жартылай мөлдір бояу
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            overlay = frame.copy()

            # Контур / Жиек сызығы
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

            # Имя зоны / Аймақ атауы
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            label = zone.get("name", f"АЙМАҚ_{i+1}")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (cx - tw // 2 - 5, cy - th - 10), (cx + tw // 2 + 5, cy + 5), (0, 0, 0), -1)
            cv2.putText(frame, label, (cx - tw // 2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Текущий полигон / Ағымдағы полигон
        if self.current_points:
            color = self._get_color(len(self.completed_zones))
            # Точки / Нүктелер
            for j, pt in enumerate(self.current_points):
                cv2.circle(frame, tuple(pt), 6, color, -1)
                cv2.circle(frame, tuple(pt), 8, (255, 255, 255), 2)
                cv2.putText(frame, str(j + 1), (pt[0] + 10, pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Линии / Сызықтар
            for j in range(len(self.current_points) - 1):
                cv2.line(frame, tuple(self.current_points[j]),
                         tuple(self.current_points[j + 1]), color, 2)

        # Информационная панель / Ақпараттық панель
        info_lines = [
            f"Аяқталған аймақтар: {len(self.completed_zones)}",
            f"Ағымдағы нүктелер: {len(self.current_points)}",
            "Сол: Нүкте | Оң: Аяқтау",
            "S: Сақтау | C: Жою | R: Қалпына келтіру | Q: Шығу",
        ]
        for k, line in enumerate(info_lines):
            y_pos = 25 + k * 25
            cv2.rectangle(frame, (5, y_pos - 18), (480, y_pos + 7), (0, 0, 0), -1)
            cv2.putText(frame, line, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

        return frame

    def save_zones(self):
        """Аймақтарды файлға сақтау / Сохранить зоны в файл."""
        data = {"zones": self.completed_zones}
        with open(self.zones_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f"[САҚТАЛДЫ] {len(self.completed_zones)} аймақ '{self.zones_path}' файлына сақталды.")

    def run(self):
        """Негізгі сызу циклі / Основной цикл рисования."""
        rtsp_url = self.camera_cfg.get("rtsp_url", "")
        print(f"[АҚПАРАТ] RTSP қосылу орнатылуда: {rtsp_url}")
        print("[АҚПАРАТ] Қосылуды күтіңіз...")

        # Подключение к RTSP / RTSP-ге қосылу
        cap = None
        while True:
            cap = cv2.VideoCapture(rtsp_url)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    self.base_frame = frame.copy()
                    print("[OK] RTSP қосылу сәтті!")
                    break
            print("[ЕСКЕРТУ] RTSP қосылу орнатылмады, 3 секундтан кейін қайта әрекет...")
            if cap:
                cap.release()
            cv2.waitKey(3000)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self._mouse_callback)

        print("\n" + "=" * 60)
        print(f"  АЙМАҚ СЫЗУ ҚҰРАЛЫ — {self.camera_name}")
        print("=" * 60)
        print("Сол батырма  : Полигон нүктесін қосу")
        print("Оң батырма   : Полигонды аяқтау (мин. 3 нүкте)")
        print(f"S            : {self.zones_path} файлына сақтау")
        print("C            : Соңғы полигонды жою")
        print("R            : Барлығын қалпына келтіру")
        print("Q            : Шығу")
        print("=" * 60 + "\n")

        while True:
            # Получить кадр / Кадр алу
            ret, frame = cap.read()
            if not ret:
                if self.base_frame is not None:
                    frame = self.base_frame.copy()
                else:
                    print("[ЕСКЕРТУ] Кадр алынбады, қайта әрекет жасалуда...")
                    cap.release()
                    cap = cv2.VideoCapture(rtsp_url)
                    cv2.waitKey(1000)
                    continue
            else:
                self.base_frame = frame.copy()

            display = self._draw_overlay(frame)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(30) & 0xFF

            if key == ord("q") or key == ord("Q"):
                print("[АҚПАРАТ] Шығу жасалуда...")
                break

            elif key == ord("s") or key == ord("S"):
                self.save_zones()

            elif key == ord("c") or key == ord("C"):
                if self.current_points:
                    self.current_points.clear()
                    print("[АҚПАРАТ] Ағымдағы сызба жойылды.")
                elif self.completed_zones:
                    removed = self.completed_zones.pop()
                    print(f"[АҚПАРАТ] '{removed['name']}' аймағы жойылды.")
                else:
                    print("[ЕСКЕРТУ] Жоюға аймақ жоқ.")

            elif key == ord("r") or key == ord("R"):
                self.completed_zones.clear()
                self.current_points.clear()
                print("[АҚПАРАТ] Барлық аймақтар қалпына келтірілді.")

        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Аймақ сызу құралы — Тұрақ бұзушылықтарын анықтау жүйесі"
    )
    parser.add_argument(
        "--camera", "-c",
        type=str,
        default=None,
        help="Камера ID (мыс: cam-001). Көрсетілмесе, интерактивті таңдау."
    )
    args = parser.parse_args()

    drawer = ZoneDrawer(camera_id=args.camera)
    drawer.run()


if __name__ == "__main__":
    main()
