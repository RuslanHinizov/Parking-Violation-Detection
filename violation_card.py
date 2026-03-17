"""
Violation Card Generator — Профессиональная карточка нарушения
==============================================================
Создаёт профессиональную карточку нарушения с фото ТС,
номером, датой, камерой и длительностью.
"""

import cv2
import numpy as np
from datetime import datetime


class ViolationCard:
    """Генератор карточек нарушений парковки."""

    # Цвета (BGR)
    BG_COLOR = (40, 40, 40)
    HEADER_BG = (50, 50, 50)
    FOOTER_BG = (30, 30, 30)
    WHITE = (255, 255, 255)
    GRAY = (180, 180, 180)
    RED = (0, 0, 255)
    GREEN = (0, 200, 0)
    YELLOW = (0, 220, 255)

    def __init__(self, card_width: int = 800):
        self.card_width = card_width

    def create_card(
        self,
        frame: np.ndarray,
        vehicle_bbox: tuple,
        plate_text: str,
        timestamp: datetime,
        camera_name: str,
        location: str,
        gps_coords: str,
        duration: float,
        vehicle_class: str = "",
        violation_duration_limit: int = 7,
    ) -> np.ndarray:
        """
        Создаёт профессиональную карточку нарушения.

        Args:
            frame: Исходный кадр
            vehicle_bbox: (x1, y1, x2, y2) координаты ТС
            plate_text: Распознанный номер ГРЗ
            timestamp: Время нарушения
            camera_name: Название камеры
            location: Адрес
            gps_coords: GPS координаты
            duration: Длительность нарушения (секунды)
            vehicle_class: Тип ТС
            violation_duration_limit: Порог нарушения

        Returns:
            Готовая карточка как numpy array
        """
        card_w = self.card_width

        # ── Кадрируем ТС из кадра ──
        x1, y1, x2, y2 = map(int, vehicle_bbox)
        # Расширяем bbox на 15% для контекста
        h, w = frame.shape[:2]
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        vehicle_crop = frame[cy1:cy2, cx1:cx2].copy()

        # Масштабируем кроп под ширину карточки
        if vehicle_crop.size == 0:
            vehicle_crop = np.zeros((400, card_w, 3), dtype=np.uint8)
        else:
            crop_h, crop_w = vehicle_crop.shape[:2]
            scale = card_w / crop_w
            new_h = int(crop_h * scale)
            vehicle_crop = cv2.resize(
                vehicle_crop, (card_w, new_h), interpolation=cv2.INTER_AREA
            )

        crop_display_h = vehicle_crop.shape[0]

        # ── Размеры блоков ──
        header_h = 70
        footer_h = 90
        total_h = header_h + crop_display_h + footer_h

        # ── Создаём карточку ──
        card = np.full((total_h, card_w, 3), self.BG_COLOR, dtype=np.uint8)

        # ═══ HEADER: дата + адрес + камера ═══
        cv2.rectangle(card, (0, 0), (card_w, header_h), self.HEADER_BG, -1)
        # Нижняя полоса header
        cv2.line(card, (0, header_h), (card_w, header_h), self.GREEN, 2)

        # Дата/время (слева)
        time_str = timestamp.strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(
            card, time_str, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.WHITE, 2
        )

        # Адрес + GPS (слева, 2-я строка)
        addr_str = location
        if gps_coords:
            addr_str += f"  ({gps_coords})"
        cv2.putText(
            card, addr_str, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.GRAY, 1
        )

        # Камера (справа)
        cam_str = camera_name
        (cw, _), _ = cv2.getTextSize(cam_str, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(card, (card_w - cw - 25, 5), (card_w - 5, 38), self.GREEN, -1)
        cv2.putText(
            card,
            cam_str,
            (card_w - cw - 15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            self.BG_COLOR,
            2,
        )

        # ═══ PHOTO: фото ТС ═══
        card[header_h : header_h + crop_display_h, 0:card_w] = vehicle_crop

        # ═══ FOOTER: номер + время стоянки ═══
        footer_y = header_h + crop_display_h
        cv2.rectangle(card, (0, footer_y), (card_w, total_h), self.FOOTER_BG, -1)
        cv2.line(card, (0, footer_y), (card_w, footer_y), self.YELLOW, 2)

        # Номер ГРЗ (крупно, слева)
        plate_display = plate_text if plate_text else "АНЫҚТАЛМАДЫ"
        cv2.putText(
            card,
            plate_display,
            (20, footer_y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            self.WHITE,
            3,
        )

        # Длительность (справа)
        dur_str = f"{duration:.0f} сек"
        dur_color = self.RED
        (dw, dh), _ = cv2.getTextSize(dur_str, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
        cv2.putText(
            card,
            dur_str,
            (card_w - dw - 20, footer_y + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            dur_color,
            3,
        )

        # Подпись "Стоянка:"
        limit_str = f"Шек: {violation_duration_limit} сек"
        (lw, _), _ = cv2.getTextSize(limit_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(
            card,
            limit_str,
            (card_w - lw - 20, footer_y + 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            self.GRAY,
            1,
        )

        # Тип ТС (если есть)
        if vehicle_class:
            cv2.putText(
                card,
                vehicle_class.upper(),
                (20, footer_y + 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.GRAY,
                1,
            )

        return card
