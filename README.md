# Parking Violation Detection System / Parking Violation Detection System

Hikvision RTSP cameraleri ile multi-camera parking violation detection system.
3 RTSP camera + Batch TensorRT FP16 inference + ByteTrack + EasyOCR.

## Kurulum / Installation

```bash
pip install -r requirements.txt
```

## Kullanim / Usage

### 1. Config Ayarlari

`config.json` dosyasini duzenleyin:

```json
{
    "cameras": [
        {
            "id": "cam-001",
            "name": "Bazar - Batis",
            "rtsp_url": "rtsp://admin:sifre@10.223.50.10:554/Streaming/Channels/101",
            "zones_file": "zones_cam001.json",
            "location": "ul. Abaya, 10",
            "gps_coords": "51.146911, 71.379639"
        }
    ],
    "yolo_model": "yolo11x.engine",
    "vehicle_classes": ["car", "truck", "bus", "motorcycle"],
    "confidence_threshold": 0.4,
    "violation_duration": 300,
    "frame_skip": 2,
    "save_violation_photos": true,
    "batch_size": 3
}
```

### 2. Zone Ciz

```bash
python draw_zone.py                   # Interaktif camera secimi
python draw_zone.py --camera cam-001  # Belirli camera
```

| Islem | Tus/Fare |
|-------|----------|
| Nokta ekle | Sol tiklama |
| Polygon tamamla | Sag tiklama |
| Kaydet | `S` |
| Son polygon sil | `C` |
| Tumunu sifirla | `R` |
| Cik | `Q` |

### 3. Sistemi Baslat

**Dashboard (web panel):**
```bash
python dashboard.py
```
http://localhost:5000 adresinden erisim.

**Standalone (pencere modu):**
```bash
python main.py
```

## Dosya Yapisi

```
├── main.py               # Ana tespit sistemi (MultiCameraDetector + ParkingViolationDetector)
├── dashboard.py           # Flask web dashboard + WebSocket video stream
├── draw_zone.py           # Polygon cizim araci (multi-camera destekli)
├── violation_card.py      # PIL-based violation rapor kartlari
├── config.json            # Camera ve sistem ayarlari
├── zones_cam001.json      # Camera 1 zone'lari
├── zones_cam002.json      # Camera 2 zone'lari
├── zones_cam003.json      # Camera 3 zone'lari
├── yolo11x.engine         # TensorRT FP16 model (primary)
├── yolo11x.pt             # PyTorch model (TensorRT export kaynak)
├── requirements.txt       # Python bagimliliklari
├── templates/
│   └── index.html         # Multi-camera dashboard UI
├── static/
│   └── style.css          # Glassmorphism dashboard stili
└── violations/
    └── violations_log.csv # Ihlal kayitlari (CSV)
```

## Ihlal Raporu

Ihlaller `violations/violations_log.csv` dosyasina kaydedilir:

```csv
Tarih/saat,ID_TS,Sinif_TS,GRZ,Zone,Sure_sn,Camera,Foto
2026-03-17 14:30:00,TS_0001,avtomobil,01ABC123,ZONE_1,305.2,Bazar - Batis,violations/violation_cam-001_...jpg
```

## Mimari

- **1 YOLO modeli** (TensorRT FP16, tum cameralar icin ortak)
- **3 RTSPReader** (camera basina thread)
- **3 ByteTrack** (camera basina bagimsiz tracker)
- **3 PolygonZone seti** (camera basina zone'lar)
- **Batch inference** (3 frame -> 1 GPU call)
- **ThreadPoolExecutor** (JPEG encoding paralel)
- **WebSocket** (per-camera binary video stream)
