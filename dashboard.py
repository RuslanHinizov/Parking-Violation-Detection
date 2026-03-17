"""
Dashboard — Веб-панель управления нарушениями парковки (көп камералы)
=====================================================================
Flask + WebSocket стрим (без задержек) + MJPEG fallback + REST API.
Поддержка нескольких камер / Көп камераны қолдау.

Запуск:
    python dashboard.py
    → http://localhost:5000

WebSocket видео: ws://localhost:5000/ws/video/<camera_id>
MJPEG fallback:  http://localhost:5000/video_feed/<camera_id>
"""

import os
import sys
import csv
import json
import time
import threading

# Windows cp1251 encoding fix for Kazakh/Russian characters
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import cv2
import numpy as np
from datetime import datetime
from queue import Queue, Empty
from flask import Flask, render_template, Response, jsonify, request

# flask-sock для WebSocket
try:
    from flask_sock import Sock
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False
    print("[ЕСКЕРТУ] flask-sock орнатылмаған. WebSocket стрим қол жетімді емес.")
    print("[ЕСКЕРТУ] Орнату: pip install flask-sock")

sys.path.insert(0, os.path.dirname(__file__))

app = Flask(__name__)
if WEBSOCKET_AVAILABLE:
    sock = Sock(app)

# ─── Пути ───────────────────────────────────────────────────────────────────────
CONFIG_PATH = "config.json"
VIOLATIONS_DIR = "violations"
VIOLATIONS_LOG = os.path.join(VIOLATIONS_DIR, "violations_log.csv")


def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            print(f"[ҚАТЕ] config.json JSON синтаксис қатесі: {e}")
            return {}
        except Exception as e:
            print(f"[ҚАТЕ] config.json оқу қатесі: {e}")
            return {}
    return {}


def save_config(data):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def load_violations():
    violations = []
    if not os.path.exists(VIOLATIONS_LOG):
        return violations
    try:
        with open(VIOLATIONS_LOG, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                violations.append(row)
    except Exception:
        pass
    return list(reversed(violations))


def count_today_violations():
    today = datetime.now().strftime("%Y-%m-%d")
    return sum(1 for v in load_violations() if v.get("Дата/время", "").startswith(today))


def _get_first_camera_id():
    """Get the first available camera_id from shared_state or config."""
    from main import shared_state, _lock
    with _lock:
        cams = shared_state.get("cameras", {})
        if cams:
            return next(iter(cams))
    # Fallback to config
    config = load_config()
    cameras = config.get("cameras", [])
    if cameras:
        return cameras[0].get("id", "cam-001")
    return "cam-001"


def _get_camera_jpeg(camera_id):
    """Get latest JPEG bytes for a specific camera from shared_state."""
    from main import shared_state, _lock
    with _lock:
        cam_state = shared_state.get("cameras", {}).get(camera_id, {})
        return cam_state.get("jpeg_bytes")


# ─── WebSocket видео стрим (per-camera) ──────────────────────────────────────────

if WEBSOCKET_AVAILABLE:
    @sock.route("/ws/video/<camera_id>")
    def ws_video_cam(ws, camera_id):
        """
        Binary WebSocket JPEG стрим для конкретной камеры.
        Белгілі бір камера үшін екілік WebSocket JPEG ағыны.
        """
        from main import _ws_clients, _ws_clients_lock, shared_state, _lock

        frame_q: Queue = Queue(maxsize=2)
        with _ws_clients_lock:
            if camera_id not in _ws_clients:
                _ws_clients[camera_id] = []
            _ws_clients[camera_id].append(frame_q)

        total = sum(len(v) for v in _ws_clients.values())
        print(f"[WS] Клиент қосылды ({camera_id}). Барлығы: {total}")
        try:
            while True:
                try:
                    jpeg_bytes = frame_q.get(timeout=3.0)
                    ws.send(jpeg_bytes)
                except Empty:
                    # Fallback: get latest frame from shared_state
                    jpg = _get_camera_jpeg(camera_id)
                    if jpg:
                        ws.send(jpg)
                    continue
        except Exception:
            pass
        finally:
            with _ws_clients_lock:
                cam_clients = _ws_clients.get(camera_id, [])
                if frame_q in cam_clients:
                    cam_clients.remove(frame_q)
            while not frame_q.empty():
                try:
                    frame_q.get_nowait()
                except Empty:
                    break
            del frame_q
            total = sum(len(v) for v in _ws_clients.values())
            print(f"[WS] Клиент ажыратылды ({camera_id}). Қалғаны: {total}")

    @sock.route("/ws/video")
    def ws_video_default(ws):
        """Backward compat: default to first camera."""
        camera_id = _get_first_camera_id()
        ws_video_cam(ws, camera_id)

    @sock.route("/ws/stats")
    def ws_stats(ws):
        """
        WebSocket статистика — push каждые 500мс.
        Барлық камералар үшін статистика.
        """
        from main import shared_state, _lock

        while True:
            try:
                with _lock:
                    cameras_stats = {}
                    total_in_zone = 0
                    avg_fps = 0.0
                    avg_inference = 0.0
                    cam_count = 0

                    for cam_id, cam_state in shared_state.get("cameras", {}).items():
                        cam_fps = round(cam_state.get("fps", 0), 1)
                        cam_inf = round(cam_state.get("inference_ms", 0), 0)
                        cam_zone = cam_state.get("in_zone_count", 0)
                        cameras_stats[cam_id] = {
                            "fps": cam_fps,
                            "inference_ms": cam_inf,
                            "in_zone_count": cam_zone,
                            "camera_name": cam_state.get("camera_name", cam_id),
                        }
                        total_in_zone += cam_zone
                        avg_fps += cam_fps
                        avg_inference += cam_inf
                        cam_count += 1

                    if cam_count > 0:
                        avg_fps = round(avg_fps / cam_count, 1)
                        avg_inference = round(avg_inference / cam_count, 0)

                    stats = {
                        "cameras": cameras_stats,
                        "fps": avg_fps,
                        "inference_ms": avg_inference,
                        "total_violations": shared_state.get("total_violations", 0),
                        "in_zone_count": total_in_zone,
                        "engine_type": shared_state.get("engine_type", "CPU"),
                        "plate_ready": shared_state.get("plate_ready", False),
                        "running": shared_state.get("running", False),
                        "today_violations": count_today_violations(),
                    }
                ws.send(json.dumps(stats))
                time.sleep(0.5)
            except Exception:
                break


# ─── MJPEG стрим (per-camera fallback) ──────────────────────────────────────────

def generate_mjpeg(camera_id):
    """
    Event-driven MJPEG generator for a specific camera.
    """
    from main import _ws_clients, _ws_clients_lock, shared_state, _lock

    frame_q: Queue = Queue(maxsize=2)
    with _ws_clients_lock:
        if camera_id not in _ws_clients:
            _ws_clients[camera_id] = []
        _ws_clients[camera_id].append(frame_q)

    try:
        while True:
            try:
                jpeg_bytes = frame_q.get(timeout=1.0)
            except Empty:
                jpeg_bytes = _get_camera_jpeg(camera_id)
                if not jpeg_bytes:
                    blank = np.zeros((360, 640, 3), dtype=np.uint8)
                    cv2.putText(blank, "Kamera kutiliyor...", (140, 180),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 2)
                    _, buf = cv2.imencode(".jpg", blank)
                    jpeg_bytes = buf.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg_bytes
                + b"\r\n"
            )
    finally:
        with _ws_clients_lock:
            cam_clients = _ws_clients.get(camera_id, [])
            if frame_q in cam_clients:
                cam_clients.remove(frame_q)
        while not frame_q.empty():
            try:
                frame_q.get_nowait()
            except Empty:
                break
        del frame_q


# ─── REST маршруты ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    config = load_config()
    ws_enabled = WEBSOCKET_AVAILABLE
    return render_template("index.html", config=config, ws_enabled=ws_enabled)


@app.route("/video_feed/<camera_id>")
def video_feed_cam(camera_id):
    return Response(
        generate_mjpeg(camera_id),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/video_feed")
def video_feed():
    """Backward compat: default to first camera."""
    camera_id = _get_first_camera_id()
    return Response(
        generate_mjpeg(camera_id),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/cameras", methods=["GET", "POST"])
def api_cameras():
    """GET: list cameras. POST: add a new camera."""
    if request.method == "POST":
        data = request.get_json()
        if not data or not data.get("rtsp_url"):
            return jsonify({"status": "error", "message": "rtsp_url required"}), 400

        config = load_config()
        cameras = config.setdefault("cameras", [])

        # Generate unique ID
        existing_ids = {c.get("id", "") for c in cameras}
        cam_num = len(cameras) + 1
        while True:
            cam_id = f"cam-{cam_num:03d}"
            if cam_id not in existing_ids:
                break
            cam_num += 1

        # Create zones file
        zones_file = f"zones_{cam_id}.json"
        zones_path = os.path.join(os.path.dirname(os.path.abspath(CONFIG_PATH)), zones_file)
        if not os.path.exists(zones_path):
            with open(zones_path, "w", encoding="utf-8") as f:
                json.dump({"zones": []}, f, ensure_ascii=False, indent=4)

        new_cam = {
            "id": cam_id,
            "name": data.get("name", f"Camera {cam_num}"),
            "rtsp_url": data["rtsp_url"],
            "zones_file": zones_file,
            "location": data.get("location", ""),
            "gps_coords": data.get("gps_coords", ""),
        }
        cameras.append(new_cam)
        config["batch_size"] = len(cameras)
        save_config(config)
        return jsonify({"status": "ok", "camera": new_cam})

    # GET — list cameras
    config = load_config()
    cameras = config.get("cameras", [])
    if not cameras and config.get("rtsp_url"):
        cameras = [{
            "id": config.get("camera_name", "cam-001").lower().replace(" ", "-"),
            "name": config.get("camera_name", "CAM-001"),
            "location": config.get("location", ""),
        }]
    result = []
    for cam in cameras:
        result.append({
            "id": cam.get("id", ""),
            "name": cam.get("name", ""),
            "rtsp_url": cam.get("rtsp_url", ""),
            "location": cam.get("location", ""),
        })
    return jsonify(result)


@app.route("/api/cameras/<camera_id>", methods=["PUT"])
def api_camera_update(camera_id):
    """Update an existing camera."""
    data = request.get_json()
    if not data:
        return jsonify({"status": "error", "message": "No data"}), 400

    config = load_config()
    cameras = config.get("cameras", [])

    for cam in cameras:
        if cam.get("id") == camera_id:
            if "name" in data:
                cam["name"] = data["name"]
            if "rtsp_url" in data:
                cam["rtsp_url"] = data["rtsp_url"]
            if "location" in data:
                cam["location"] = data["location"]
            if "gps_coords" in data:
                cam["gps_coords"] = data["gps_coords"]
            save_config(config)
            return jsonify({"status": "ok", "camera": cam})

    return jsonify({"status": "error", "message": "Camera not found"}), 404


@app.route("/api/cameras/<camera_id>", methods=["DELETE"])
def api_camera_delete(camera_id):
    """Delete a camera."""
    config = load_config()
    cameras = config.get("cameras", [])
    original_len = len(cameras)

    config["cameras"] = [c for c in cameras if c.get("id") != camera_id]

    if len(config["cameras"]) == original_len:
        return jsonify({"status": "error", "message": "Camera not found"}), 404

    config["batch_size"] = max(1, len(config["cameras"]))
    save_config(config)
    return jsonify({"status": "ok"})


@app.route("/api/stats")
def api_stats():
    from main import shared_state, _lock

    with _lock:
        cameras_stats = {}
        total_in_zone = 0
        avg_fps = 0.0
        avg_inference = 0.0
        cam_count = 0

        for cam_id, cam_state in shared_state.get("cameras", {}).items():
            cam_fps = round(cam_state.get("fps", 0), 1)
            cam_inf = round(cam_state.get("inference_ms", 0), 0)
            cam_zone = cam_state.get("in_zone_count", 0)
            cameras_stats[cam_id] = {
                "fps": cam_fps,
                "inference_ms": cam_inf,
                "in_zone_count": cam_zone,
                "camera_name": cam_state.get("camera_name", cam_id),
            }
            total_in_zone += cam_zone
            avg_fps += cam_fps
            avg_inference += cam_inf
            cam_count += 1

        if cam_count > 0:
            avg_fps = round(avg_fps / cam_count, 1)
            avg_inference = round(avg_inference / cam_count, 0)

        stats = {
            "cameras": cameras_stats,
            "fps": avg_fps,
            "inference_ms": avg_inference,
            "total_violations": shared_state.get("total_violations", 0),
            "in_zone_count": total_in_zone,
            "engine_type": shared_state.get("engine_type", "CPU"),
            "plate_ready": shared_state.get("plate_ready", False),
            "running": shared_state.get("running", False),
            "today_violations": count_today_violations(),
        }
    return jsonify(stats)


@app.route("/api/violations")
def api_violations():
    camera_id = request.args.get("camera")
    violations = load_violations()[:50]
    if camera_id:
        violations = [v for v in violations if camera_id in v.get("Камера", "").lower()]
    return jsonify(violations)


@app.route("/api/violation_photo/<path:filename>")
def violation_photo(filename):
    filepath = os.path.join(VIOLATIONS_DIR, filename)
    if os.path.exists(filepath):
        from flask import send_file
        return send_file(filepath, mimetype="image/jpeg")
    return "", 404


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "POST":
        data = request.get_json()
        if data:
            save_config(data)
            return jsonify({"status": "ok"})
        return jsonify({"status": "error"}), 400
    return jsonify(load_config())


@app.route("/api/snapshot/<camera_id>")
def api_snapshot_cam(camera_id):
    jpeg_bytes = _get_camera_jpeg(camera_id)
    if not jpeg_bytes:
        return "", 204
    return Response(jpeg_bytes, mimetype="image/jpeg")


@app.route("/api/snapshot")
def api_snapshot():
    """Backward compat: snapshot from first camera."""
    camera_id = _get_first_camera_id()
    jpeg_bytes = _get_camera_jpeg(camera_id)
    if not jpeg_bytes:
        return "", 204
    return Response(jpeg_bytes, mimetype="image/jpeg")


@app.route("/api/zones/<camera_id>", methods=["GET", "POST"])
def api_zones_cam(camera_id):
    """Per-camera zones API."""
    config = load_config()
    cameras = config.get("cameras", [])
    zones_path = None
    for cam in cameras:
        if cam.get("id") == camera_id:
            zones_path = cam.get("zones_file")
            break
    if not zones_path:
        zones_path = f"zones_{camera_id}.json"

    if request.method == "POST":
        data = request.get_json()
        if data:
            with open(zones_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            return jsonify({"status": "ok"})
        return jsonify({"status": "error"}), 400

    if os.path.exists(zones_path):
        with open(zones_path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"zones": []})


@app.route("/api/zones", methods=["GET", "POST"])
def api_zones():
    """Backward compat: zones for first camera."""
    camera_id = _get_first_camera_id()
    return api_zones_cam(camera_id)


# ─── Запуск детектора ────────────────────────────────────────────────────────────

def start_detector():
    from main import _normalize_config, load_json, shared_state, MultiCameraDetector, ParkingViolationDetector

    try:
        config = _normalize_config(load_json(CONFIG_PATH))
        camera_count = len(config.get("cameras", []))

        if camera_count > 1:
            detector = MultiCameraDetector()
            engine = "CPU"
            if detector.using_tensorrt:
                engine = "TensorRT FP16"
            elif __import__("torch").cuda.is_available():
                engine = "CUDA"
            shared_state["engine_type"] = engine
            shared_state["plate_ready"] = detector.plate_recognizer.ready
            detector.run(headless=True)
        else:
            detector = ParkingViolationDetector()
            engine = "CPU"
            if detector.using_tensorrt:
                engine = "TensorRT FP16"
            elif __import__("torch").cuda.is_available():
                engine = "CUDA"
            shared_state["engine_type"] = engine
            shared_state["plate_ready"] = detector.plate_recognizer.ready
            detector.run(headless=True)
    except Exception as e:
        print(f"[ҚАТЕ] Детектор: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("=" * 60)
    print("  БАСҚАРУ ПАНЕЛІ — Тұрақ бұзушылықтарын анықтау жүйесі")
    print("  КӨП КАМЕРАЛЫ DASHBOARD — Мульти-камерная панель")
    print(f"  WebSocket: {'ҚОСУЛЫ' if WEBSOCKET_AVAILABLE else 'ӨШІРУЛІ (pip install flask-sock)'}")
    print("  http://localhost:5000")
    print("=" * 60)

    detector_thread = threading.Thread(target=start_detector, daemon=True)
    detector_thread.start()

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
