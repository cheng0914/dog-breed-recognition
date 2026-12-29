"""
犬種辨識 Demo 網頁：上傳一張照片，框出每一隻狗，用中文顯示品種與信心分數。
也可以從測試集隨機抽一張，看模型答對還是答錯。

用法：在專案資料夾、提示字元前面是 (dogs) 時執行
    pip install flask        （只有第一次需要）
    python demo.py
瀏覽器會自動打開 http://127.0.0.1:5000，要關掉時在終端機按 Ctrl+C。

選項：
    --model 權重檔   預設用 runs/detect/thudogs_n*/weights/ 裡最新的 best.pt
    --data  設定檔   從這份資料集的 test 隨機抽圖，預設 tsinghua_dogs_yolo/tsinghua_dogs.yaml
    --port  5000
    --lan            讓連同一個網路的手機也能開，網址會印在終端機上

demo.html（網頁）和 breeds_zh.json（品種中文名稱）要跟這支程式放在同一個資料夾。
"""
import argparse
import base64
import io
import json
import logging
import random
import re
import socket
import threading
import time
import webbrowser
from pathlib import Path

import torch
import yaml
from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MIN_CONF = 0.05  # 先留下信心 5% 以上的框，要顯示哪些由網頁上的「信心門檻」決定
MAX_DETS = 20  # 一張照片最多回傳幾個框
SHOW_SIDE = 1280  # 傳回網頁顯示的照片，最長邊縮到這個大小
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 上傳上限 25 MB
S = {}  # 啟動時載入的模型、品種中文名稱、測試集
lock = threading.Lock()  # 一次只讓一張照片進模型


def zh_name(en):
    return S["zh"].get(en, en.replace("_", " "))


def predict(img):
    """PIL 圖片 -> 網頁需要的結果：框（0～1 的比例座標）、品種、信心分數、顯示用的照片。"""
    icc = img.info.get("icc_profile")  # 照片的色彩描述檔，存回去顏色才不會跑掉
    img = ImageOps.exif_transpose(img).convert("RGB")  # 手機照片常帶旋轉資訊，先轉正
    with lock:
        t0 = time.perf_counter()
        r = S["model"].predict(img, conf=MIN_CONF, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
    dets = []
    for box, conf, cls in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        en = S["model"].names[int(cls)]
        dets.append({"box": [round(v, 4) for v in box], "conf": round(conf, 4), "en": en, "zh": zh_name(en)})
    dets.sort(key=lambda d: d["conf"], reverse=True)

    show = img.copy()
    show.thumbnail((SHOW_SIDE, SHOW_SIDE))
    buf = io.BytesIO()
    show.save(buf, "JPEG", quality=88, **({"icc_profile": icc} if icc else {}))
    return {
        "image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        "detections": dets[:MAX_DETS],
        "ms": round(ms, 1),
    }


@app.get("/")
def index():
    return send_file(HERE / "demo.html")


@app.get("/api/info")
def api_info():
    names = S["model"].names
    return jsonify(
        arch=S["arch"],
        model=S["model_path"],
        classes=len(names),
        device=S["device"],
        tests=len(S["tests"]),
        breeds=[{"en": names[i], "zh": zh_name(names[i])} for i in sorted(names)],
    )


@app.post("/api/predict")
def api_predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="沒有收到照片，請再選一次。"), 400
    try:
        img = Image.open(f.stream)
        img.load()
    except Exception:
        return jsonify(error="這個檔案打不開，請換成 JPG 或 PNG 照片。"), 400
    return jsonify(predict(img))


@app.get("/api/random")
def api_random():
    if not S["tests"]:
        return jsonify(error="找不到測試集的照片，請確認 tsinghua_dogs_yolo 資料夾還在。"), 404
    img_path = random.choice(S["tests"])
    truth = None
    label = S["labels_dir"] / f"{img_path.stem}.txt"
    parts = label.read_text().split() if label.exists() else []
    if parts:
        en = S["model"].names[int(parts[0])]
        truth = {"en": en, "zh": zh_name(en)}
    with Image.open(img_path) as img:
        out = predict(img)
    out.update(truth=truth, file=img_path.name)
    return jsonify(out)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="照片超過 25 MB，請換一張小一點的。"), 413


def find_model(path):
    if path:
        return Path(path)
    found = sorted(Path("runs/detect").glob("thudogs_n*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit("找不到 runs/detect/thudogs_n*/weights/best.pt，請用 --model 指定權重檔")
    return found[-1]


def find_tests(data):
    """從資料集設定檔找出 test 的照片與標註；找不到就回傳空的，網頁會隱藏「從測試集抽一張」。"""
    try:
        cfg = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
        img_dir = Path(cfg.get("path") or Path(data).parent) / cfg["test"]
    except Exception:
        return [], None
    if not img_dir.is_dir():
        return [], None
    labels_dir = img_dir.parent.parent / "labels" / img_dir.name  # images/test -> labels/test
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_SUFFIXES), labels_dir


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # 不會真的送出資料，只是讓系統選出對外的網路卡
        return s.getsockname()[0]
    except OSError:
        return "這台電腦的IP"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(description="犬種辨識 Demo 網頁")
    ap.add_argument("--model", default=None, help="權重檔（預設：runs/detect/thudogs_n*/weights/ 裡最新的 best.pt）")
    ap.add_argument("--data", default="tsinghua_dogs_yolo/tsinghua_dogs.yaml", help="資料集設定檔，用來從 test 隨機抽圖")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--lan", action="store_true", help="讓連同一個網路的手機也能開")
    ap.add_argument("--no-browser", action="store_true", help="不要自動打開瀏覽器")
    args = ap.parse_args()

    model_path = find_model(args.model)
    print(f"載入模型：{model_path}")
    model = YOLO(str(model_path))
    model.predict(Image.new("RGB", (640, 480)), verbose=False)  # 暖機，第一張照片才不會特別慢
    arch = Path(str(getattr(model.model, "yaml", {}).get("yaml_file", ""))).stem  # 例如 yolo26n
    S.update(
        model=model,
        model_path=model_path.as_posix(),
        arch=re.sub(r"^yolo", "YOLO", arch) or model_path.name,
        device=f"GPU（{torch.cuda.get_device_name(0)}）" if torch.cuda.is_available() else "CPU",
    )
    zh_path = HERE / "breeds_zh.json"
    S["zh"] = json.loads(zh_path.read_text(encoding="utf-8")) if zh_path.exists() else {}
    S["tests"], S["labels_dir"] = find_tests(args.data)

    url = f"http://127.0.0.1:{args.port}"
    print(f"運算裝置：{S['device']}，測試集：{len(S['tests'])} 張")
    print(f"Demo 網頁：{url}")
    if args.lan:
        print(f"手機（連同一個網路）：http://{lan_ip()}:{args.port}")
    print("要關掉時按 Ctrl+C")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # 不要每個請求都印一行
    app.run(host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()