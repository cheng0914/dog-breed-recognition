"""
用 test 集評估訓練好的模型，產生期末報告要用的數據。

用法：在專案資料夾、提示字元前面是 (dogs) 時執行
    python evaluate.py
大約幾分鐘。結果存在 eval_results 資料夾：
    summary.txt          重點數字：訓練過程、test 成績、最準和最不準的品種、最常認錯的組合
    per_breed.csv        每個品種的正確率與 AP（Excel 可以直接開）
    confusions.csv       認錯的組合與次數
    training_curves.png  訓練過程的曲線（從訓練結果資料夾複製過來；有的版本是 .svg）
    test/                Ultralytics 產生的圖：混淆矩陣、PR 曲線等

test 集是官方 validation.lst 的 5,200 張（每個品種 40 張），訓練時完全沒用到。
"""
import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
OUT = Path("eval_results")
LOW_CONF = 0.25  # Demo 網頁預設的信心門檻
# 台灣常見的品種，另外列出來
COMMON = ["Shiba_Dog", "chinese_rural_dog", "teddy", "toy_poodle", "golden_retriever", "Labrador_retriever",
          "Pomeranian", "Pembroke", "Siberian_husky", "beagle", "French_bulldog", "Maltese_dog", "Bichon_Frise",
          "Chihuahua", "Shih_Tzu", "miniature_schnauzer"]
# 期中預報預測會搞混的組合
SIMILAR = [["Siberian_husky", "malamute", "Eskimo_dog"], ["Norfolk_terrier", "Norwich_terrier"],
           ["Pembroke", "Cardigan"], ["toy_poodle", "miniature_poodle", "standard_poodle", "teddy"]]


def find_model(path):
    if path:
        return Path(path)
    found = sorted(Path("runs/detect").glob("thudogs_n*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit("找不到 runs/detect/thudogs_n*/weights/best.pt，請用 --model 指定權重檔")
    return found[-1]


def training_summary(run_dir, arch):
    """從訓練結果資料夾的 results.csv、args.yaml 整理訓練過程。"""
    lines = []
    args = {}
    if (run_dir / "args.yaml").exists():
        args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8")) or {}
    rows = []
    if (run_dir / "results.csv").exists():
        with open(run_dir / "results.csv", encoding="utf-8") as f:
            rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    if rows:
        key = "metrics/mAP50-95(B)"
        best = max(rows, key=lambda r: float(r.get(key, 0) or 0))
        lines.append(f"共訓練 {len(rows)} 個 epoch（設定最多 {args.get('epochs', '?')} 個），"
                     f"驗證集成績最好的是第 {int(float(best['epoch']))} 個 epoch")
        lines.append(f"驗證集最佳成績：mAP50 = {float(best['metrics/mAP50(B)']):.3f}，"
                     f"mAP50-95 = {float(best[key]):.3f}")
        if "time" in rows[0]:
            # time 是累計秒數；用 --resume 接著跑時會從 0 重新計算，所以分段加總
            total, prev = 0.0, 0.0
            for r in rows:
                t = float(r["time"] or 0)
                total += t - prev if t >= prev else t
                prev = t
            lines.append(f"訓練時間：約 {total / 3600:.1f} 小時")
    if args:
        lines.append(f"設定：{arch}、imgsz {args.get('imgsz')}、"
                     f"batch {args.get('batch')}、patience {args.get('patience')}（保底 30 個 epoch 寫在 train.py）")
    return lines


def main():
    ap = argparse.ArgumentParser(description="用 test 集評估模型")
    ap.add_argument("--model", default=None, help="權重檔（預設：runs/detect/thudogs_n*/weights/ 裡最新的 best.pt）")
    ap.add_argument("--data", default="tsinghua_dogs_yolo/tsinghua_dogs.yaml")
    args = ap.parse_args()

    model_path = find_model(args.model)
    run_dir = model_path.parent.parent
    model = YOLO(str(model_path))
    names = model.names
    arch = Path(str(getattr(model.model, "yaml", {}).get("yaml_file", ""))).stem.replace("yolo", "YOLO")  # 例如 YOLO26n
    idx = {v: k for k, v in names.items()}
    zh_path = HERE / "breeds_zh.json"
    zh = json.loads(zh_path.read_text(encoding="utf-8")) if zh_path.exists() else {}
    label = lambda i: f"{zh.get(names[i], names[i])}（{names[i]}）" if i is not None else "沒有框"
    OUT.mkdir(exist_ok=True)

    # 1. mAP：Ultralytics 內建的評估，用 test 集
    print("1/2 計算 mAP……")
    m = model.val(data=args.data, split="test", imgsz=640, batch=16, project=str(OUT.resolve()), name="test",
                  exist_ok=True, plots=True, verbose=False)
    ap50 = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
    ap5095 = dict(zip(m.box.ap_class_index.tolist(), m.box.ap.tolist()))

    # 2. 品種正確率：每張 test 圖取信心最高的框，看品種對不對
    print("2/2 計算品種正確率……")
    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    img_dir = Path(cfg.get("path") or Path(args.data).parent) / cfg["test"]
    lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
    total, right, pairs = Counter(), Counter(), Counter()
    low, ms = 0, Counter()
    for r in model.predict(source=str(img_dir), conf=0.001, imgsz=640, stream=True, verbose=False):
        lbl = lbl_dir / f"{Path(r.path).stem}.txt"
        parts = lbl.read_text().split() if lbl.exists() else []
        if not parts:
            continue
        t = int(parts[0])
        total[t] += 1
        ms.update(r.speed)
        if len(r.boxes) == 0:
            pairs[(t, None)] += 1
            continue
        k = int(r.boxes.conf.argmax())
        p, conf = int(r.boxes.cls[k]), float(r.boxes.conf[k])
        low += conf < LOW_CONF
        if p == t:
            right[t] += 1
        else:
            pairs[(t, p)] += 1
    n, n_right = sum(total.values()), sum(right.values())
    if not n:
        raise SystemExit(f"在 {img_dir} 找不到有標註的 test 圖片")
    acc = {t: right[t] / total[t] for t in total}

    # 輸出 CSV
    order = sorted(total, key=lambda t: (-acc[t], names[t].lower()))
    with open(OUT / "per_breed.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["品種", "breed", "test 張數", "答對張數", "正確率", "AP50", "AP50-95"])
        for t in order:
            w.writerow([zh.get(names[t], names[t]), names[t], total[t], right[t], f"{acc[t]:.3f}",
                        f"{ap50.get(t, 0):.3f}", f"{ap5095.get(t, 0):.3f}"])
    with open(OUT / "confusions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["正確品種", "被認成", "次數"])
        for (t, p), c in pairs.most_common():
            w.writerow([label(t), label(p), c])
    for ext in ("png", "svg"):  # 訓練曲線圖，Ultralytics 版本不同副檔名可能不同
        if (run_dir / f"results.{ext}").exists():
            shutil.copy(run_dir / f"results.{ext}", OUT / f"training_curves.{ext}")

    # 輸出 summary.txt
    dev = f"GPU（{torch.cuda.get_device_name(0)}）" if torch.cuda.is_available() else "CPU"
    s = [f"模型：{model_path.as_posix()}（{arch}）", "", "【訓練過程】", *training_summary(run_dir, arch), "",
         f"【test 集成績】{n} 張，訓練時完全沒用到",
         f"mAP50 = {m.box.map50:.3f}",
         f"mAP50-95 = {m.box.map:.3f}",
         f"Precision = {m.box.mp:.3f}，Recall = {m.box.mr:.3f}",
         f"品種正確率（每張取信心最高的框）= {n_right / n:.1%}（{n_right} / {n}）",
         f"  其中最高信心低於 {LOW_CONF:.0%} 的有 {low} 張，Demo 網頁預設不會顯示這些框",
         f"平均每張耗時（{dev}）：前處理 {ms['preprocess'] / n:.1f} ms、推論 {ms['inference'] / n:.1f} ms、"
         f"後處理 {ms['postprocess'] / n:.1f} ms",
         "", "【最準的 10 個品種】"]
    s += [f"{label(t)}：{acc[t]:.0%}（{right[t]}/{total[t]}）" for t in order[:10]]
    s += ["", "【最不準的 10 個品種】"]
    s += [f"{label(t)}：{acc[t]:.0%}（{right[t]}/{total[t]}）" for t in order[::-1][:10]]
    s += ["", "【最常認錯的 15 組】"]
    s += [f"{label(t)} 被認成 {label(p)}：{c} 次" for (t, p), c in pairs.most_common(15)]
    s += ["", "【台灣常見品種】"]
    s += [f"{label(idx[b])}：{acc[idx[b]]:.0%}（{right[idx[b]]}/{total[idx[b]]}）" for b in COMMON if idx.get(b) in total]
    s += ["", "【期中預報預測會搞混的組合】"]
    for group in SIMILAR:
        ids = [idx[b] for b in group if idx.get(b) in total]
        s.append("、".join(f"{label(i)} {acc[i]:.0%}" for i in ids))
        s += [f"  {label(a)} 被認成 {label(b)}：{pairs[(a, b)]} 次" for a in ids for b in ids if a != b and pairs[(a, b)]]
    (OUT / "summary.txt").write_text("\n".join(s) + "\n", encoding="utf-8")
    print("\n".join(s))
    print(f"\n完成！結果都在 {OUT.resolve()}")


if __name__ == "__main__":
    main()