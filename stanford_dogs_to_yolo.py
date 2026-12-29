"""
把 Stanford Dogs 或 Tsinghua Dogs 轉成 Ultralytics YOLO 可以直接訓練的格式。

--src 指向解壓後的資料夾，腳本會自動判斷是哪一種來源：
  1. 官方版或 Kaggle 版：裡面有 Images（或 images/Images）和 Annotation（或 annotations/Annotation）。
     官方版另外有 lists.tar 解出來的 train_list.mat、test_list.mat。
  2. Hugging Face 鏡像 Alanox/stanford-dogs：裡面有 metadata.csv，以及 images.tar.gz 解出來的圖片。
  3. Tsinghua Dogs：裡面有低解析度圖片、標註檔（每張圖一個 xml），以及 TrainValSplit.zip
     解出來的 train.lst、validation.lst。子資料夾叫什麼名字都可以，腳本會自己找。

用法（CMD 或 PowerShell）：
    物件偵測（框出狗 + 判斷品種）： python stanford_dogs_to_yolo.py --src stanford_dogs
    影像分類（整張圖只判斷品種）： python stanford_dogs_to_yolo.py --src stanford_dogs --task classify
    Tsinghua Dogs：               python stanford_dogs_to_yolo.py --src tsinghua_dogs

切分方式：
    找得到 train_list.mat / test_list.mat：官方 test 原封不動當 test；官方 train 每個品種抽 10% 當 val。
    找不到（Kaggle 版、Hugging Face 鏡像）：照官方的比例自己切，每個品種隨機抽 100 張當訓練用
    （其中 10% 當 val），其餘當 test。
    Tsinghua Dogs：官方 validation.lst（每個品種 40 張）原封不動當 test；官方 train.lst 每個品種抽 10% 當 val。
    想縮短訓練時間可以加 --max-per-class 1000：每個品種最多只取 1000 張當訓練用。
需要的套件（scipy、PyYAML、Pillow）裝 ultralytics 時都會一起裝好。
"""
import argparse
import ast
import csv
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

IMG_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_path(src, *candidates):
    """依序找第一個存在的路徑，例如 Images 或 images/Images。"""
    for c in candidates:
        if (src / c).exists():
            return src / c
    return None


def read_split(mat_path):
    # 每一筆長得像 "n02085620-Chihuahua/n02085620_5927"（不含副檔名），只取檔名部分當 key
    import scipy.io

    mat = scipy.io.loadmat(str(mat_path))
    return [str(item[0][0]).split("/")[-1] for item in mat["annotation_list"]]


def read_xml_boxes(xml_path):
    """PASCAL VOC 標註檔 -> [(xmin, ymin, xmax, ymax), ...]；一張圖可能有好幾隻狗。"""
    boxes = []
    for obj in ET.parse(xml_path).getroot().iter("object"):
        b = obj.find("bndbox")
        boxes.append(tuple(float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")))
    return boxes


def to_yolo_lines(boxes, img_w, img_h, cls):
    """像素座標的框 -> YOLO 標籤行：類別 中心x 中心y 寬 高（都除以圖片寬高，介於 0~1）。"""
    lines = []
    for x1, y1, x2, y2 in boxes:
        # 有些框會超出圖片邊界，先夾回圖片範圍內
        x1, x2 = sorted((min(max(float(x1), 0.0), img_w), min(max(float(x2), 0.0), img_w)))
        y1, y2 = sorted((min(max(float(y1), 0.0), img_h), min(max(float(y2), 0.0), img_h)))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(
            f"{cls} {(x1 + x2) / 2 / img_w:.6f} {(y1 + y2) / 2 / img_h:.6f} "
            f"{(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}"
        )
    return lines


def load_official(images_dir, annos_dir):
    """官方版 / Kaggle 版。回傳 {檔名: (品種, 圖片路徑, 框或 None)}。"""
    records = {}
    for folder in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        breed = folder.name.split("-", 1)[1]  # "n02086240-Shih-Tzu" -> "Shih-Tzu"
        for img in sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_SUFFIXES):
            xml = annos_dir / folder.name / img.stem if annos_dir else None
            boxes = read_xml_boxes(xml) if xml is not None and xml.exists() else None
            records[img.stem] = (breed, img, boxes)
    return records


def load_hf(src, csv_path):
    """Hugging Face 鏡像 Alanox/stanford-dogs。metadata.csv 欄位：name, annotations, target。"""
    by_name = {}
    for p in src.rglob("*"):  # 不管 images.tar.gz 解出來是哪種資料夾結構，都用檔名對應
        if p.suffix.lower() in IMG_SUFFIXES and p.is_file():
            by_name.setdefault(p.name, p)
    records, missing = {}, 0
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            img = by_name.get(row["name"].strip())
            if img is None:
                missing += 1
                continue
            boxes = [tuple(b) for b in ast.literal_eval(row["annotations"])]  # "[[x1, y1, x2, y2], ...]"
            records[Path(row["name"]).stem] = (row["target"].strip(), img, boxes)
    if missing:
        print(f"注意：metadata.csv 裡有 {missing} 筆找不到對應的圖片，已略過")
    return records


def read_lst(lst_path):
    """Tsinghua Dogs 的切分清單，每行像 ".//1043-n000001-Shiba_Dog/n100001.jpeg"。
    回傳 [(品種資料夾, 不含副檔名的檔名), ...]。"""
    items = []
    with open(lst_path, encoding="utf-8-sig") as f:
        for line in f:
            parts = [p for p in line.strip().replace("\\", "/").split("/") if p not in ("", ".")]
            if len(parts) >= 2:
                items.append((parts[-2], Path(parts[-1]).stem))
    return items


def read_tsinghua_xml(xml_path):
    """Tsinghua Dogs 標註檔 -> (全身框 [(xmin, ymin, xmax, ymax), ...], 標註檔記錄的圖片寬高或 None)。
    bodybndbox 是全身框、headbndbox 是頭部框，這裡只用全身框。"""
    data = Path(xml_path).read_bytes()
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, ValueError, LookupError):
        # 檔頭宣告了 Python 不支援的編碼時，去掉宣告再讀；框的座標都是數字，不受影響
        root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", data.decode("utf-8", errors="ignore")))
    tags = list(root.iter("bodybndbox")) or list(root.iter("bndbox"))
    boxes = [tuple(float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")) for b in tags]
    w, h = root.findtext(".//size/width"), root.findtext(".//size/height")
    size = (float(w), float(h)) if w and h else None
    return boxes, (size if size and min(size) > 0 else None)


def load_tsinghua(src, lst_paths):
    """Tsinghua Dogs。整個資料集的檔名都不重複，所以圖片和標註檔直接用檔名對應；品種取自清單裡的資料夾名稱。"""
    imgs, xmls = {}, {}
    for p in src.rglob("*"):
        if p.suffix.lower() in IMG_SUFFIXES and p.is_file():
            imgs.setdefault(p.stem, p)
        elif p.suffix.lower() == ".xml":
            stem = p.name[:-4]  # 標註檔可能叫 n100001.jpeg.xml 或 n100001.xml
            xmls.setdefault(Path(stem).stem if Path(stem).suffix.lower() in IMG_SUFFIXES else stem, p)
    records, missing, broken, bad, n_scaled, n_outside = {}, 0, 0, [], 0, 0
    for lst in lst_paths:
        for folder, stem in read_lst(lst):
            img = imgs.get(stem)
            if img is None:
                missing += 1
                continue
            breed = re.sub(r"^\d+-n\d+-", "", folder)  # "1043-n000001-Shiba_Dog" -> "Shiba_Dog"
            boxes = None
            if stem in xmls:
                try:
                    boxes, xml_size = read_tsinghua_xml(xmls[stem])
                    if not boxes:
                        raise ValueError("裡面找不到 bodybndbox")
                except Exception as e:  # 格式跟預期不同：記下來，最後印一個範例
                    bad.append((xmls[stem], e))
                    boxes = None
            if boxes:
                try:
                    with Image.open(img) as im:
                        w, h = im.size
                except OSError:  # 壞掉或不是圖片的檔案
                    broken += 1
                    continue
                if max(max(b[0], b[2]) for b in boxes) > w * 1.05 or max(max(b[1], b[3]) for b in boxes) > h * 1.05:
                    if xml_size and xml_size != (w, h):  # 座標是另一種解析度：照標註檔記錄的尺寸換算
                        sx, sy = w / xml_size[0], h / xml_size[1]
                        boxes = [(x1 * sx, y1 * sy, x2 * sx, y2 * sy) for x1, y1, x2, y2 in boxes]
                        n_scaled += 1
                    else:
                        n_outside += 1
            records[stem] = (breed, img, boxes)
    if missing:
        print(f"注意：清單裡有 {missing} 張找不到圖片，已略過")
    if broken:
        print(f"注意：{broken} 張圖片打不開（檔案損壞），已略過")
    if not xmls:
        print(f"注意：在 {src} 裡找不到任何 .xml 標註檔")
    if bad:
        print(f"注意：{len(bad)} 個標註檔讀不懂，例如 {bad[0][0]}（{bad[0][1]}），內容開頭：")
        print(Path(bad[0][0]).read_text(encoding="utf-8", errors="ignore")[:600])
    if n_scaled:
        print(f"注意：{n_scaled} 個標註檔的座標是另一種解析度，已照標註檔記錄的圖片尺寸換算")
    if n_outside:
        print(f"注意：{n_outside} 張圖的框超出圖片範圍（會夾回圖片內）；如果數量很多，可能是圖片和標註的解析度不一致")
    return records


def main():
    ap = argparse.ArgumentParser(description="把 Stanford Dogs / Tsinghua Dogs 轉成 Ultralytics YOLO 格式")
    ap.add_argument("--src", default="stanford_dogs", help="解壓後的 Stanford Dogs 或 Tsinghua Dogs 資料夾")
    ap.add_argument("--dst", default=None,
                    help="輸出資料夾（預設 stanford_dogs_yolo / tsinghua_dogs_yolo，分類任務是 ..._cls）")
    ap.add_argument("--task", choices=["detect", "classify"], default="detect")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="訓練用的圖片裡，每個品種抽多少比例當 val")
    ap.add_argument("--train-per-class", type=int, default=100,
                    help="沒有官方清單時，每個品種抽幾張當訓練用（官方是 100）")
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="每個品種最多取幾張當訓練用（含 val），0 表示不限；可以縮短 Tsinghua Dogs 的訓練時間")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src)

    # 1. 讀資料：自動判斷來源
    csv_path = find_path(src, "metadata.csv")
    images_dir = find_path(src, "Images", "images/Images")
    thu_lists = [next(src.rglob(n), None) for n in ("train.lst", "validation.lst")]  # Tsinghua Dogs 的切分清單
    is_thu = csv_path is None and all(thu_lists)
    if csv_path:
        print("來源：Hugging Face 鏡像（metadata.csv）")
        records = load_hf(src, csv_path)
    elif is_thu:
        print("來源：Tsinghua Dogs（train.lst / validation.lst）")
        records = load_tsinghua(src, thu_lists)
    elif images_dir:
        annos_dir = find_path(src, "Annotation", "annotations/Annotation")
        print(f"來源：官方 / Kaggle 版（{images_dir}）")
        if annos_dir is None and args.task == "detect":
            raise SystemExit(f"在 {src} 找不到 Annotation 資料夾，物件偵測需要框的標註")
        records = load_official(images_dir, annos_dir)
    else:
        raise SystemExit(f"在 {src} 裡找不到 Images 資料夾、metadata.csv 或 train.lst，請確認資料已經解壓到 {src}")
    if not records:
        raise SystemExit(f"在 {src} 裡沒有讀到任何圖片")
    if args.task == "detect" and not any(r[2] for r in records.values()):
        raise SystemExit("所有圖片都沒有對應到框的標註，請確認標註檔已經解壓到同一個資料夾")
    name = "tsinghua_dogs" if is_thu else "stanford_dogs"
    dst = Path(args.dst or f"{name}_{'yolo' if args.task == 'detect' else 'cls'}").resolve()

    breeds = sorted({r[0] for r in records.values()}, key=str.lower)
    cls_of = {b: i for i, b in enumerate(breeds)}
    names = dict(enumerate(breeds))

    # 2. 切分：先決定「訓練用」和 test，再從訓練用裡每個品種抽一部分當 val
    rng = random.Random(args.seed)
    train_mat = find_path(src, "train_list.mat", "lists/train_list.mat")
    test_mat = find_path(src, "test_list.mat", "lists/test_list.mat")
    if is_thu:
        print("切分：官方 train.lst 當訓練用，官方 validation.lst 當 test")
        pool = [k for _, k in read_lst(thu_lists[0]) if k in records]
        test = [k for _, k in read_lst(thu_lists[1]) if k in records]
    elif train_mat and test_mat:
        print("切分：使用官方 train_list.mat / test_list.mat")
        pool = [k for k in read_split(train_mat) if k in records]
        test = [k for k in read_split(test_mat) if k in records]
    else:
        print(f"切分：找不到官方清單，改成每個品種隨機抽 {args.train_per_class} 張當訓練用，其餘當 test")
        by_breed = defaultdict(list)
        for k, r in records.items():
            by_breed[r[0]].append(k)
        pool, test = [], []
        for b in breeds:
            keys = sorted(by_breed[b])
            rng.shuffle(keys)
            n = min(args.train_per_class, len(keys) - 1)  # 每個品種至少留一張當 test
            pool += keys[:n]
            test += keys[n:]

    by_breed = defaultdict(list)
    for k in pool:
        by_breed[records[k][0]].append(k)
    splits = {"train": [], "val": [], "test": test}
    for b in breeds:
        keys = sorted(by_breed[b])
        rng.shuffle(keys)
        if args.max_per_class:
            keys = keys[:args.max_per_class]
        n_val = round(len(keys) * args.val_ratio)
        splits["val"] += keys[:n_val]
        splits["train"] += keys[n_val:]

    # 3. 輸出
    for split, keys in splits.items():
        if args.task == "detect":
            (dst / "images" / split).mkdir(parents=True, exist_ok=True)
            (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_boxes = n_missing = 0
        for i, key in enumerate(keys, 1):
            breed, img, boxes = records[key]
            if args.task == "classify":
                out = dst / split / re.sub(r'[<>:"/\\|?*]', "_", breed)  # 品種名稱當資料夾名
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img, out / img.name)
            else:
                if boxes is None:
                    n_missing += 1
                    continue
                with Image.open(img) as im:  # 用實際圖片尺寸
                    w, h = im.size
                lines = to_yolo_lines(boxes, w, h, cls_of[breed])
                n_boxes += len(lines)
                shutil.copy2(img, dst / "images" / split / img.name)
                label = dst / "labels" / split / f"{img.stem}.txt"
                label.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
            if i % 500 == 0:
                print(f"{split}: {i}/{len(keys)}", end="\r", flush=True)
        msg = f"{split:5s}: {len(keys) - n_missing:6d} 張"
        if args.task == "detect":
            msg += f"，{n_boxes} 個框" + (f"（{n_missing} 張找不到標註，已略過）" if n_missing else "")
        print(msg + " " * 10)
        if args.task == "detect" and n_boxes < 0.9 * (len(keys) - n_missing):
            print(f"注意：{split} 的框比圖片少很多，標註格式可能跟預期不同，請檢查標註檔")
    print(f"品種數：{len(breeds)}")

    if args.task == "detect":
        # path 寫絕對路徑：相對路徑會被 Ultralytics 當成相對於它自己的 datasets 資料夾
        cfg = {"path": dst.as_posix(), "train": "images/train", "val": "images/val",
               "test": "images/test", "names": names}
        yaml_path = dst / f"{name}.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        print(f"完成！訓練時用 data={yaml_path}")
    else:
        print(f"完成！訓練時用 data={dst}")


if __name__ == "__main__":
    main()