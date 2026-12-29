# 犬類品種辨識模型（Dog Breed Recognition with YOLO26）

上傳一張狗的照片，模型會框出照片裡的每一隻狗，標上品種和信心分數。可以辨識 130 個品種，包含台灣常見的柴犬和中華田園犬。另外做了一個 Demo 網頁，會顯示中文品種名稱，點名稱可以打開維基百科的介紹。

- 模型：Ultralytics YOLO26n（約 240 萬個參數，從 COCO 預訓練權重開始訓練）
- 資料集：[Tsinghua Dogs](https://cg.cs.tsinghua.edu.cn/ThuDogs/)（130 個品種、70,428 張照片）
- 作者：A1125526 羅寶承（課程期末專題）

## 成果

在 5,200 張沒有參與訓練的測試照片上（每個品種 40 張）：

| 指標 | 結果 |
|---|---|
| 品種正確率（每張照片取信心最高的框） | **82.7%**（4,298 / 5,200） |
| mAP50 | 0.892 |
| mAP50-95 | 0.813 |
| Precision / Recall | 0.822 / 0.846 |
| 速度（RTX 3060） | 每張約 8.9 毫秒（前處理 0.6 + 推論 7.5 + 後處理 0.8） |

- 130 個品種中，有 89 個正確率在 80% 以上。
- 台灣常見品種：柴犬 92.5%、中華田園犬 87.5%、黃金獵犬 100%；最差的是玩具貴賓犬 17.5%，大多被認成泰迪犬。
- 參考：Tsinghua Dogs 論文中只做分類的模型，正確率是 77.7%～86.4%。

訓練過程：100 個 epoch，在 RTX 3060 上約 14.5 小時。第 98 個 epoch 的驗證成績最好（mAP50 0.873、mAP50-95 0.802），存成 `best.pt`。

![訓練曲線](eval_results/training_curves.png)

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `stanford_dogs_to_yolo.py` | 把 Tsinghua Dogs（或 Stanford Dogs）轉成 YOLO 格式 |
| `train.py` | 訓練模型：保底 30 個 epoch，之後連續 20 個 epoch 沒進步就停；可以 `--resume` 接著跑 |
| `evaluate.py` | 用測試集評估，結果存到 `eval_results/` |
| `demo.py`、`demo.html` | Demo 網頁 |
| `breeds_zh.json` | 130 個品種的中文名稱 |
| `runs/detect/thudogs_n-2/weights/best.pt` | 訓練好的權重 |
| `eval_results/` | 測試成績：`summary.txt`、各品種正確率 `per_breed.csv`、最常認錯的組合 `confusions.csv`、訓練曲線 |

資料集太大，也不屬於這個專案，所以沒有放在這裡，請照下面的步驟自行下載。

## 安裝

```bash
conda create -n dogs python=3.11 -y
conda activate dogs
pip install ultralytics==8.4.193 flask
```

要用顯示卡訓練，請先到 [PyTorch 官網](https://pytorch.org/get-started/locally/) 選擇 CUDA 版本，安裝支援 CUDA 的 PyTorch。

## 只想試 Demo

不需要下載資料集：

```bash
python demo.py
```

瀏覽器會自動打開 http://127.0.0.1:5000，上傳、拖曳或貼上照片就能辨識。要關掉時在終端機按 Ctrl+C。

- `--lan`：讓同一個網路的手機也能開，網址會印在終端機上
- `--port 5000`：換連接埠
- `--model 權重檔`：指定其他權重（預設用 `runs/detect/thudogs_n*/weights/` 裡最新的 `best.pt`）

「從測試集抽一張」按鈕需要資料集；沒有資料集時，網頁會自動隱藏這個按鈕。

## 從頭重現

1. **下載資料集**：到 [Tsinghua Dogs 官網](https://cg.cs.tsinghua.edu.cn/ThuDogs/) 下載下面三個檔案，全部解壓到 `tsinghua_dogs/` 資料夾。
   - 低解析度照片：[low-resolution](https://cloud.tsinghua.edu.cn/f/80013ef29c5f42728fc8/?dl=1)（約 2.5 GB）
   - 標註：[low-annotations.zip](https://cg.cs.tsinghua.edu.cn/ThuDogs/low-annotations.zip)
   - 官方切分清單：[TrainValSplit.zip](https://cg.cs.tsinghua.edu.cn/ThuDogs/TrainValSplit.zip)
2. **轉換成 YOLO 格式**：
   ```bash
   python stanford_dogs_to_yolo.py --src tsinghua_dogs
   ```
   會產生 `tsinghua_dogs_yolo/`。官方的訓練清單抽 10% 當驗證集，官方的驗證清單當測試集：train 58,704 張、val 6,524 張、test 5,200 張。
3. **訓練**：
   ```bash
   python train.py
   ```
   結果存在 `runs/detect/thudogs_n*/`。`train.py` 預設用第一張顯示卡（`device=0`）。中斷後可以用 `python train.py --resume` 接著跑。
4. **評估**：
   ```bash
   python evaluate.py
   ```

## 已知限制

| 限制 | 改進方向 |
|---|---|
| 沒有臘腸狗、米克斯等品種，遇到時仍會猜一個最像的品種 | 收集台灣常見犬種的照片；信心太低時顯示「無法判斷」 |
| 泰迪犬和玩具貴賓犬其實是同一個品種 | 合併成「貴賓犬」，造型另外判斷 |
| 資料不平均（每個品種 200～7,449 張），大類別會吸走錯誤 | 每個品種設張數上限，或依類別加權取樣 |
| 同一隻狗可能同時被框成兩個很像的品種 | 一個框只留信心最高的品種（`agnostic_nms=True`），第二名改用文字列出 |
| 合照裡又小又擠的狗容易漏掉（訓練照片每張只有一隻狗） | 補充多隻狗同框的照片來訓練 |
| 只用了最小的 YOLO26n | 換成 YOLO26s 等較大的版本 |

## 來源

- 資料集：Ding-Nan Zou, Song-Hai Zhang, Tai-Jiang Mu, Min Zhang. *A new dataset of dog breed images and a benchmark for fine-grained classification*. Computational Visual Media, 6(4): 477–487, 2020. 資料集僅供學術用途，請依官網規定使用。
- 模型與訓練框架：[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)（AGPL-3.0）
- 期中階段曾使用 [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/)（Khosla et al., 2011），轉換程式也支援這個資料集。