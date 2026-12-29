"""
訓練犬種偵測模型（Ultralytics YOLO26），加上「保底 epoch」的提早停止：
  - 前 MIN_EPOCHS 個 epoch 一定會跑完，不會提早停止。
  - 之後只要驗證集的 mAP50-95 連續 PATIENCE 個 epoch 沒有刷新最佳成績，就停止訓練。
  - 不管在第幾個 epoch 停，runs/detect/<NAME>/weights/best.pt 都是驗證成績最好的那一版。

用法：在專案資料夾、提示字元前面是 (dogs) 時執行
    python train.py
暫停：按 Ctrl+C。等一個 epoch 跑完、印出驗證成績後再按，損失最少。
接著跑：python train.py --resume（從最後一個跑完的 epoch 繼續，設定和原本一樣）
"""
import sys
from pathlib import Path

from ultralytics import YOLO

DATA = "tsinghua_dogs_yolo/tsinghua_dogs.yaml"  # 改回 Stanford Dogs：stanford_dogs_yolo/stanford_dogs.yaml
MODEL = "yolo26n.pt"  # 想更準可以換 yolo26s.pt（比較慢、比較吃顯示卡記憶體）
NAME = "thudogs_n"  # 結果會存到 runs/detect/thudogs_n
EPOCHS = 100  # 學習率會照這個數字慢慢降低，最後 10 個 epoch 會關掉 mosaic 資料增強
MIN_EPOCHS = 30  # 保底：前 30 個 epoch 不會提早停止
PATIENCE = 20  # 之後連續幾個 epoch 沒進步就停止


def enforce_min_epochs(trainer):
    """每個 epoch 結束時，Ultralytics 會先判斷要不要提早停止（trainer.stop），接著才呼叫這個函式。"""
    done = trainer.epoch + 1
    if trainer.stop and done < MIN_EPOCHS:
        print(f"\n[保底] 第 {done} 個 epoch 觸發了提早停止，但還沒到第 {MIN_EPOCHS} 個 epoch，繼續訓練")
        trainer.stop = False


if __name__ == "__main__":  # Windows 一定要有這行，不然載入資料的子行程會出錯
    if "--resume" in sys.argv:  # 從最近一次訓練存下的 last.pt 接著跑
        lasts = sorted(Path("runs/detect").glob(f"{NAME}*/weights/last.pt"), key=lambda p: p.stat().st_mtime)
        if not lasts:
            raise SystemExit(f"找不到 runs/detect/{NAME}*/weights/last.pt，沒有可以接著跑的訓練")
        print(f"從 {lasts[-1]} 接著訓練")
        model = YOLO(str(lasts[-1]))
        model.add_callback("on_fit_epoch_end", enforce_min_epochs)
        model.train(resume=True)
    else:
        model = YOLO(MODEL)
        model.add_callback("on_fit_epoch_end", enforce_min_epochs)
        model.train(data=DATA, epochs=EPOCHS, patience=PATIENCE, imgsz=640, batch=16, device=0, name=NAME)