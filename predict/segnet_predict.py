import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

IMG_SIZE = 512
THRESH   = 0.5
EPS      = 1e-8

IMG_DIR  = r"D:\ICBDA\STARE_test_20\image"
MASK_DIR = r"D:\ICBDA\STARE_test_20\mask"

BEST_MODEL_FILE = r"D:\ICBDA\bestmodel\DRIVE+STARE_segnet_5.pt"
CSV_PATH        = r"D:\ICBDA\domain_shift.csv"

USE_AMP = True         
WARMUP_ITERS = 10
BENCH_ITERS  = 50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用裝置：", device)

def clahe_on_bgr_labL(img_bgr_uint8, clip=2.0, grid=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    lab = cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    out_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out_bgr

def preprocess_image_like_training(img_bgr_uint8):
    """
    Training preprocess:
      read BGR -> resize -> CLAHE on LAB-L -> BGR->RGB -> /255 -> CHW tensor
    """
    img = cv2.resize(img_bgr_uint8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img = clahe_on_bgr_labL(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()  # [1,3,H,W]
    return x

def preprocess_mask(mask_gray_uint8):
    mask = cv2.resize(mask_gray_uint8, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.float32)
    y = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()     # [1,1,H,W]
    return y

# ============================================================
# SegNet
# ============================================================
def conv_bn_relu(in_ch, out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class SegNet(nn.Module):
    def __init__(self, img_ch=3, output_ch=1):
        super().__init__()

        self.enc1 = nn.Sequential(conv_bn_relu(img_ch, 64),  conv_bn_relu(64, 64))
        self.pool1 = nn.MaxPool2d(2, stride=2, return_indices=True)

        self.enc2 = nn.Sequential(conv_bn_relu(64, 128),     conv_bn_relu(128, 128))
        self.pool2 = nn.MaxPool2d(2, stride=2, return_indices=True)

        self.enc3 = nn.Sequential(conv_bn_relu(128, 256),    conv_bn_relu(256, 256), conv_bn_relu(256, 256))
        self.pool3 = nn.MaxPool2d(2, stride=2, return_indices=True)

        self.enc4 = nn.Sequential(conv_bn_relu(256, 512),    conv_bn_relu(512, 512), conv_bn_relu(512, 512))
        self.pool4 = nn.MaxPool2d(2, stride=2, return_indices=True)

        self.enc5 = nn.Sequential(conv_bn_relu(512, 512),    conv_bn_relu(512, 512), conv_bn_relu(512, 512))
        self.pool5 = nn.MaxPool2d(2, stride=2, return_indices=True)

        self.unpool5 = nn.MaxUnpool2d(2, stride=2)
        self.dec5 = nn.Sequential(conv_bn_relu(512, 512), conv_bn_relu(512, 512), conv_bn_relu(512, 512))

        self.unpool4 = nn.MaxUnpool2d(2, stride=2)
        self.dec4 = nn.Sequential(conv_bn_relu(512, 512), conv_bn_relu(512, 512), conv_bn_relu(512, 256))

        self.unpool3 = nn.MaxUnpool2d(2, stride=2)
        self.dec3 = nn.Sequential(conv_bn_relu(256, 256), conv_bn_relu(256, 256), conv_bn_relu(256, 128))

        self.unpool2 = nn.MaxUnpool2d(2, stride=2)
        self.dec2 = nn.Sequential(conv_bn_relu(128, 128), conv_bn_relu(128, 64))

        self.unpool1 = nn.MaxUnpool2d(2, stride=2)
        self.dec1 = nn.Sequential(conv_bn_relu(64, 64))

        self.classifier = nn.Conv2d(64, output_ch, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x); size1 = x1.size()
        x1, idx1 = self.pool1(x1)

        x2 = self.enc2(x1); size2 = x2.size()
        x2, idx2 = self.pool2(x2)

        x3 = self.enc3(x2); size3 = x3.size()
        x3, idx3 = self.pool3(x3)

        x4 = self.enc4(x3); size4 = x4.size()
        x4, idx4 = self.pool4(x4)

        x5 = self.enc5(x4); size5 = x5.size()
        x5, idx5 = self.pool5(x5)

        d5 = self.unpool5(x5, idx5, output_size=size5)
        d5 = self.dec5(d5)

        d4 = self.unpool4(d5, idx4, output_size=size4)
        d4 = self.dec4(d4)

        d3 = self.unpool3(d4, idx3, output_size=size3)
        d3 = self.dec3(d3)

        d2 = self.unpool2(d3, idx2, output_size=size2)
        d2 = self.dec2(d2)

        d1 = self.unpool1(d2, idx1, output_size=size1)
        d1 = self.dec1(d1)

        out = self.classifier(d1)
        return out

@torch.no_grad()
def _binarize(pred_logits, target, thr=THRESH):
    pb = (torch.sigmoid(pred_logits) > thr).to(torch.float32)
    tb = (target > 0.5).to(torch.float32)
    return pb, tb

@torch.no_grad()
def dice_fg(pred, target, eps=EPS):
    pb, tb = _binarize(pred, target)
    inter = (pb * tb).sum()
    return (2*inter + eps) / (pb.sum() + tb.sum() + eps)

@torch.no_grad()
def iou_fg(pred, target, eps=EPS):
    pb, tb = _binarize(pred, target)
    inter = (pb * tb).sum()
    union = pb.sum() + tb.sum() - inter
    return (inter + eps) / (union + eps)

@torch.no_grad()
def recall_fg(pred, target, eps=EPS):  
    pb, tb = _binarize(pred, target)
    tp  = (pb * tb).sum()
    pos = tb.sum()
    return (tp + eps) / (pos + eps)

@torch.no_grad()
def precision_fg(pred, target, eps=EPS):
    pb, tb = _binarize(pred, target)
    tp  = (pb * tb).sum()
    pp  = pb.sum()
    return (tp + eps) / (pp + eps)

@torch.no_grad()
def specificity_global(pred, target, thr=THRESH, eps=EPS):
    pb = (torch.sigmoid(pred) > thr)
    tb = (target > 0.5)
    tn  = (~pb & ~tb).sum().float()
    neg = (~tb).sum().float()
    return (tn + eps) / (neg + eps)

@torch.no_grad()
def accuracy_global(pred, target, thr=THRESH, eps=EPS):
    pb = (torch.sigmoid(pred) > thr)
    tb = (target > 0.5)
    correct = (pb == tb).sum().float()
    total   = torch.numel(tb)
    return (correct + eps) / (total + eps)

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def get_macs_flops_with_thop(model, sample_x):

    try:
        from thop import profile
        macs, _ = profile(model, inputs=(sample_x,), verbose=False)
        flops = 2 * macs  
        return float(macs), float(flops)
    except Exception as e:
        print("[WARN] thop 計算 MACs/FLOPs 失敗，會輸出 NaN。原因：", str(e))
        return None, None

@torch.no_grad()
def benchmark_latency_memory(model, sample_x, warmup=WARMUP_ITERS, iters=BENCH_ITERS, use_amp=USE_AMP):
    model.eval()

    if sample_x.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    for _ in range(warmup):
        if use_amp and sample_x.is_cuda:
            with torch.cuda.amp.autocast():
                _ = model(sample_x)
        else:
            _ = model(sample_x)

    if sample_x.is_cuda:
        torch.cuda.synchronize()
        starter = torch.cuda.Event(enable_timing=True)
        ender   = torch.cuda.Event(enable_timing=True)

        starter.record()
        for _ in range(iters):
            if use_amp:
                with torch.cuda.amp.autocast():
                    _ = model(sample_x)
            else:
                _ = model(sample_x)
        ender.record()
        torch.cuda.synchronize()

        total_ms = starter.elapsed_time(ender)  # ms
        latency_ms = total_ms / iters
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return float(latency_ms), float(peak_mem_mb)

    # CPU fallback
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(sample_x)
    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000.0 / iters
    return float(latency_ms), np.nan

def main():

    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    img_files = sorted([f for f in os.listdir(IMG_DIR) if f.lower().endswith(exts)])
    if len(img_files) == 0:
        raise RuntimeError(f"IMG_DIR 沒有影像：{IMG_DIR}")

    model = SegNet(img_ch=3, output_ch=1).to(device)
    sd = torch.load(BEST_MODEL_FILE, map_location=device)
    # remove "module." if any
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    print("已載入最佳權重：", BEST_MODEL_FILE)

    sample_x = None
    for f in img_files:
        p = os.path.join(IMG_DIR, f)
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        sample_x = preprocess_image_like_training(bgr).to(device)
        break
    if sample_x is None:
        raise RuntimeError("無法讀取任何影像來建立 sample_x。")

    params = count_params(model)
    macs, flops = get_macs_flops_with_thop(model, sample_x)
    latency_ms, mem_mb = benchmark_latency_memory(model, sample_x)

    sum_dice = sum_iou = sum_rec = sum_pre = sum_sp = sum_acc = 0.0
    n = 0

    with torch.no_grad():
        for fname in img_files:
            img_path  = os.path.join(IMG_DIR, fname)
            mask_path = os.path.join(MASK_DIR, fname)

            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                print("[SKIP] 讀不到影像：", img_path)
                continue

            mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_gray is None:
                print("[SKIP] 讀不到 mask：", mask_path)
                continue

            x = preprocess_image_like_training(img_bgr).to(device)
            y = preprocess_mask(mask_gray).to(device)

            if USE_AMP and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    pred = model(x)
            else:
                pred = model(x)

            sum_dice += float(dice_fg(pred, y).item())
            sum_iou  += float(iou_fg(pred, y).item())
            sum_rec  += float(recall_fg(pred, y).item())
            sum_pre  += float(precision_fg(pred, y).item())
            sum_sp   += float(specificity_global(pred, y).item())
            sum_acc  += float(accuracy_global(pred, y).item())
            n += 1

    if n == 0:
        raise RuntimeError("沒有任何可用的 image-mask 配對被評估（請確認檔名對應）。")

    out = {
        "model:":    "DRIVE+STARE_segnet_STARE_5",
        "Dice":      round(sum_dice / n, 6),
        "IoU":       round(sum_iou  / n, 6),
        "Recall":    round(sum_rec  / n, 6),
        "Precision": round(sum_pre  / n, 6),
        "SP":        round(sum_sp   / n, 6),
        "Acc":       round(sum_acc  / n, 6),
        "Params":    int(params),
        "MACs":      float(macs) if macs is not None else np.nan,
        "FLOPs":     float(flops) if flops is not None else np.nan,
        "Latency":   round(latency_ms, 6),     # ms
        "Memory":    round(mem_mb, 6) if not np.isnan(mem_mb) else np.nan,  # MB
    }

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    new_row = pd.DataFrame([out])

    if os.path.exists(CSV_PATH):
        try:
            old = pd.read_csv(CSV_PATH)

            all_cols = list(dict.fromkeys(list(old.columns) + list(new_row.columns)))  # 保留順序去重
            old = old.reindex(columns=all_cols)
            new_row = new_row.reindex(columns=all_cols)
            df = pd.concat([old, new_row], ignore_index=True)
        except Exception as e:
            print("[WARN] CSV 讀取失敗，將建立新檔：", e)
            df = new_row
    else:
        df = new_row

    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")


    print(f"\n已輸出 ONE-ROW CSV：{CSV_PATH}")
    print(df)
    print(f"\n[INFO] 評估張數 n={n}")
    if macs is None:
        print("[INFO] MACs/FLOPs 是 NaN：請先 pip install thop，或確認 thop 可用。")

if __name__ == "__main__":
    main()
