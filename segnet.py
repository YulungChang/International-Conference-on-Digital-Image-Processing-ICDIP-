import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import pandas as pd
import random
import time
import gc

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用裝置：", device)

IMG_SIZE = 512
BATCH_SIZE = 8
EPOCHS = 1000
LR = 1e-4
THRESH = 0.5  

DATASET_PATH = r"D:\ICBDA\STARE_color_ttv"   # 你的資料夾（請符合下方資料夾結構）
MODEL_SAVE_PATH = r"D:\ICBDA\STARE_color_ttv\model"
BEST_MODEL_FILE = os.path.join(MODEL_SAVE_PATH, "STARE_SegNet_noGray_5.pt")
CSV_PATH = r"D:\ICBDA\result.csv"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

class RetinalDataset(Dataset):
    def __init__(self, img_dir, mask_dir, use_aug=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.use_aug = use_aug

        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
        self.filenames = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(exts)])

        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __len__(self):
        return len(self.filenames)

    def _geom_aug(self, img, mask):
        # img: (H,W,3) uint8, mask: (H,W) uint8
        if random.random() < 0.5:
            img = cv2.flip(img, 1); mask = cv2.flip(mask, 1)
        if random.random() < 0.5:
            img = cv2.flip(img, 0); mask = cv2.flip(mask, 0)
        if random.random() < 0.5:
            angle = random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((IMG_SIZE//2, IMG_SIZE//2), angle, 1.0)
            img  = cv2.warpAffine(img,  M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR,  borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        return img, mask

    def _clahe_on_bgr(self, img_bgr_uint8):
        lab = cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        lab = cv2.merge([l, a, b])
        out_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return out_bgr

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path  = os.path.join(self.img_dir,  fname)
        mask_path = os.path.join(self.mask_dir, fname)

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        # ---- CLAHE (LAB-L) ----
        img = self._clahe_on_bgr(img)

        # ---- BGR -> RGB, normalize ----
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0  # (H,W,3) float32

        # ---- 讀 mask 並二值化 ----
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)  # (H,W) 0/1

        if self.use_aug:
            img_u8  = (img * 255).astype(np.uint8)     # (H,W,3)
            mask_u8 = (mask * 255).astype(np.uint8)    # (H,W)
            img_u8, mask_u8 = self._geom_aug(img_u8, mask_u8)
            img = img_u8.astype(np.float32) / 255.0
            mask = (mask_u8 > 127).astype(np.float32)

        # ---- to tensor (CHW) ----
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float()     # (3,H,W)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()       # (1,H,W)

        return img_tensor, mask_tensor


def make_loader(split, use_aug, batch_size, shuffle):
    img_dir = os.path.join(DATASET_PATH, split, "image")
    msk_dir = os.path.join(DATASET_PATH, split, "mask")
    ds = RetinalDataset(img_dir, msk_dir, use_aug=use_aug)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,        
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=False
    )
    return ds, loader

train_dataset, train_loader = make_loader("train", use_aug=True,  batch_size=BATCH_SIZE, shuffle=True)
val_dataset,   val_loader   = make_loader("val",   use_aug=False, batch_size=1,          shuffle=False)
test_dataset,  test_loader  = make_loader("test",  use_aug=False, batch_size=1,          shuffle=False)

print(f"[DATA] train={len(train_dataset)}  val={len(val_dataset)}  test={len(test_dataset)}")

# ============================================================
# SegNet (5 層) - MaxPool indices + MaxUnpool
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

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred).view(-1)
        target = target.view(-1)
        inter = (pred * target).sum()
        return 1 - (2.0 * inter + self.smooth) / (pred.sum() + target.sum() + self.smooth)

bce_loss = nn.BCEWithLogitsLoss()
dice_loss = DiceLoss()

def combined_loss(pred, target):
    return bce_loss(pred, target) + dice_loss(pred, target)

EPS = 1e-8

def _binarize(pred, target, thr=THRESH):
    pb = (torch.sigmoid(pred) > thr).to(torch.float32)
    tb = (target > 0.5).to(torch.float32)
    return pb, tb

def dice_fg(pred, target, eps=EPS):
    pb, tb = _binarize(pred, target)
    inter = (pb * tb).sum()
    return (2*inter + eps) / (pb.sum() + tb.sum() + eps)

def iou_fg(pred, target, eps=EPS):
    pb, tb = _binarize(pred, target)
    inter = (pb * tb).sum()
    union = pb.sum() + tb.sum() - inter
    return (inter + eps) / (union + eps)

def recall_fg(pred, target, eps=EPS):   
    pb, tb = _binarize(pred, target)
    tp  = (pb * tb).sum()
    pos = tb.sum()
    return (tp + eps) / (pos + eps)

def precision_fg(pred, target, eps=EPS):
    pb, tb = _binarize(pred, target)
    tp  = (pb * tb).sum()
    pp  = pb.sum()
    return (tp + eps) / (pp + eps)

def specificity_global(pred, target, thr=THRESH, eps=EPS):
    pb = (torch.sigmoid(pred) > thr)
    tb = (target > 0.5)
    tn  = (~pb & ~tb).sum().float()
    neg = (~tb).sum().float()
    return (tn + eps) / (neg + eps)

def accuracy_global(pred, target, thr=THRESH, eps=EPS):
    pb = (torch.sigmoid(pred) > thr)
    tb = (target > 0.5)
    correct = (pb == tb).sum().float()
    total   = torch.numel(tb)
    return (correct + eps) / (total + eps)

model = SegNet(img_ch=3, output_ch=1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_dice = 0.0
history = {"loss": [], "val_loss": [], "fgdice": [], "val_fgdice": []}
total_training_time = 0.0
no_improve_count = 0
early_stop_patience = 50
best_epoch = 0

gap_threshold = 0.02 

for epoch in range(EPOCHS):
    start_time = time.time()

    model.train()
    train_loss, train_dice = 0.0, 0.0

    for img, mask in train_loader:
        img, mask = img.to(device), mask.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(img)
        loss = combined_loss(pred, mask)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_dice += dice_fg(pred, mask).item()

    model.eval()
    val_loss, val_dice = 0.0, 0.0
    with torch.no_grad():
        for img, mask in val_loader:
            img, mask = img.to(device), mask.to(device)
            pred = model(img)
            val_loss += combined_loss(pred, mask).item()
            val_dice += dice_fg(pred, mask).item()

    avg_train_loss = train_loss / max(len(train_loader), 1)
    avg_val_loss   = val_loss   / max(len(val_loader), 1)
    avg_train_dice = train_dice / max(len(train_loader), 1)
    avg_val_dice   = val_dice   / max(len(val_loader), 1)

    history["loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["fgdice"].append(avg_train_dice)
    history["val_fgdice"].append(avg_val_dice)

    epoch_time = time.time() - start_time
    total_training_time += epoch_time

    dice_gap = abs(avg_train_dice - avg_val_dice)

    print(
        f"Epoch {epoch+1}/{EPOCHS} - Time: {epoch_time:.2f}s - "
        f"Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f} - "
        f"FG Dice: {avg_train_dice:.4f} - Val FG Dice: {avg_val_dice:.4f} - "
        f"Gap: {dice_gap:.4f}"
    )

    if (avg_val_dice > best_dice) and (dice_gap < gap_threshold):
        best_dice = avg_val_dice
        best_epoch = epoch + 1
        torch.save(model.state_dict(), BEST_MODEL_FILE)
        print(f"模型已儲存：val_fg_dice={avg_val_dice:.4f}, gap={dice_gap:.4f}")
        no_improve_count = 0
    else:
        no_improve_count += 1
        print(f"未儲存：val_fg_dice={avg_val_dice:.4f}, gap={dice_gap:.4f}，未改善次數={no_improve_count}")

    try:
        del img, mask, pred, loss
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass

    if no_improve_count >= early_stop_patience:
        print(f"\n超過 {early_stop_patience} 次未改善，提前停止於 epoch {epoch+1}。")
        break

predict_image_path = r"D:\ICBDA\STARE_color_ttv\test\image\im0001.tif"
predict_mask_path  = r"D:\ICBDA\STARE_color_ttv\test\mask\im0001.tif"

def clahe_lab_on_bgr(img_bgr_uint8, clip=2.0, grid=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    lab = cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    out_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out_bgr

original_img = cv2.imread(predict_image_path, cv2.IMREAD_COLOR)
if original_img is None:
    print(f"[WARN] Predict image not found: {predict_image_path}，跳過單張視覺化。")
else:
    original_img = cv2.resize(original_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    clahe_img_bgr = clahe_lab_on_bgr(original_img)
    clahe_img_rgb = cv2.cvtColor(clahe_img_bgr, cv2.COLOR_BGR2RGB)
    clahe_img_rgb_f = clahe_img_rgb.astype(np.float32) / 255.0

    input_tensor = torch.from_numpy(clahe_img_rgb_f).permute(2, 0, 1).unsqueeze(0).float().to(device)

    model.load_state_dict(torch.load(BEST_MODEL_FILE, map_location=device))
    model.eval()
    with torch.no_grad():
        prob_mask = torch.sigmoid(model(input_tensor)).squeeze().cpu().numpy()

    if predict_mask_path and os.path.exists(predict_mask_path):
        mask_gt = cv2.imread(predict_mask_path, cv2.IMREAD_GRAYSCALE)
        mask_gt = cv2.resize(mask_gt, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    else:
        mask_gt = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    plt.figure(figsize=(16, 4))
    plt.subplot(1, 4, 1); plt.imshow(original_img_rgb); plt.title("Original Image (RGB)"); plt.axis('off')
    plt.subplot(1, 4, 2); plt.imshow(clahe_img_rgb); plt.title("RGB Input (CLAHE on L)"); plt.axis('off')
    plt.subplot(1, 4, 3); plt.imshow(mask_gt, cmap="gray"); plt.title("Manual Mask"); plt.axis('off')
    plt.subplot(1, 4, 4); plt.imshow(prob_mask, cmap="gray"); plt.title(f"Predicted Prob (thr={THRESH})"); plt.axis('off')
    plt.tight_layout(); plt.show()

model.load_state_dict(torch.load(BEST_MODEL_FILE, map_location=device))
model.eval()

test_dice = test_iou = test_recall = test_prec = 0.0
test_sp = test_acc = 0.0

with torch.no_grad():
    for img, mask in test_loader:
        img, mask = img.to(device), mask.to(device)
        pred = model(img)

        test_dice   += dice_fg(pred, mask).item()
        test_iou    += iou_fg(pred, mask).item()
        test_recall += recall_fg(pred, mask).item()
        test_prec   += precision_fg(pred, mask).item()
        test_sp     += specificity_global(pred, mask).item()
        test_acc    += accuracy_global(pred, mask).item()

n = max(len(test_loader), 1)
result = {
    "Model": "STARE_SegNet_noGray_5",
    "Dice": round(test_dice / n, 4),
    "IoU": round(test_iou / n, 4),
    "Recall": round(test_recall / n, 4),
    "Precision": round(test_prec / n, 4),
    "SP": round(test_sp / n, 4),
    "Acc": round(test_acc / n, 4),
    "BestEpoch": best_epoch,
    "Seed": seed,
    "TotalTime(s)": round(total_training_time, 2),
    "Thresh": THRESH,
    "GapThr": gap_threshold
}

if os.path.exists(CSV_PATH):
    try:
        df = pd.read_csv(CSV_PATH)
        df = pd.concat([df, pd.DataFrame([result])], ignore_index=True)
    except Exception as e:
        print("CSV 讀取失敗，將建立新檔：", e)
        df = pd.DataFrame([result])
else:
    df = pd.DataFrame([result])

df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
print(f"結果已儲存到 {CSV_PATH}")

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history["loss"], label="Train Loss")
plt.plot(history["val_loss"], label="Val Loss")
plt.axvline(x=max(best_epoch - 1, 0), color='r', linestyle='--', label='Best Epoch')
plt.title("Loss Curve"); plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history["fgdice"], label="Train FG Dice")
plt.plot(history["val_fgdice"], label="Val FG Dice")
plt.axvline(x=max(best_epoch - 1, 0), color='r', linestyle='--', label='Best Epoch')
plt.title("FG Dice Curve"); plt.legend()

plt.tight_layout()
plt.show()
