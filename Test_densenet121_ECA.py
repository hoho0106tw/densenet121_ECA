#!/usr/bin/env python
# coding: utf-8

# In[12]:


#!/usr/bin/env python
# coding: utf-8

import os
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import pydicom
import numpy as np
from torchvision import models, transforms
from PIL import Image

# ============================================================
# 0. 基本設定
# ============================================================
ROOT_FOLDER = "/image"
OUTPUT_ROOT = "/Result"

WEIGHT_PATH = "densenet121_eca_cvus_20260203.pth"

CLASS_NAMES = ["a2c", "a4c", "none"]
NUM_CLASSES = 3

MAX_FILES = 100   # ⭐ 只處理前 100 筆

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 1. ECA module（⚠️ 必須與 training 完全一致）
# ============================================================
class ECAModule(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1,
            kernel_size=k_size,
            padding=(k_size - 1) // 2,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)                   # [B, C, 1, 1]
        y = y.squeeze(-1).transpose(-1, -2)    # [B, 1, C]
        y = self.conv(y)                       # [B, 1, C]
        y = y.transpose(-1, -2).unsqueeze(-1)  # [B, C, 1, 1]
        y = self.sigmoid(y)
        return x * y


# ============================================================
# 2. DenseNet121 + ECA
# ============================================================
class DenseNet121_ECA(nn.Module):
    def __init__(self, num_classes=3, eca_k=3):
        super().__init__()
        self.backbone = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1
        )

        num_features = self.backbone.classifier.in_features  # 1024
        self.backbone.classifier = nn.Identity()

        self.eca = ECAModule(channels=num_features, k_size=eca_k)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        x = self.backbone.features(x)
        x = F.relu(x, inplace=True)
        x = self.eca(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ============================================================
# 3. 載入模型
# ============================================================
def load_model(weight_path):
    model = DenseNet121_ECA(num_classes=NUM_CLASSES, eca_k=3)
    state = torch.load(weight_path, map_location="cpu")

    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    model.eval()

    print("✅ Model loaded correctly (DenseNet121 + ECA)")
    return model


# ============================================================
# 4. DICOM frame 正規化
# ============================================================
def normalize_frame(frame):
    frame = frame.astype(np.float32)
    min_v, max_v = frame.min(), frame.max()
    if max_v > min_v:
        frame = (frame - min_v) / (max_v - min_v)
    frame = (frame * 255).clip(0, 255).astype(np.uint8)
    return frame


# ============================================================
# 5. transform（與 training 對齊）
# ============================================================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 6. 單 frame 推論
# ============================================================
@torch.no_grad()
def predict_frame(model, frame):
    frame = normalize_frame(frame)
    img = Image.fromarray(frame).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)

    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return probs  # [a2c, a4c, none]


# ============================================================
# 7. DICOM 動態分類（frame voting）
# ============================================================
def classify_dicom(
    model,
    dicom_path,
    sample_frames=24,
    vote_ratio_th=0.6,
    mean_prob_th=0.7
):
    ds = pydicom.dcmread(dicom_path, force=True)
    if not hasattr(ds, "pixel_array"):
        return "none", 0.0

    arr = ds.pixel_array
    if arr.ndim == 2:
        arr = arr[None, ...]

    total = arr.shape[0]
    idxs = np.linspace(0, total - 1, min(sample_frames, total)).astype(int)

    probs_all = []
    votes = []

    for i in idxs:
        probs = predict_frame(model, arr[i])
        probs_all.append(probs)
        votes.append(int(np.argmax(probs)))

    probs_all = np.array(probs_all)
    mean_probs = probs_all.mean(axis=0)
    vote_ratios = np.bincount(votes, minlength=NUM_CLASSES) / len(votes)

    for i, name in enumerate(CLASS_NAMES):
        if vote_ratios[i] >= vote_ratio_th and mean_probs[i] >= mean_prob_th:
            return name, float(mean_probs[i])

    return "none", float(mean_probs.max())


# ============================================================
# 8. 主流程（只處理前 100 筆）
# ============================================================
def process_folder(model):
    out_dirs = {
        "a2c": os.path.join(OUTPUT_ROOT, "a2c"),
        "a4c": os.path.join(OUTPUT_ROOT, "a4c"),
        "none": os.path.join(OUTPUT_ROOT, "none"),
    }
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)

    files = sorted(
        f for f in os.listdir(ROOT_FOLDER)
        if f.lower().endswith(".dcm")
    )[:MAX_FILES]

    print(f"📂 Found {len(files)} DICOM files (limit={MAX_FILES})\n")

    counts = {name: 0 for name in CLASS_NAMES}

    for f in files:
        path = os.path.join(ROOT_FOLDER, f)
        pred, conf = classify_dicom(model, path)

        counts[pred] += 1
        shutil.copy(path, os.path.join(out_dirs[pred], f))

        print(f"✔ {f:30s} → {pred:4s} | conf={conf:.3f}")

    total = sum(counts.values())

    print("\n📊 Classification Summary")
    print("-" * 42)
    for name in CLASS_NAMES:
        n = counts[name]
        pct = (n / total * 100) if total > 0 else 0
        print(f"{name:5s}: {n:4d} files | {pct:6.2f}%")
    print("-" * 42)
    print(f"TOTAL : {total:4d} files")
    print("🎉 Inference completed!")


# ============================================================
# 9. main
# ============================================================
if __name__ == "__main__":
    model = load_model(WEIGHT_PATH)
    process_folder(model)


# In[ ]:





# In[ ]:




