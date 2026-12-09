import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_WHITE_DIR = BASE_DIR / "kendi_fotograflarim_beyaz"
SAMPLES_ENV_DIR = BASE_DIR / "kendi_fotograflarim"
REPORTS_DIR = BASE_DIR / "rapor_gorselleri"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

CLASS_META = {
    "cardboard": {
        "tr": "Karton",
        "en": "Cardboard",
        "bin": "Mavi Geri Dönüşüm Kutusu",
        "note": "Kuru ve katlanmış olarak kağıt-karton kumbarasına atılmalıdır.",
        "color": "#9A6B3A",
    },
    "glass": {
        "tr": "Cam",
        "en": "Glass",
        "bin": "Yeşil Cam Kumbarası",
        "note": "Kapakları ayrılmış şekilde cam geri dönüşüm kumbarasına bırakılmalıdır.",
        "color": "#0F766E",
    },
    "metal": {
        "tr": "Metal",
        "en": "Metal",
        "bin": "Sarı / Gri Ambalaj Kutusu",
        "note": "İçecek kutuları ve metal ambalajlar sıkıştırılarak geri dönüştürülebilir.",
        "color": "#475569",
    },
    "paper": {
        "tr": "Kağıt",
        "en": "Paper",
        "bin": "Mavi Geri Dönüşüm Kutusu",
        "note": "Islak veya yağlı olmayan temiz kağıtlar geri dönüşüme uygundur.",
        "color": "#2563EB",
    },
    "plastic": {
        "tr": "Plastik",
        "en": "Plastic",
        "bin": "Sarı Plastik Ambalaj Kutusu",
        "note": "Şişe ve plastik ambalajlar boşaltılıp sıkıştırılarak atılmalıdır.",
        "color": "#D97706",
    },
    "trash": {
        "tr": "Evsel / Geri Dönüşümsüz",
        "en": "Trash",
        "bin": "Gri Evsel Atık Kutusu",
        "note": "Geri dönüşüm sürecine uygun olmayan karma veya kirli atık sınıfı.",
        "color": "#DC2626",
    },
}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()


class WasteModelWrapper:
    def __init__(self, weights_path: Path, name: str):
        self.name = name
        self.model = models.resnet18()
        self.model.fc = nn.Linear(self.model.fc.in_features, len(CLASSES))
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(DEVICE).eval()

        self._fmaps = None
        self._grads = None
        self.model.layer4.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inp, output):
        self._fmaps = output
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grads = grad

    def predict(self, tensor: torch.Tensor, with_gradcam: bool = False):
        t0 = time.perf_counter()
        x = tensor.to(DEVICE)

        if with_gradcam:
            x.requires_grad_(True)
            self.model.zero_grad()
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(logits.argmax(dim=1).item())

            logits[0, pred_idx].backward()
            weights = self._grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * self._fmaps).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam, size=(224, 224), mode="bilinear", align_corners=False
            )[0, 0]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam_np = cam.detach().cpu().numpy()
        else:
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)[0]
                pred_idx = int(logits.argmax(dim=1).item())
            cam_np = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        probs_cpu = probs.detach().cpu().tolist()

        ranked = sorted(
            [
                {
                    "class_key": CLASSES[i],
                    "label_tr": CLASS_META[CLASSES[i]]["tr"],
                    "label_en": CLASS_META[CLASSES[i]]["en"],
                    "color": CLASS_META[CLASSES[i]]["color"],
                    "probability": float(probs_cpu[i]),
                }
                for i in range(len(CLASSES))
            ],
            key=lambda item: item["probability"],
            reverse=True,
        )

        top_key = CLASSES[pred_idx]
        result = {
            "model": self.name,
            "predicted_key": top_key,
            "predicted_tr": CLASS_META[top_key]["tr"],
            "predicted_en": CLASS_META[top_key]["en"],
            "bin": CLASS_META[top_key]["bin"],
            "note": CLASS_META[top_key]["note"],
            "color": CLASS_META[top_key]["color"],
            "confidence": float(probs_cpu[pred_idx]),
            "inference_ms": round(elapsed_ms, 2),
            "probabilities": ranked,
        }
        return result, cam_np


def cam_to_base64_png(cam_np: np.ndarray, target_size: tuple[int, int]) -> str:
    """Convert a [0, 1] 2D Grad-CAM map into a smooth RGBA jet-like PNG data URL."""
    v = np.clip(cam_np, 0.0, 1.0)

    # Classic jet-inspired RGB ramp
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)

    # Alpha scales with activation so low-activation background stays clear
    alpha = np.clip((v - 0.12) / 0.88, 0.0, 1.0) * 0.82

    rgba = np.stack(
        [
            (r * 255).astype(np.uint8),
            (g * 255).astype(np.uint8),
            (b * 255).astype(np.uint8),
            (alpha * 255).astype(np.uint8),
        ],
        axis=-1,
    )
    img = Image.fromarray(rgba, mode="RGBA").resize(
        target_size, Image.Resampling.BILINEAR
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


MODELS: dict[str, WasteModelWrapper] = {}


def load_models():
    finetune_path = BASE_DIR / "model_finetune.pt"
    feature_path = BASE_DIR / "model_feature.pt"
    if finetune_path.exists():
        MODELS["finetune"] = WasteModelWrapper(finetune_path, "finetune")
    if feature_path.exists():
        MODELS["feature"] = WasteModelWrapper(feature_path, "feature")


app = FastAPI(title="Atık Sınıflandırma API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.on_event("startup")
def startup_event():
    load_models()


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if SAMPLES_WHITE_DIR.exists():
    app.mount(
        "/samples/beyaz",
        StaticFiles(directory=str(SAMPLES_WHITE_DIR)),
        name="samples_beyaz",
    )
if SAMPLES_ENV_DIR.exists():
    app.mount(
        "/samples/ortam",
        StaticFiles(directory=str(SAMPLES_ENV_DIR)),
        name="samples_ortam",
    )
if REPORTS_DIR.exists():
    app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Arayüz dosyası bulunamadı.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE).upper(),
        "models_loaded": list(MODELS.keys()),
        "classes": [
            {"key": k, **CLASS_META[k]}
            for k in CLASSES
        ],
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model_type: str = Form("finetune"),
    include_gradcam: bool = Form(True),
):
    if not MODELS:
        raise HTTPException(status_code=503, detail="Model ağırlıkları yüklenemedi.")

    raw = await file.read()
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz görsel dosyası: {exc}")

    width, height = image.size
    tensor = TRANSFORM(image).unsqueeze(0)

    results = {}
    gradcam_data_url: Optional[str] = None

    if model_type == "both":
        for key in ["finetune", "feature"]:
            if key in MODELS:
                want_cam = include_gradcam and key == "finetune"
                res, cam_np = MODELS[key].predict(tensor, with_gradcam=want_cam)
                results[key] = res
                if cam_np is not None:
                    gradcam_data_url = cam_to_base64_png(cam_np, (width, height))
    else:
        selected = model_type if model_type in MODELS else next(iter(MODELS.keys()))
        res, cam_np = MODELS[selected].predict(tensor, with_gradcam=include_gradcam)
        results[selected] = res
        if cam_np is not None:
            gradcam_data_url = cam_to_base64_png(cam_np, (width, height))

    return {
        "filename": file.filename,
        "image_size": {"width": width, "height": height},
        "device": str(DEVICE).upper(),
        "predictions": results,
        "gradcam_png": gradcam_data_url,
    }


@app.get("/api/samples")
def list_samples():
    items = []
    valid_ext = {".jpg", ".jpeg", ".png", ".webp"}

    if SAMPLES_WHITE_DIR.exists():
        for name in sorted(os.listdir(SAMPLES_WHITE_DIR)):
            if Path(name).suffix.lower() in valid_ext:
                items.append(
                    {
                        "name": name,
                        "group": "Beyaz Zemin",
                        "url": f"/samples/beyaz/{name}",
                    }
                )

    if SAMPLES_ENV_DIR.exists():
        for name in sorted(os.listdir(SAMPLES_ENV_DIR)):
            if Path(name).suffix.lower() in valid_ext:
                items.append(
                    {
                        "name": name,
                        "group": "Doğal Ortam",
                        "url": f"/samples/ortam/{name}",
                    }
                )

    return {"samples": items}


@app.post("/api/samples/upload")
async def upload_sample(
    file: UploadFile = File(...),
    group: str = Form("ortam"),
):
    valid_ext = {".jpg", ".jpeg", ".png", ".webp"}
    orig_name = Path(file.filename or "foto.jpg").name
    stem = Path(orig_name).stem or "foto"
    suffix = Path(orig_name).suffix.lower()
    if suffix not in valid_ext:
        raise HTTPException(
            status_code=400,
            detail="Desteklenmeyen dosya formatı. JPG, PNG veya WEBP yükleyin.",
        )

    raw = await file.read()
    try:
        Image.open(io.BytesIO(raw)).verify()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz görsel dosyası: {exc}")

    if group == "beyaz":
        target_dir = SAMPLES_WHITE_DIR
        group_label = "Beyaz Zemin"
        url_prefix = "/samples/beyaz"
    else:
        target_dir = SAMPLES_ENV_DIR
        group_label = "Doğal Ortam"
        url_prefix = "/samples/ortam"

    target_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem).strip("_") or "foto"
    target_name = f"{safe_stem}{suffix}"
    target_path = target_dir / target_name
    counter = 1
    while target_path.exists():
        target_name = f"{safe_stem}_{counter}{suffix}"
        target_path = target_dir / target_name
        counter += 1

    target_path.write_bytes(raw)
    return {
        "sample": {
            "name": target_name,
            "group": group_label,
            "url": f"{url_prefix}/{target_name}",
        }
    }


@app.get("/api/metrics")
def get_metrics():
    data = {}
    for key in ["finetune", "feature"]:
        json_path = BASE_DIR / f"gecmis_{key}.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data[key] = json.load(f)

    reports = []
    if REPORTS_DIR.exists():
        for name in sorted(os.listdir(REPORTS_DIR)):
            if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                reports.append({"name": name, "url": f"/reports/{name}"})

    return {"history": data, "reports": reports}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
