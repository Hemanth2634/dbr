"""
RetinaScan AI — FastAPI Backend
PyTorch diabetic retinopathy grading (DR Grade 0-4)
Model: CNNTransformerOrdinal (EfficientNet-B3 + Transformer + CORAL head)
"""

import os
import io
import base64
import pickle
import logging
from contextlib import asynccontextmanager
from typing import Optional

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import timm
from model_def import CNNTransformerOrdinal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
log = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "model_weights.pth")
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── DR severity definitions ────────────────────────────────────────────────────
SEVERITY: dict[int, dict] = {
    0: {
        "label":       "No DR",
        "description": "No signs of diabetic retinopathy detected.",
        "color":       "#22c55e",
        "advice":      "Continue regular annual screenings.",
    },
    1: {
        "label":       "Mild NPDR",
        "description": "Mild non-proliferative DR. Microaneurysms present.",
        "color":       "#84cc16",
        "advice":      "Follow-up in 12 months. Optimise glycaemic control.",
    },
    2: {
        "label":       "Moderate NPDR",
        "description": "Moderate non-proliferative DR. Haemorrhages or exudates visible.",
        "color":       "#eab308",
        "advice":      "Refer to ophthalmologist within 3-6 months.",
    },
    3: {
        "label":       "Severe NPDR",
        "description": "Severe non-proliferative DR. High risk of progression.",
        "color":       "#f97316",
        "advice":      "Urgent ophthalmology referral within 4 weeks.",
    },
    4: {
        "label":       "Proliferative DR",
        "description": "Proliferative DR. Neovascularisation detected.",
        "color":       "#ef4444",
        "advice":      "Immediate ophthalmology referral required.",
    },
}

# ── Image transform ────────────────────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225],
    ),
])

# ─────────────────────────────────────────────────────────────────────────────
# CNNTransformerOrdinal — MUST be defined here (before pickle.load) so that
# Python can find the class when deserialising model.pkl.
# This is the EXACT architecture used during training. Do NOT rename it.
# ─────────────────────────────────────────────────────────────────────────────
class CNNTransformerOrdinal(nn.Module):
    def __init__(self, embed_dim=256, num_heads=4, num_layers=2):
        super().__init__()

        self.cnn = timm.create_model(
            "efficientnet_b3",
            pretrained=False,      # weights come from model.pkl, not timm hub
            features_only=True
        )

        cnn_channels = self.cnn.feature_info[-1]["num_chs"]
        self.proj = nn.Conv2d(cnn_channels, embed_dim, 1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # CORAL ordinal head: 4 thresholds -> grades 0-4
        self.head = nn.Linear(embed_dim, 4)

    def forward(self, x):
        feats  = self.cnn(x)[-1]
        feats  = self.proj(feats)
        B, E, H, W = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)
        tokens = self.transformer(tokens)
        pooled = tokens.mean(dim=1)
        return self.head(pooled)


# ── CORAL helpers ──────────────────────────────────────────────────────────────
def coral_logits_to_grade(logits: torch.Tensor):
    """
    Convert CORAL threshold logits -> predicted grade and per-class probabilities.

    CORAL outputs 4 logits representing P(y > k) for k=0,1,2,3.
    Grade = number of thresholds exceeded (sum of sigmoid > 0.5).

    Returns:
        grade      int    0-4
        confidence float  probability of the predicted grade (%)
        probs      list   [p0, p1, p2, p3, p4] in percent
    """
    # P(y > k) for each threshold k=0..3  →  shape (4,)
    threshold_probs = torch.sigmoid(logits[0])   # remove batch dim

    # Grade = count of thresholds where P(y > k) > 0.5
    grade = int((threshold_probs > 0.5).sum().item())

    # Build per-class probabilities from cumulative threshold probs
    # P(y=0) = 1 - P(y>0)
    # P(y=k) = P(y>k-1) - P(y>k)   for k=1,2,3
    # P(y=4) = P(y>3)
    tp = threshold_probs.tolist()
    class_probs = [
        1.0 - tp[0],
        tp[0] - tp[1],
        tp[1] - tp[2],
        tp[2] - tp[3],
        tp[3],
    ]
    # Clamp negatives (can occur due to non-monotonic logits)
    class_probs = [max(0.0, p) for p in class_probs]
    total = sum(class_probs) or 1.0
    class_probs = [p / total for p in class_probs]   # renormalise to sum=1

    confidence = round(class_probs[grade] * 100, 1)
    probs_pct  = [round(p * 100, 1) for p in class_probs]

    return grade, confidence, probs_pct


# ── Global model reference ─────────────────────────────────────────────────────
MODEL: Optional[torch.nn.Module] = None


def load_model() -> torch.nn.Module:
    log.info("Loading model from %s ...", MODEL_PATH)
    mdl = CNNTransformerOrdinal()
    state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    mdl.load_state_dict(state)
    mdl.eval()
    mdl.to(DEVICE)
    log.info("Model ready on %s", DEVICE)
    return mdl


# ── Lifespan (load model once at startup, release on shutdown) ─────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL
    MODEL = load_model()
    yield
    MODEL = None


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title       ="RetinaScan AI",
    description ="Diabetic retinopathy grading from fundus photographs (DR Grade 0-4)",
    version     ="1.0.0",
    lifespan    =lifespan,
    docs_url    ="/docs",
    redoc_url   ="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins =["*"],
    allow_methods =["GET", "POST"],
    allow_headers =["*"],
)


# ── Pydantic schemas ───────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    right: Optional[str] = None
    left:  Optional[str] = None

    model_config = {"json_schema_extra": {
        "example": {
            "right": "data:image/jpeg;base64,/9j/4AAQ...",
            "left":  "data:image/png;base64,iVBOR..."
        }
    }}


class EyeResult(BaseModel):
    severity:      int
    label:         str
    description:   str
    color:         str
    advice:        str
    confidence:    float
    probabilities: list[float]


class PredictResponse(BaseModel):
    success: bool
    results: dict[str, EyeResult]


# ── Inference helpers ──────────────────────────────────────────────────────────
def preprocess(image_b64: str) -> torch.Tensor:
    """Decode base64 data-URL -> normalised (1,3,224,224) tensor."""
    raw = base64.b64decode(image_b64.split(",")[1])
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return TRANSFORM(img).unsqueeze(0).to(DEVICE)


def infer_eye(image_b64: str) -> EyeResult:
    tensor = preprocess(image_b64)
    with torch.no_grad():
        logits = MODEL(tensor)          # shape: (1, 4)  — CORAL thresholds

    grade, confidence, probs_pct = coral_logits_to_grade(logits)

    return EyeResult(
        severity      =grade,
        confidence    =confidence,
        probabilities =probs_pct,
        **SEVERITY[grade],
    )


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health():
    """Liveness probe for Docker healthcheck and Cloud Run."""
    return {
        "status":       "ok",
        "model_loaded": MODEL is not None,
        "device":       str(DEVICE),
    }


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Inference"],
    summary="Grade diabetic retinopathy from fundus images",
)
async def predict(body: PredictRequest):
    """
    Submit base64-encoded fundus images for right and/or left eye.
    Returns DR grade (0-4), confidence, per-class probabilities, and clinical advice.
    """
    if MODEL is None:
        raise HTTPException(503, "Model not loaded — check server logs.")

    if not body.right and not body.left:
        raise HTTPException(400, "Provide at least one eye image (right or left).")

    results: dict[str, EyeResult] = {}

    for eye, img_b64 in [("right", body.right), ("left", body.left)]:
        if img_b64:
            try:
                results[eye] = infer_eye(img_b64)
                log.info("Graded %s eye -> %s (%.1f%%)",
                         eye, results[eye].label, results[eye].confidence)
            except Exception as exc:
                log.exception("Inference failed for %s eye", eye)
                raise HTTPException(422, f"{eye} eye error: {exc}") from exc

    return PredictResponse(success=True, results=results)