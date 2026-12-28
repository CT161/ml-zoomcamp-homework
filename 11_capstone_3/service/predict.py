# FILE LOCATION:  ./service/predict.py

from __future__ import annotations  # Defer annotation evaluation for forward references in type hints.

import argparse                      # Parses CLI arguments when running the pipeline module directly.
from   dataclasses import dataclass  # Holds the loaded model, transform, labels, and device together.
from   io          import BytesIO    # Wraps uploaded raw image bytes as a file-like stream for Pillow.
from   pathlib     import Path       # Cross-platform filesystem path handling.
from   typing      import (          # Static type hints for clarity.
                     Any,            #  A value of any type; use sparingly because it provides little type checking.
                     Dict,           #  A dictionary type, such as Dict[str, int].
                     List,           #  A list type, such as List[str].
                     Optional,       #  A value that may be a type or None, such as Optional[str].
                     Tuple,          #  A tuple type, such as Tuple[int, str].
                     Union,          #  A value that may be one of several types, such as Union[int, str].
)
from   fastapi     import(           # HTTP routing and multipart uploads.
                     APIRouter,      #  Creates a group of related routes that can be included in a FastAPI app.
                     FastAPI,        #  Creates the main FastAPI application instance.
                     File,           #  Declares a request parameter as an uploaded file.
                     HTTPException,  #  Raises an HTTP error response, such as 404 or 400.
                     UploadFile,     #  Represents an uploaded file and provides methods to read it.
                   )
import numpy       as np             # Probability array sorting and finiteness checks.
from   PIL         import Image      # Opens and normalizes image files/streams.
import torch                         # Core PyTorch tensors, device placement, and checkpoint loading.
import torch.nn    as nn             # Neural network layers and head replacement.
from   torchvision import models     # Pretrained backbones and default weight enums.

# Basic Parameters 
IMG_SIZE          = 256  

# Canonical 10-class tomato disease mapping matching the training script.
CLASSES: Dict[int, Dict[str, str]] = {
    0: {"disease_name" : "Tomato__Bacterial_spot", "short_code": "TMBS"},
    1: {"disease_name" : "Tomato_Early_blight", "short_code": "TEB"},
    2: {"disease_name" : "Tomato__Late_blight", "short_code": "TLB"},
    3: {"disease_name" : "Tomato__Leaf_Mold", "short_code": "TLM"},
    4: {"disease_name" : "Tomato__Septoria_leaf_spot", "short_code": "TSLS"},
    5: {"disease_name" : "Tomato__Spider_mites Two-spotted_spider_mite", "short_code": "TSM"},
    6: {"disease_name" : "Tomato__Target_Spot", "short_code": "TTS"},
    7: {"disease_name" : "Tomato__Tomato_Yellow_Leaf_Curl_Virus", "short_code": "TYLCV"},
    8: {"disease_name" : "Tomato__Tomato_mosaic_virus", "short_code": "TMV"},
    9: {"disease_name" : "Tomato___healthy", "short_code": "TH"},
}
DEFAULT_CLASS_NAMES: List[str] = [CLASSES[i]["disease_name"] for i in range(len(CLASSES))]  # Ordered label list.

ImageInput = Union[str, Path, bytes, Image.Image]  # Supported image inputs for inference.


def _resolve_arch_weights(arch: str) -> Tuple[str, Any]:
    """Normalize an architecture name and return its matching torchvision DEFAULT weights enum."""
    arch_key = arch.lower().replace("-", "_")  # Normalize hyphenated names like `mobilenet-v3-small`.

    if arch_key == "mobilenet_v3_small":
        return arch_key, models.MobileNet_V3_Small_Weights.DEFAULT
    if arch_key == "mobilenet_v3_large":
        return arch_key, models.MobileNet_V3_Large_Weights.DEFAULT
    if arch_key == "resnet18":
        return arch_key, models.ResNet18_Weights.DEFAULT
    raise ValueError(f"Unsupported architecture: {arch!r}")  # Fail fast on unknown backbones.


def _build_inference_model(arch: str, num_classes: int) -> nn.Module:
    """Instantiate the backbone with a swapped head using `weights=None` to avoid downloads."""
    arch_key, _   = _resolve_arch_weights(arch)  # Validate and normalize the architecture key.

    if arch_key   == "mobilenet_v3_small":
        model     =  models.mobilenet_v3_small(weights=None)  # Build skeleton; weights come from checkpoint.
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)  # Match class count.
    elif arch_key == "mobilenet_v3_large":
        model     =  models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch_key == "resnet18":
        model     =  models.resnet18(weights=None)
        model.fc  =  nn.Linear(model.fc.in_features, num_classes)  # Swap ResNet's final FC layer.
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}")

    return model


@dataclass
class TomatoPredictionPipeline:
    """Scikit-learn-style inference pipeline bundling preprocessing, model, and label metadata."""

    model           : nn.Module              # Loaded PyTorch classifier in eval mode.
    preprocess      : Any                    # Official torchvision preprocessing transform matching the backbone.
    class_names     : List[str]              # Ordered class labels corresponding to output logit indices.
    arch            : str                    # Normalized backbone name.
    device          : torch.device           # Execution device (CPU or CUDA).
    checkpoint_path : Optional[Path] = None  # Source `.pth` file for traceability.

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Load a saved `.pth` checkpoint into a ready-to-call inference pipeline."""
        ckpt_path         = Path(checkpoint_path)           # Normalize path input.
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # Prefer caller-specified device; otherwise use GPU when available.
        target_device     = (
                                torch.device(device)
                                if device is not None
                                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
                            )

        payload           = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # Load metadata + weights.
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError(f"Invalid checkpoint format in {ckpt_path}")

        arch              = str(payload.get("model") or payload.get("architecture") or "mobilenet_v3_small")
        arch_key, weights = _resolve_arch_weights(arch)     # Resolve matching preprocessing transforms.

        saved_classes     = payload.get("class_names")      # Reuse label order embedded at training time.
        class_names       = (
                                list(saved_classes)
                                if isinstance(saved_classes, (list, tuple)) and len(saved_classes) > 0
                                else list(DEFAULT_CLASS_NAMES)
                            )

        model             = _build_inference_model(arch=arch_key, num_classes=len(class_names))
        model.load_state_dict(payload["model_state_dict"])  # Restore trained weights.
        model.to(target_device)                             # Move tensors/parameters to target device.
        model.eval()                                        # Disable dropout and use running BatchNorm stats.

        return cls(
            model           = model,
            preprocess      = weights.transforms(),
            class_names     = class_names,
            arch            = arch_key,
            device          = target_device,
            checkpoint_path = ckpt_path,
        )

    @classmethod
    def from_latest_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        arch: str   = "mobilenet_v3_small",
        device: Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Select the lowest-loss (or newest `best`) checkpoint for `arch` and load it."""
        ckpt_dir    = Path(checkpoint_dir)
        arch_key, _ = _resolve_arch_weights(arch)
        candidates  = list(ckpt_dir.glob(f"tomato__{arch_key}__*.pth"))  # Find matching artifacts.
        if not candidates:
            raise FileNotFoundError(f"No checkpoints for {arch_key!r} in {ckpt_dir}")

        best_tagged = [p for p in candidates if "__best" in p.stem]  # Prefer dedicated best checkpoints.
        pool        = best_tagged or candidates

        def _score(path: Path) -> Tuple[float, float]:
            # Rank by lowest validation loss first, breaking ties by most recent mtime.
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                for key in ("best_val_loss", "val_loss"):
                    val = payload.get(key)
                    if isinstance(val, (int, float)) and np.isfinite(val):
                        return float(val), -path.stat().st_mtime
            return float("inf"), -path.stat().st_mtime

        best_path   = min(pool, key=_score)
        return cls.from_checkpoint(best_path, device=device)

    def ping(self) -> str:
        """Return 'pong' for liveness checks."""
        return "pong"

    @staticmethod
    def _to_pil_rgb(source: ImageInput) -> Image.Image:
        """Convert a file path, raw bytes, or PIL Image into a 3-channel RGB image."""
        if isinstance(source, Image.Image):
            return source.convert("RGB")  # Copy/convert in-memory PIL image.
        if isinstance(source, bytes):
            with Image.open(BytesIO(source)) as img:
                return img.convert("RGB")  # Decode uploaded bytes (e.g., from FastAPI).
        path       = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as img:
            return img.convert("RGB")  # Read image from disk.

    def predict_proba(self, images: List[ImageInput]) -> np.ndarray:
        """Return an `(N, C)` NumPy array of class probabilities (mirrors `predict_proba(X)`)."""
        if not images:
            return np.empty((0, len(self.class_names)), dtype=np.float32)  # Empty batch guard.

        # Preprocess every image identically and stack into a single batch tensor.
        batch      = torch.stack([self.preprocess(self._to_pil_rgb(img)) for img in images]).to(
            self.device
        )
        with torch.inference_mode():  # Disable autograd overhead during inference.
            logits = self.model(batch)  # Compute raw class logits.
            probs  = torch.softmax(logits, dim=1)  # Convert logits to calibrated probabilities.
        return probs.cpu().numpy()  # Return NumPy array for easy downstream serialization.

    def predict(
        self,
        images: Union[ImageInput, List[ImageInput]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Predict disease labels and probabilities for a single image or a batch."""
        items = [images] if not isinstance(images, list) else images  # Normalize to a list.
        probs = self.predict_proba(items)  # Run batched forward pass.

        results: List[Dict[str, Any]] = []
        for row in probs:
            ranked_idx      = np.argsort(row)[::-1][: max(1, top_k)]  # Sort indices descending by prob.
            top_predictions = [
                                {
                                    "class_id"    : int(idx),
                                    "disease_name": self.class_names[int(idx)],
                                    "probability" : float(row[int(idx)]),
                                }
                                for idx in ranked_idx
                              ]
            best            = top_predictions[0]  # Highest-probability class is the primary prediction.
            results.append(
                {
                    "disease_name": best["disease_name"],
                    "class_id"    : best["class_id"],
                    "confidence"  : best["probability"],
                    "top_k"       : top_predictions,
                }
            )
        return results


def make_prediction_pipeline(
    checkpoint_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> TomatoPredictionPipeline:
    """Factory helper analogous to `sklearn.pipeline.make_pipeline`."""
    return TomatoPredictionPipeline.from_checkpoint(checkpoint_path=checkpoint_path, device=device)


def create_router(pipeline: Optional[TomatoPredictionPipeline] = None) -> APIRouter:
    """Build a FastAPI router exposing `GET /ping` -> `'pong'` and `POST /predict`."""
    router = APIRouter()  # Group service endpoints cleanly.

    @router.get("/ping")
    def ping() -> str:
        # Delegate to the pipeline instance when available so health checks stay uniform.
        if pipeline is not None:
            return pipeline.ping()
        return "pong"

    @router.post("/predict")
    async def predict_endpoint(file: UploadFile = File(...)) -> Dict[str, Any]:
        # Reject requests early if the service started without a loaded checkpoint.
        if pipeline is None:
            raise HTTP
