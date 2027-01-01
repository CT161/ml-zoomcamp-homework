# ---------------------------------------------------------------------------
# PROJECT:   Tomato Disease Classifier
# PURPOSE:   1. Identify totato health or disease from a leaf image 
#            2. Define FastAPI application
# FILE NAME: predict.py
# FILE PATH: ./service/predict.py
# MAINTENANCE:
#            Update line 47 to name an improved checkpoint file whenever the model is retrained
#            (New checkpint files should be dropped into the service root directory)
# ---------------------------------------------------------------------------
from __future__    import annotations # Defer annotation evaluation for forward references in type hints 

import argparse                       # Parses CLI arguments when running the module directly 
from   dataclasses import dataclass   # Holds the loaded model, transform, labels, and device together 
from   io          import BytesIO     # Wraps uploaded raw image bytes as a stream for Pillow 
import asyncio                        # Supports multi-threaded processing 
import threading                      # Supports multi-threading for concurrent prediction requests
import json                           # Formats CLI prediction output 
from   pathlib     import Path        # Cross-platform filesystem path handling 
from   typing      import (           # Static type hints for clarity 
                     Any,             #  Disables dtype checking 
                     Dict,            #  Allows dtype enforcement in dictionary key/value pairs 
                     List,            #  Allows dtype enforcement in lists 
                     Optional,        #  Supports selective dtype enforcement 
                     Tuple,           #  Allows dtype enforcement for elements inside of a tuple 
                     Union,           #  Tells dtype checkers that an image parameter can be a path object of type string 
                   )
from   fastapi     import (           # HTTP routing and multipart uploads 
                     APIRouter,       #  Subrouter for grouping endpoints inside of a FastAPI app 
                     FastAPI,         #  Main web application object 
                     File,            #  Support multipart form data as a request 
                     HTTPException,   #  Support raising structured HTTP error responses 
                     UploadFile,      #  Support representing uploaded files in a request stream 
                     Query,           #
                   )
import numpy       as np              # Probability sorting and finiteness checks 
from   PIL         import ( 
                     Image,            # Opens and normalizes image files/streams 
                     UnidentifiedImageError, # Supports handling for unknown image formats
                   )
import torch                          # Core PyTorch tensors, device placement, and loading 
import torch.nn    as nn              # Neural network layers and head replacement 
from   torchvision import models      # Pretrained backbones and default weight enums 

# Hardcoded checkpoint directory anchored relative to this file (one level above ./service).
CHECKPOINT_DIR: Path          = Path.cwd()     # In DEV, the parh was 'Path(__file__).resolve().parents[1] / "development" / "checkpoints"'
CHECKPOINT_FILE               = "tomato__MobileNet_V3_Small__epoch_08__2026-12-24_12-11-15.pth"  # Hardcoded checkpoint filename.
DEFAULT_CHECKPOINT_PATH: Path = CHECKPOINT_DIR / CHECKPOINT_FILE  # Full path to the locked checkpoint.

# Canonical 10-class tomato disease mapping matching the label order used during training.
CLASSES: Dict[int, Dict[str, str]] = {
    0: {"disease_name": "Tomato__Bacterial_spot",                       "short_code": "TMBS"},
    1: {"disease_name": "Tomato_Early_blight",                          "short_code": "TEB"},
    2: {"disease_name": "Tomato__Late_blight",                          "short_code": "TLB"},
    3: {"disease_name": "Tomato__Leaf_Mold",                            "short_code": "TLM"},
    4: {"disease_name": "Tomato__Septoria_leaf_spot",                   "short_code": "TSLS"},
    5: {"disease_name": "Tomato__Spider_mites Two-spotted_spider_mite", "short_code": "TSM"},
    6: {"disease_name": "Tomato__Target_Spot",                          "short_code": "TTS"},
    7: {"disease_name": "Tomato__Tomato_Yellow_Leaf_Curl_Virus",        "short_code": "TYLCV"},
    8: {"disease_name": "Tomato__Tomato_mosaic_virus",                  "short_code": "TMV"},
    9: {"disease_name": "Tomato___healthy",                             "short_code": "TH"},
}
DEFAULT_CLASS_NAMES: List[str] = [CLASSES[i]["disease_name"] for i in range(len(CLASSES))]  # Fallback order.

ImageInput = Union[str, Path, bytes, Image.Image]                         # Accepted image representations for inference.


def _resolve_arch_weights(arch: str) -> Tuple[str, Any]:
    """Normalize an architecture name and return its matching torchvision DEFAULT weights enum."""
    arch_key = arch.lower().replace("-", "_")                             # Normalize kebab-case names to snake_case.

    if arch_key == "mobilenet_v3_small":
        return arch_key, models.MobileNet_V3_Small_Weights.DEFAULT        # Small MobileNetV3 transforms.
    if arch_key == "mobilenet_v3_large":
        return arch_key, models.MobileNet_V3_Large_Weights.DEFAULT        # Large MobileNetV3 transforms.
    if arch_key == "resnet18":
        return arch_key, models.ResNet18_Weights.DEFAULT                  # ResNet-18 transforms.
    raise ValueError(f"Unsupported architecture: {arch!r}")               # Fail fast on unknown backbones.


def _build_inference_model(arch: str, num_classes: int) -> nn.Module:
    """Instantiate the backbone with a swapped classification head (`weights=None` avoids downloads)."""
    arch_key, _ = _resolve_arch_weights(arch)                             # Validate architecture before constructing layers.

    if arch_key == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)                   # Build skeleton; weights come from checkpoint.
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)  # Swap head.
    elif arch_key == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)                   # Build skeleton without downloading weights.
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)  # Swap head.
    elif arch_key == "resnet18":
        model = models.resnet18(weights=None)                             # Build ResNet-18 skeleton without downloads.
        model.fc = nn.Linear(model.fc.in_features, num_classes)           # Replace final FC layer.
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}")           # Defensive guard for completeness.

    return model


def _select_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Resolve an explicit device or auto-select CUDA, then MPS, then CPU."""
    if device is not None:
        return torch.device(device)                                       # Respect caller-specified device override.
    if torch.cuda.is_available():
        return torch.device("cuda")                                       # Prefer NVIDIA GPU when available.
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")                                        # Fall back to Apple Silicon GPU if supported.
    return torch.device("cpu")                                            # Default to CPU execution.


@dataclass
class TomatoPredictionPipeline:
    """Inference pipeline bundling preprocessing, model, device, and label metadata."""

    model:           nn.Module                                            # Loaded PyTorch model in eval mode.
    preprocess:      Any                                                  # Backbone-aligned torchvision preprocessing transform.
    class_names:     List[str]                                            # Ordered class labels indexed by output logit position.
    arch:            str                                                  # Normalized architecture identifier.
    device:          torch.device                                         # Execution device for tensors and model weights.
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH                       # Source checkpoint path when loaded from disk.

    @staticmethod
    def _normalize_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Strip known wrapper prefixes (e.g. `base_model.`, `module.`) from checkpoint keys."""
        prefixes                  = ("base_model.", "module.")            # Common wrappers from training scripts and DataParallel.
        normalized: Dict[str, torch.Tensor] = {}

        for key, tensor in state_dict.items():
            clean_key             = key
            for prefix in prefixes:
                if clean_key.startswith(prefix):
                    clean_key     = clean_key[len(prefix) :]              # Remove wrapper prefix so bare torchvision keys match.
                    break
            normalized[clean_key] = tensor

        return normalized

    @classmethod
    def _from_payload(
        cls,
        payload: Dict[str, Any],
        checkpoint_path: Path,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Build a pipeline from a previously deserialized checkpoint dictionary."""
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid checkpoint payload type in {checkpoint_path}: {type(payload).__name__}")

        raw_state_dict      = payload.get("model_state_dict")
        if not isinstance(raw_state_dict, dict) or not raw_state_dict:
            raise ValueError(f"Checkpoint missing valid 'model_state_dict' in {checkpoint_path}")

        # Resolve architecture and matching torchvision preprocessing transforms.
        arch_raw            = payload.get("model") or payload.get("architecture") or "mobilenet_v3_small"
        arch_key, weights   = _resolve_arch_weights(str(arch_raw))

        # Prefer class names embedded in the checkpoint; fall back to the canonical 10-class ordering.
        saved_classes       = payload.get("class_names")
        if isinstance(saved_classes, (list, tuple)) and len(saved_classes) > 0:
            class_names     = [str(label) for label in saved_classes]
        else:
            class_names     = list(DEFAULT_CLASS_NAMES)

        # Build the bare backbone with the swapped head, normalize keys, and restore weights.
        model               = _build_inference_model(
                                arch        = arch_key, 
                                num_classes = len(class_names)
                                )
        state_dict          = cls._normalize_state_dict(raw_state_dict)
        model.load_state_dict(
          state_dict, 
          strict = True
        )                                                                 # Fail loudly if architecture/head still mismatches.

        # Move to the target device and lock inference behavior (disable dropout, freeze BatchNorm stats).
        target_device       = _select_device(device)
        model.to(target_device)
        model.eval()

        return cls(
            model           = model,
            preprocess      = weights.transforms(),
            class_names     = class_names,
            arch            = arch_key,
            device          = target_device,
            checkpoint_path = checkpoint_path,
        )


    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
        device:          Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Load a saved `.pth` checkpoint into a ready-to-call inference pipeline."""
        ckpt_path           = Path(checkpoint_path)                       # Normalize string/Path input.
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}") # Fail fast on missing file.

        # weights_only = False is used for trusted training checkpoints containing metadata dicts.
        payload        = torch.load(
                           ckpt_path, 
                           map_location = "cpu", 
                           weights_only = False
                         )                                                # Load to CPU first.
        return cls._from_payload(
                 payload         = payload, 
                 checkpoint_path = ckpt_path, 
                 device          = device
               )                                                          # Build pipeline.

    @classmethod
    def from_latest_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path] = CHECKPOINT_DIR,
        arch:           str = "mobilenet_v3_small",
        device:         Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Select the lowest-loss (or newest `best`) checkpoint for `arch` and load it."""
        ckpt_dir     = Path(checkpoint_dir)                               # Normalize directory path.
        arch_key, _  = _resolve_arch_weights(arch)                        # Validate and normalize architecture name.
        candidates   = list(ckpt_dir.glob(f"tomato__{arch_key}__*.pth"))  # Find matching checkpoints.
        if not candidates:
            raise FileNotFoundError(f"No checkpoints for {arch_key!r} in {ckpt_dir}")  # Fail if none exist.

        best_tagged  = [p for p in candidates if "__best" in p.stem]      # Prefer checkpoints tagged as best.
        pool         = best_tagged or candidates                          # Fall back to all matching checkpoints if none are tagged.
        loaded_payloads: Dict[Path, Any] = {}                             # Cache loaded payloads to avoid a second disk read.

        def _score(path: Path) -> Tuple[float, float]:
            payload  = torch.load(
                         path, 
                         map_location = "cpu", 
                         weights_only = False
                       )                                                  # Read candidate once.
            loaded_payloads[path] = payload                               # Store for reuse if this candidate wins.
            if isinstance(payload, dict):
                for key in ("best_val_loss", "val_loss"):                 # Prefer explicit validation loss metrics.
                    val = payload.get(key)
                    if isinstance(val, (int, float)) and np.isfinite(val):
                        return float(val), -path.stat().st_mtime          # Lower loss wins; newer breaks ties.
            return float("inf"), -path.stat().st_mtime                    # Fallback when no finite loss is recorded.

        best_path     = min(pool, key = _score)                           # Pick the top-scoring checkpoint path.
        return cls._from_payload(
            payload         = loaded_payloads[best_path],                 # Reuse cached payload instead of reloading from disk.
            checkpoint_path = best_path,                                  # Preserve winning path.
            device          = device,                                     # Forward requested device.
        )

    def ping(self) -> str:
        """Return 'pong' for liveness checks."""
        return "pong"                                                     # Simple health response.

    @staticmethod
    def _to_pil_rgb(source: ImageInput) -> Image.Image:
        """Convert a file path, raw bytes, or PIL Image into a 3-channel RGB image."""
        if isinstance(source, Image.Image):
            return source.convert("RGB")                                  # Normalize in-memory PIL images to 3 channels.
        if isinstance(source, (bytes, bytearray, memoryview)):
            with Image.open(BytesIO(source)) as img:
                return img.convert("RGB")                                 # Decode uploaded bytes and copy RGB pixels.
        path         = Path(source)                                       # Treat remaining inputs as filesystem paths.
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")           # Fail fast on missing image path.
        with Image.open(path) as img:
            return img.convert("RGB")                                     # Read image from disk and force 3 channels.

    def predict_proba(self, images: List[ImageInput]) -> np.ndarray:
        """Return an `(N, C)` NumPy array of class probabilities."""
        if not images:
            return np.empty((0, len(self.class_names)), dtype=np.float32) # Preserve (0, C) shape.

        tensors = [self.preprocess(self._to_pil_rgb(img)) for img in images]  # Preprocess each image.
        batch   = torch.stack(tensors).to(self.device)                    # Stack into an (N, C, H, W) batch on device.

        with torch.inference_mode():                                      # Disable autograd and reduce memory overhead during inference.
            logits = self.model(batch)                                    # Compute raw class logits.
            probs  = torch.softmax(
                       logits, 
                       dim = 1
                     )                                                    # Convert logits to per-sample probabilities.

        return probs.cpu().numpy()                                        # Return probabilities as a CPU NumPy array.

    def predict(
        self,
        images: Union[ImageInput, List[ImageInput], Tuple[ImageInput, ...]],
        top_k:  int = 3,
    ) -> List[Dict[str, Any]]:
        """Predict disease labels and probabilities for a single image or a batch."""
        items = list(images) if isinstance(images, (list, tuple)) else [images]  # Normalize batch input.
        probs = self.predict_proba(items)                                 # Run batched forward pass.
        limit = max(1, min(top_k, len(self.class_names)))                 # Clamp top_k to valid class range.

        results: List[Dict[str, Any]] = []
        for row in probs:
            ranked_idx = np.argsort(row)[::-1][:limit]                    # Indices sorted descending by probability.
            top_predictions = [
                {
                    "class_id": int(idx),                                 # Numeric class index.
                    "disease_name": self.class_names[int(idx)],           # Canonical disease label.
                    "probability": float(row[int(idx)]),                  # Calibrated softmax score.
                }
                for idx in ranked_idx
            ]
            best = top_predictions[0]                                     # Highest-probability prediction.
            results.append(
                {
                    "disease_name": best["disease_name"],                 # Top-1 label shortcut.
                    "class_id":     best["class_id"],                     # Top-1 index shortcut.
                    "confidence":   best["probability"],                  # Top-1 probability shortcut.
                    "top_k":        top_predictions,                      # Ranked candidate list.
                }
            )
        return results                                                    # Return one result dictionary per input image.


def make_prediction_pipeline(
    checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
    device:          Optional[Union[str, torch.device]] = None,
) -> TomatoPredictionPipeline:
    """Factory helper analogous to `sklearn.pipeline.make_pipeline`."""
    return TomatoPredictionPipeline.from_checkpoint(
             checkpoint_path = checkpoint_path, 
             device          = device
           )


def create_router(pipeline: Optional[TomatoPredictionPipeline] = None) -> APIRouter:
    """Build a FastAPI router exposing `GET /ping` -> `'pong'` and `POST /predict`."""
    router     = APIRouter()                                              # Group service endpoints onto a reusable router.
    infer_lock = threading.Lock()                                         # Guard model calls for thread safety across worker threads.

    @router.get("/ping")
    def ping() -> str:
        return pipeline.ping() if pipeline is not None else "pong"        # Report liveness.

    @router.post("/predict")
    async def predict_endpoint(
        file:  UploadFile = File(...),                                    # Multipart image upload.
        top_k: int = Query(
                       default = 3, 
                       ge      = 1, 
                       le      = len(DEFAULT_CLASS_NAMES)
                     ),                                                   # Validated top-k count.
    ) -> Dict[str, Any]:
        if pipeline is None:
            raise HTTPException(
                    status_code = 503, 
                    detail      = "Prediction pipeline is not loaded."
                  )                                                       # Not ready.

        try:
            raw_bytes = await file.read()                                 # Read uploaded file bytes into memory.
        finally:
            await file.close()                                            # Release underlying upload spool/handle.

        if not raw_bytes:
            raise HTTPException(
                    status_code = 400, 
                    detail      = "Uploaded file is empty."
                  )                                                       # Reject empty body.

        def _run_inference() -> List[Dict[str, Any]]:
            with infer_lock:                                              # Serialize concurrent calls to protect shared model/device state.
                return pipeline.predict(
                         raw_bytes, 
                         top_k  = top_k
                       )                                                  # Run inference on decoded bytes.

        try:
            predictions = await asyncio.to_thread(_run_inference)         # Avoid blocking the event loop.
        except (FileNotFoundError, UnidentifiedImageError, ValueError) as exc:
            raise HTTPException(
                    status_code = 400, 
                    detail      = f"Unable to process image: {exc}"
                  ) from exc

        return {
            "filename":   file.filename,                                  # Echo original filename for client correlation.
            "arch":       pipeline.arch,                                  # Report active backbone name.
            "prediction": predictions[0],                                 # Return single-image prediction payload.
        }

    return router


def create_app(checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH) -> FastAPI:
    """Create a FastAPI app preloaded from `DEFAULT_CHECKPOINT_PATH` (or an explicit path)."""
    app = FastAPI(title="Tomato Disease Classifier")
    loaded_pipeline = TomatoPredictionPipeline.from_checkpoint(checkpoint_path)
    app.include_router(create_router(loaded_pipeline))
    return app

def _parse_args() -> argparse.Namespace:
    parser      = argparse.ArgumentParser(
                    description = "Run tomato disease inference from a checkpoint"
                  )
    parser.add_argument(
        "--checkpoint",
        type    = Path,
        default = DEFAULT_CHECKPOINT_PATH,
        help    = "Path to .pth checkpoint (defaults to CHECKPOINT_DIR / CHECKPOINT_FILE)",
    )
    parser.add_argument("--image",      type = Path, required = True, help = "Path to input leaf image")
    parser.add_argument("--top-k",      type = int,  default  = 3,    help = "Number of top classes to return")
    parser.add_argument("--device",     type = str,  default  = None, help = "Override device (cpu or cuda)")
    return parser.parse_args()                                            # Parse CLI flags.

# Create launching point for FastAPI web service
app         =  create_app()


if __name__ == "__main__": 
    args            = _parse_args()                                       # Read CLI arguments.
    pipe            = TomatoPredictionPipeline.from_checkpoint(
                        args.checkpoint, 
                        device = args.device
                      )                                                   # Load model.
    output          = pipe.predict(
                        args.image, 
                        top_k  = args.top_k
                      )                                                   # Run prediction on CLI image.
    print(json.dumps(output, indent = 2))                                 # Emit formatted JSON for scripts and smoke tests.
