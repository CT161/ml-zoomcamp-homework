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

# Canonical 10-class tomato disease mapping matching the training script.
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
DEFAULT_CLASS_NAMES: List[str] = [CLASSES[i]["disease_name"] for i in range(len(CLASSES))]  # Ordered label list.

ImageInput = Union[str, Path, bytes, Image.Image]  # Supported image inputs for inference.


def _resolve_arch_weights(arch: str) -> Tuple[str, Any]:
    """Normalize an architecture name and return its matching torchvision DEFAULT weights enum."""
    arch_key = arch.lower().replace("-", "_")  # Normalize hyphenated names.

    if arch_key == "mobilenet_v3_small":
        return arch_key, models.MobileNet_V3_Small_Weights.DEFAULT
    if arch_key == "mobilenet_v3_large":
        return arch_key, models.MobileNet_V3_Large_Weights.DEFAULT
    if arch_key == "resnet18":
        return arch_key, models.ResNet18_Weights.DEFAULT
    raise ValueError(f"Unsupported architecture: {arch!r}")  # Fail fast on unsupported backbones.


def _build_inference_model(arch: str, num_classes: int) -> nn.Module:
    """Instantiate the backbone with a swapped head using `weights=None` to avoid downloads."""
    arch_key, _   = _resolve_arch_weights(arch)

    if arch_key   == "mobilenet_v3_small":
        model     =  models.mobilenet_v3_small(weights=None)  # Weights come from checkpoint.
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch_key == "mobilenet_v3_large":
        model     =  models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch_key == "resnet18":
        model     =  models.resnet18(weights=None)
        model.fc  =  nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}")

    return model


@dataclass
class TomatoPredictionPipeline:
    """Inference pipeline bundling preprocessing, model, device, and label metadata."""

    model:           nn.Module
    preprocess:      Any
    class_names:     List[str]
    arch:            str
    device:          torch.device
    checkpoint_path: Optional[Path] = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Load a saved `.pth` checkpoint into a ready-to-call inference pipeline."""
        ckpt_path     = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        target_device = (
                          torch.device(device)
                          if   device is not None
                          else torch.device("cuda" if torch.cuda.is_available() else "cpu")
                        )

        payload       = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError(f"Invalid checkpoint format in {ckpt_path}")

        arch          = str(payload.get("model") or payload.get("architecture") or "mobilenet_v3_small")
        arch_key, weights = _resolve_arch_weights(arch)

        saved_classes = payload.get("class_names")
        class_names   = (
            list(saved_classes)
            if isinstance(saved_classes, (list, tuple)) and len(saved_classes) > 0
            else list(DEFAULT_CLASS_NAMES)
        )

        model         = _build_inference_model(arch=arch_key, num_classes=len(class_names))
        model.load_state_dict(payload["model_state_dict"])
        model.to(target_device)
        model.eval()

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
        arch:           str   = "mobilenet_v3_small",
        device:         Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Select the lowest-loss (or newest `best`) checkpoint for `arch` and load it."""
        ckpt_dir    = Path(checkpoint_dir)
        arch_key, _ = _resolve_arch_weights(arch)
        candidates  = list(ckpt_dir.glob(f"tomato__{arch_key}__*.pth"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoints for {arch_key!r} in {ckpt_dir}")

        best_tagged = [p for p in candidates if "__best" in p.stem]
        pool        = best_tagged or candidates

        def _score(path: Path) -> Tuple[float, float]:
            payload = torch.load(
                        path, 
                        map_location = "cpu", 
                        weights_only = False
                      )
            if isinstance(payload, dict):
                for key in ("best_val_loss", "val_loss"):
                    val = payload.get(key)
                    if isinstance(val, (int, float)) and np.isfinite(val):
                        return float(val), -path.stat().st_mtime
            return float("inf"), -path.stat().st_mtime

        best_path   = min(pool, key=_score)
        return cls.from_checkpoint(
          best_path, 
          device = device
        )

    def ping(self) -> str:
        """Return 'pong' for liveness checks."""
        return "pong"

    @staticmethod
    def _to_pil_rgb(source: ImageInput) -> Image.Image:
        """Convert a file path, raw bytes, or PIL Image into a 3-channel RGB image."""
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if isinstance(source, bytes):
            with Image.open(BytesIO(source)) as img:
                return img.convert("RGB")
        path        = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as img:
            return img.convert("RGB")

    def predict_proba(self, images: List[ImageInput]) -> np.ndarray:
        """Return an `(N, C)` NumPy array of class probabilities."""
        if not images:
            return np.empty((0, len(self.class_names)), dtype=np.float32)

        batch       = torch.stack([self.preprocess(self._to_pil_rgb(img)) for img in images]).to(self.device)
        with torch.inference_mode():
            logits  = self.model(batch)
            probs   = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    def predict(
        self,
        images: Union[ImageInput, List[ImageInput]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Predict disease labels and probabilities for a single image or a batch."""
        items      = [images] if not isinstance(images, list) else images
        probs      = self.predict_proba(items)

        results: List[Dict[str, Any]] = []
        for row in probs:
            ranked_idx      = np.argsort(row)[::-1][: max(1, top_k)]
            top_predictions = [
                {
                    "class_id": int(idx),
                    "disease_name": self.class_names[int(idx)],
                    "probability":  float(row[int(idx)]),
                }
                for idx in ranked_idx
            ]
            best = top_predictions[0]
            results.append(
                {
                    "disease_name": best["disease_name"],
                    "class_id":     best["class_id"],
                    "confidence":   best["probability"],
                    "top_k":        top_predictions,
                }
            )
        return results


def make_prediction_pipeline(
    checkpoint_path: Union[str, Path],
    device:          Optional[Union[str, torch.device]] = None,
) -> TomatoPredictionPipeline:
    """Factory helper analogous to `sklearn.pipeline.make_pipeline`."""
    
    return TomatoPredictionPipeline.from_checkpoint(
             checkpoint_path = checkpoint_path, 
             device          = device
           )


def create_router(pipeline: Optional[TomatoPredictionPipeline] = None) -> APIRouter:
    """Build a FastAPI router exposing `GET /ping` -> `'pong'` and `POST /predict`."""
    router          = APIRouter()
    infer_lock      = threading.Lock()

    @router.get("/ping")
    def ping() -> str:
        return pipeline.ping() if pipeline is not None else "pong"

    @router.post("/predict")
    async def predict_endpoint(
        file: UploadFile = File(...),
        top_k: int = 3,
    ) -> Dict[str, Any]:
        if pipeline is None:
            raise HTTPException(
                    status_code = 503, 
                    detail      = "Prediction pipeline is not loaded."
                  )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(
                    status_code = 400, 
                    detail      = "Uploaded file is empty."
                  )

        # Handling to enable prediction requests to be run in separate threads #########
        # This reduces request queueing in FastAPI                                    ##
        def _run_inference() -> List[Dict[str, Any]]:                                 ##
            with infer_lock:                                                          ##
                return pipeline.predict(                                              ##
                         raw_bytes,                                                   ##
                         top_k = top_k                                                ##
                       )                                                              ##
                                                                                      ##
        try:                                                                          ##
            predictions = await asyncio.to_thread(_run_inference)                     ##
        except (FileNotFoundError, UnidentifiedImageError, ValueError) as exc:        ##
            raise HTTPException(                                                      ##
                status_code = 400,                                                    ##
                detail      = f"Unable to process image: {exc}",                      ##
            ) from exc                                                                ##
        ################################################################################
        ##       try:
        ##   predictions = pipeline.predict(
        ##                   raw_bytes, 
        ##                   top_k = top_k
        ##                 )
        ##except Exception as exc:
        ##   raise HTTPException(
        ##           status_code = 400, 
        ##           detail      = f"Unable to process image: {exc}"
        ##         ) from exc
        ### Code from course ###########################################################
        return {
            "filename":   file.filename,
            "arch":       pipeline.arch,
            "prediction": predictions[0],
        }

    return router


def create_app(checkpoint_path: Optional[Union[str, Path]] = None) -> FastAPI:
    """Create a FastAPI app, optionally preloading a checkpoint from path or env."""
    app                 = FastAPI(title="Tomato Disease Classifier")
    loaded_pipeline: Optional[TomatoPredictionPipeline] = None

    if checkpoint_path is not None:
        loaded_pipeline = TomatoPredictionPipeline.from_checkpoint(checkpoint_path)

    app.include_router(create_router(loaded_pipeline))
    return app


def _parse_args() -> argparse.Namespace:
    parser          = argparse.ArgumentParser(description="Run tomato disease inference from a checkpoint.")
    parser.add_argument("--checkpoint", type = Path, required = True, help = "Path to .pth checkpoint.")
    parser.add_argument("--image",      type = Path, required = True, help = "Path to input leaf image.")
    parser.add_argument("--top-k",      type = int,  default  = 3,    help = "Number of top classes to return.")
    parser.add_argument("--device",     type = str,  default  = None, help = "Override device (cpu or cuda).")
    return parser.parse_args()


if __name__ == "__main__":
    args            = _parse_args()
    pipe            = TomatoPredictionPipeline.from_checkpoint(
                        args.checkpoint, 
                        device = args.device
                      )
    output          = pipe.predict(
                        args.image, 
                        top_k = args.top_k
                      )
    print(json.dumps(
      output, 
      indent = 2
    )
)