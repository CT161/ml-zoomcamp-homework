# --------------------------------------------------------------------------------
# PROJECT:   Tomato Disease Identification from Image 
# FILE:      predict_pipeline.py
# FILE PATH: ./service/predict_pipeline.py
# --------------------------------------------------------------------------------

# Standard library - typing
from __future__     import annotations # Defer annotation evaluation so forward references work cleanly
from   typing       import (           # Type hints for clarity and tooling
                      Any,             #   Disables dtype checking
                      Dict,            #   Allows dtype enforcement in dictionary key/value pairs
                      List,            #   Allows dtype enforcement in lists
                      Optional,        #   Supports selective dtype enforcement
                      Tuple,           #   Allows dtype enforcement for elements inside of a tuple
                      Union,           #   Allows a variable to store more than one dtype
                    ) 

# Standard library - other
import argparse                        # Parses command-line flags when invoking this module as a script
from   dataclasses  import dataclass   # Bundles the model, transform, labels, and device into one record
from   io           import BytesIO     # Wraps in-memory image bytes as a file-like stream for Pillow
from   pathlib      import Path        # Cross-platform filesystem path handling

# Third-party packages
import numpy        as np              # Probability array sorting and empty-batch allocation
from   PIL          import Image       # Opens and converts image files/streams
import torch                           # Core PyTorch tensors, device placement, and checkpoint deserialization
import torch.nn     as nn              # Neural network layers and head replacement.
from   torchvision  import models      # Pretrained backbones and default weight enums.

# Hardcoded path to the single `.pth` checkpoint this inference module is locked to.
BEST_CHECKPOINT: Path = Path(
                          r"../development/checkpoints/"
                          r"tomato__mobilenet_v3_small__best_ep07__2026-12-26_17-40-07.pth"
                        )

# Canonical 10-class tomato disease mapping matching the label order used during training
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
DEFAULT_CLASS_NAMES: List[str] = [CLASSES[i]["disease_name"] for i in range(len(CLASSES))]  # Ordered fallback labels.

ImageInput        =  Union[str, Path, bytes, Image.Image]            # Accepted image representations for prediction calls.


def _resolve_arch_weights(arch: str) -> Tuple[str, Any]:
    """Normalize an architecture name and return its matching torchvision DEFAULT weights enum."""
    arch_key      =  arch.lower().replace("-", "_")                  # Standardize hyphenated names like `mobilenet-v3-small`.
    if arch_key   == "mobilenet_v3_small":
        return arch_key, models.MobileNet_V3_Small_Weights.DEFAULT
    if arch_key   == "mobilenet_v3_large":
        return arch_key, models.MobileNet_V3_Large_Weights.DEFAULT
    if arch_key   == "resnet18":
        return arch_key, models.ResNet18_Weights.DEFAULT
    raise ValueError(f"Unsupported architecture: {arch!r}")          # Reject unknown backbones early.


def _build_inference_model(arch: str, num_classes: int) -> nn.Module:
    """Instantiate the backbone with a swapped classification head (`weights=None` avoids downloads)."""
    arch_key, _   =   _resolve_arch_weights(arch)                    # Validate architecture and normalize its key.

    if arch_key   == "mobilenet_v3_small":
        model     =   models.mobilenet_v3_small(weights = None)      # Build architecture; checkpoint supplies weights.
        model.classifier[-1] = nn.Linear(
                                 model.classifier[-1].in_features, 
                                 num_classes
                               )                                     # Match class count.
    elif arch_key == "mobilenet_v3_large":
        model     =   models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch_key == "resnet18":
        model     =   models.resnet18(weights=None)
        model.fc  =   nn.Linear(
                        model.fc.in_features, 
                        num_classes
                      )                                              # Swap ResNet's final FC layer.
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}")

    return model


@dataclass
class TomatoPredictionPipeline:
    """Scikit-learn-style inference pipeline bound to the hardcoded BEST_CHECKPOINT."""

    model:           nn.Module                             # Loaded PyTorch model set to evaluation mode.
    preprocess:      Any                                   # Backbone-aligned preprocessing transform (resize, crop, normalize).
    class_names:     List[str]                             # Ordered class labels indexed by output logit position.
    arch:            str                                   # Normalized backbone identifier.
    device:          torch.device                          # Target execution device (CPU or CUDA).
    checkpoint_path: Path = BEST_CHECKPOINT                # Default to the hardcoded checkpoint path.

    @classmethod
    def from_best_checkpoint(
        cls,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "TomatoPredictionPipeline":
        """Load `BEST_CHECKPOINT` into a ready-to-call inference pipeline."""
        ckpt_path         =  Path(BEST_CHECKPOINT)         # Ensure Path handling even if edited as a string.
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"BEST_CHECKPOINT not found: {ckpt_path}")  # Fail fast if missing.

        # Use caller-requested device if supplied; otherwise pick CUDA when available.
        target_device     =  (
                               torch.device(device)
                               if device is not None
                               else torch.device("cuda" if torch.cuda.is_available() else "cpu")
                             )

        payload           =  torch.load(
                               ckpt_path, 
                               map_location = "cpu", 
                               weights_only = False
                             )                             # Load dict to CPU first.
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError(f"Invalid checkpoint format in {ckpt_path}")

        arch              =  str(payload.get("model") or payload.get("architecture") or "mobilenet_v3_small")
        arch_key, weights =  _resolve_arch_weights(arch)   # Resolve matching preprocessing transforms.

        saved_classes     =  payload.get("class_names")    # Reuse label order embedded at training time.
        class_names       =  (
                               list(saved_classes)
                               if isinstance(saved_classes, (list, tuple)) and len(saved_classes) > 0
                               else list(DEFAULT_CLASS_NAMES)
                             )

        model = _build_inference_model(arch=arch_key, num_classes=len(class_names))
        model.load_state_dict(payload["model_state_dict"]) # Restore trained weights into the head/backbone.
        model.to(target_device)                            # Move model parameters/buffers to execution device.
        model.eval()                                       # Disable dropout and use running BatchNorm statistics.

        return cls(
            model           = model,
            preprocess      = weights.transforms(),
            class_names     = class_names,
            arch            = arch_key,
            device          = target_device,
            checkpoint_path = ckpt_path,
        )

    @staticmethod
    def _to_pil_rgb(source: ImageInput) -> Image.Image:
        """Normalize a file path, raw bytes, or PIL Image into a 3-channel RGB image."""
        if isinstance(source, Image.Image):
            return source.convert("RGB")                   # Convert in-memory PIL image to RGB.
        if isinstance(source, bytes):
            with Image.open(BytesIO(source)) as img:
                return img.convert("RGB")                  # Decode uploaded bytes (e.g., from an HTTP request).
        path        = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as img:
            return img.convert("RGB")                      # Read image from disk and force 3 channels.

    def predict_proba(self, images: List[ImageInput]) -> np.ndarray:
        """Return an `(N, C)` NumPy array of class probabilities—mirrors `predict_proba(X)`."""
        if not images:
            return np.empty(
                     (0, len(self.class_names)), 
                       dtype = np.float32
                     )  # Empty-input guard.

        # Preprocess each image with the backbone's transform, stack into a batch, and move to device.
        batch       = torch.stack(
                        [self.preprocess(self._to_pil_rgb(img)
                      ) for img in images]).to(
                         self.device
                      )
        with torch.inference_mode():                       # Disable autograd tracking for faster, lower-memory inference.
            logits  = self.model(batch)                    # Compute raw unnormalized class scores.
            probs   = torch.softmax(
                        logits, 
                        dim  = 1
                      )                                    # Convert logits to per-sample probability distributions.
        return probs.cpu().numpy()                         # Transfer probabilities back to CPU as NumPy floats.

    def predict(
        self,
        images: Union[ImageInput, List[ImageInput]],
        top_k:  int = 3,
    ) -> List[Dict[str, Any]]:
        """Predict disease labels and probabilities for one image or a batch."""
        items               = [images] if not isinstance(images, list) else images  # Normalize single input to list.
        probs               = self.predict_proba(items)    # Run batched probability inference.

        results: List[Dict[str, Any]] = []
        for row in probs:
            ranked_idx      = np.argsort(row)[::-1][: max(1, top_k)]  # Indices sorted highest-to-lowest prob.
            top_predictions = [
                {
                    "class_id":     int(idx),
                    "disease_name": self.class_names[int(idx)],
                    "probability":  float(row[int(idx)]),
                }
                for idx in ranked_idx
            ]
            best            = top_predictions[0]           # Top-1 prediction serves as the primary summary fields.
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
    device: Optional[Union[str, torch.device]] = None,
) -> TomatoPredictionPipeline:
    """Factory helper analogous to `sklearn.pipeline.make_pipeline`."""
    return TomatoPredictionPipeline.from_best_checkpoint(device=device)  # Build from BEST_CHECKPOINT.


if __name__ == "__main__":
    parser     = argparse.ArgumentParser(
                   description = "Run tomato disease prediction pipeline."
                 )
    parser.add_argument(
      "--image", 
      type     = Path, 
      required = True, 
      help     = "Path to leaf image."
    )
    parser.add_argument(
      "--top-k", 
      type     = int, 
      default  = 3, 
      help     = "Number of top classes to return."
    )
    args       = parser.parse_args()                       # Parse CLI arguments.

    pipeline   = make_prediction_pipeline()                # Instantiate the pipeline once from BEST_CHECKPOINT.
    print(
      pipeline.predict(
        args.image, 
        top_k  = args.top_k
      )[0]
    )                                                      # Print the top prediction dictionary.

