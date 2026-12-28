from contextlib import nullcontext  # Fallback no-op context manager when no kernel heartbeat exists.
import copy  # Deep-copies histories and state dicts so later runs cannot mutate earlier ones.
from dataclasses import dataclass  # Holds sweep hyperparameters in one immutable record.
from datetime import datetime  # Generates timestamps for saved checkpoints and CSV sweeps.
from pathlib import Path  # Normalizes string or Path directory variables safely.
import random  # Seeds Python's standard-library RNG.
from typing import Any, Callable, Dict, List, Optional, Tuple  # Type hints for clarity and tooling.

import numpy as np  # Seeds NumPy's RNG.
import pandas as pd  # Builds and exports the epoch-sweep summary table.
import torch  # Core PyTorch tensors, autograd, and serialization.
import torch.nn as nn  # Neural network layers and loss functions.
from torch.utils.data import DataLoader  # Expected type for training/validation loaders.
from torchvision import models  # Pretrained backbones and weight enums.

# Define the tomato disease label map before computing NUM_CLASSES so NameError cannot happen.
CLASSES: Dict[int, Dict[str, str]] = {
    0: {"disease_name": "Tomato__Bacterial_spot", "short_code": "TMBS"},
    1: {"disease_name": "Tomato_Early_blight", "short_code": "TEB"},
    2: {"disease_name": "Tomato__Late_blight", "short_code": "TLB"},
    3: {"disease_name": "Tomato__Leaf_Mold", "short_code": "TLM"},
    4: {"disease_name": "Tomato__Septoria_leaf_spot", "short_code": "TSLS"},
    5: {
        "disease_name": "Tomato__Spider_mites Two-spotted_spider_mite",
        "short_code": "TSM",
    },
    6: {"disease_name": "Tomato__Target_Spot", "short_code": "TTS"},
    7: {
        "disease_name": "Tomato__Tomato_Yellow_Leaf_Curl_Virus",
        "short_code": "TYLCV",
    },
    8: {"disease_name": "Tomato__Tomato_mosaic_virus", "short_code": "TMV"},
    9: {"disease_name": "Tomato___healthy", "short_code": "TH"},
}
NUM_CLASSES: int = len(CLASSES)
num_classes: int = NUM_CLASSES  # Lowercase alias kept for any notebook cells that read it.


# Create data loaders 
from pathlib import Path
from torch.utils.data import DataLoader

# Define directory paths 
PROJECT_PATH = Path(r"C:/Users/duffl/anaconda3/_CT161_GitHub_Repos/ml-zoomcamp-homework/11_capstone_3")

DEV_PATH        = PROJECT_PATH / "development"
DATA_PATH       = PROJECT_PATH / "data" / "tomato_yolo_dataset"
SERVICE_PATH    = PROJECT_PATH / "service"
CHECKPOINT_PATH = DEV_PATH / "checkpoints"

 # Create directory paths if they do not exist 
for path in (DEV_PATH, DATA_PATH, SERVICE_PATH, CHECKPOINT_PATH):
    Path(path.mkdir(parents=True, exist_ok=True))

batch_size      = 32
num_workers     = 0  # Use 0 for a simple, notebook-friendly setup.

# Create a PyTorch dataset class:
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

# IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class Tomato_Detection_Dataset(Dataset):
    def __init__(self, data_dir, split="train", transform=None):
        # Store the dataset root, such as:
        # DATA_PATH / "train" / "images"
        self.root = Path(data_dir) / split
        self.image_root = self.root / "images"
        self.transform = transform
    
        # Map each class folder name to its numeric class ID.
        # Example: "Tomato__Bacterial_spot" -> 0
        self.class_to_id = {
            info["disease_name"]: class_id
            for class_id, info in CLASSES.items()
        }
    
        # Each entry will be:
        # (path to image, numeric class ID)
        self.samples = []
    
        # Stop early with a clear message if the expected split folder is missing.
        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"Images directory not found: {self.image_root}"
            )
    
        # Look through each class folder inside this split's images directory.
        for image_class_dir in sorted(self.image_root.iterdir()):
            # Ignore files directly inside "images"; only class folders are expected.
            if not image_class_dir.is_dir():
                continue
    
            # Use the folder name to find the corresponding numeric class ID.
            class_name = image_class_dir.name
            if class_name not in self.class_to_id:
                print(f"Skipping unknown class folder: {class_name}")
                continue
    
            class_id = self.class_to_id[class_name]
    
            # Add supported image files from this class folder to the sample list.
            for image_path in sorted(image_class_dir.iterdir()):
                if (
                    image_path.is_file()
                    and image_path.suffix.lower() in IMAGE_EXTENSIONS
                ):
                    self.samples.append((image_path, class_id))
    
        # Report how many images were found for this split.
        print(f"Found {len(self.samples)} images in {self.image_root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, class_id = self.samples[index]
        # image_path, _label_path = self.samples[index]
    
        image     = Image.open(image_path).convert("RGB")
    
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = pil_to_tensor(image).float() / 255.0
    
        class_name = image_path.parent.name
        class_id = self.class_to_id[class_name]
    
        return image, torch.tensor(class_id, dtype=torch.long)


print("Dataset class defined")

# Create one dataset for each split.
train_dataset   = Tomato_Detection_Dataset(
                  data_dir    = Path(DATA_PATH),
                  split       = "train",
                  transform   = train_transforms,
                )

val_dataset   = Tomato_Detection_Dataset(
                  data_dir    = Path(DATA_PATH),
                  split       = "val",
                  transform   = val_transforms,
                )

test_dataset  = Tomato_Detection_Dataset(
                  data_dir    = Path(DATA_PATH),
                  split       = "test",
                  transform   = val_transforms,
                )

# Shuffle training samples; keep validation and test order fixed.
train_loader  = DataLoader(
                  train_dataset,
                  batch_size  = batch_size,
                  shuffle     = True,
                  num_workers = num_workers,
                )

val_loader    = DataLoader(
                  val_dataset,
                  batch_size  = batch_size,
                  shuffle     = False,
                  num_workers = num_workers,
                )

test_loader   = DataLoader(
                  test_dataset,
                  batch_size  = batch_size,
                  shuffle     = False,
                  num_workers = num_workers,
                )

print(
    f"Data loaders created: "
    f"{len(train_dataset)} train, "
    f"{len(val_dataset)} validation, "
    f"{len(test_dataset)} test images"
)

@dataclass(frozen=True)
class SweepConfig:
    """Immutable configuration for an epoch-budget linear-probe sweep."""

    epoch_sizes: Tuple[int, ...] = (5, 10, 15, 20)  # Candidate epoch budgets to compare.
    learning_rate: float = 1e-3  # Locked AdamW learning rate from prior tuning.
    weight_decay: float = 1e-4  # Locked AdamW weight decay (fixed from 1c-4 typo).
    seed: int = 42  # Base RNG seed for apples-to-apples runs.
    arch: str = "mobilenet_v3_small"  # Supported: mobilenet_v3_small, mobilenet_v3_large, resnet18.
    image_size: int = 256  # Expected input resolution configured in upstream transforms.
    num_classes: int = NUM_CLASSES  # Output logit count for the classifier head.


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs across CPU and CUDA devices."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Trade a bit of throughput for deterministic cuDNN convolution selection.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_backbone_and_head(
    arch: str,
    num_classes: int,
    device: torch.device,
) -> Tuple[nn.Module, List[nn.Parameter]]:
    """Load a frozen pretrained backbone and replace only the final classification layer."""
    arch_key = arch.lower().replace("-", "_")  # Normalize hyphenated architecture names.

    if arch_key == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False  # Freeze feature extractor for linear-probe tuning.
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)  # Swap final linear head.
        trainable_params = list(model.classifier[-1].parameters())
    elif arch_key == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        trainable_params = list(model.classifier[-1].parameters())
    elif arch_key == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)  # Swap ResNet's FC layer.
        trainable_params = list(model.fc.parameters())
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}")

    return model.to(device), trainable_params


def make_model(
    learning_rate: float,
    weight_decay: float,
    arch: str = "mobilenet_v3_small",
    num_classes: int = NUM_CLASSES,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, nn.Module, torch.optim.Optimizer]:
    """Instantiate the model, loss function, and AdamW optimizer for the trainable head."""
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, trainable_params = build_backbone_and_head(
        arch=arch,
        num_classes=num_classes,
        device=target_device,
    )
    criterion = nn.CrossEntropyLoss()  # Expects raw logits and integer class labels.
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    return model, criterion, optimizer


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    """Run one training epoch (if optimizer is provided) or one validation epoch."""
    is_train = optimizer is not None
    model.train(mode=is_train)  # Enable dropout/BatchNorm updates only during training.

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    grad_context = torch.enable_grad() if is_train else torch.inference_mode()
    with grad_context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)  # Stage batch onto target device.
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)  # Clear gradients with minimal overhead.

            outputs = model(images)  # Forward pass -> raw class logits.
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()  # Backpropagate only through unfrozen head parameters.
                optimizer.step()  # Apply AdamW update.

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size  # Weight by batch size for exact mean.
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0  # Guard against empty loaders.
    return total_loss / total_samples, total_correct / total_samples


def save_checkpoint(
    checkpoint_dir: Path,
    config: SweepConfig,
    max_epochs: int,
    best_epoch: int,
    best_val_loss: float,
    best_val_acc: float,
    state_dict: Dict[str, torch.Tensor],
) -> str:
    """Save the best-validation state dict and metadata to disk."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = (
        f"tomato__{config.arch}__epochs_{max_epochs:02d}"
        f"_best_ep{best_epoch:02d}__{timestamp}.pth"
    )
    payload = {
        "architecture": config.arch,
        "epochs_budget": max_epochs,
        "best_epoch": best_epoch,
        "model_state_dict": state_dict,
        "hyperparameters": {
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "seed": config.seed,
            "num_classes": config.num_classes,
            "image_size": config.image_size,
        },
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
    }
    torch.save(payload, checkpoint_dir / filename)
    return filename


def train_single_budget(
    max_epochs: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: SweepConfig,
    device: torch.device,
    checkpoint_dir: Optional[Path] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, Any]]:
    """Train a fresh model for `max_epochs`, track best val loss, and return metrics."""
    set_seed(config.seed)  # Reset RNG state per budget so runs start identically.

    # Explicit keyword arguments matching make_model's signature (avoids SyntaxError/mismatch).
    model, criterion, optimizer = make_model(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        arch=config.arch,
        num_classes=config.num_classes,
        device=device,
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_acc = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Keep the lowest finite validation-loss weights; fall back to epoch 1 if all are NaN.
        is_finite = np.isfinite(val_loss)
        if (is_finite and val_loss < best_val_loss) or best_state_dict is None:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

    checkpoint_name: Optional[str] = None
    if checkpoint_dir is not None and best_state_dict is not None:
        checkpoint_name = save_checkpoint(
            checkpoint_dir=checkpoint_dir,
            config=config,
            max_epochs=max_epochs,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            best_val_acc=best_val_acc,
            state_dict=best_state_dict,
        )

    summary = {
        "epochs": max_epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "final_val_loss": history["val_loss"][-1] if history["val_loss"] else float("nan"),
        "final_val_acc": history["val_acc"][-1] if history["val_acc"] else float("nan"),
        "checkpoint": checkpoint_name,
    }
    return history, summary


def run_epoch_sweep(
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: SweepConfig,
    device: torch.device,
    checkpoint_dir: Optional[Path] = None,
    dev_dir: Optional[Path] = None,
    heartbeat_factory: Optional[Callable[[], Any]] = None,
) -> Tuple[Dict[int, Dict[str, List[float]]], pd.DataFrame]:
    """Run all epoch budgets in `config.epoch_sizes`, rank by val loss, and save CSV."""
    epoch_scores: Dict[int, Dict[str, List[float]]] = {}
    sweep_rows: List[Dict[str, Any]] = []
    heartbeat_ctx = heartbeat_factory() if heartbeat_factory is not None else nullcontext()

    with heartbeat_ctx:
        for max_epochs in config.epoch_sizes:
            print(f"Sweeping epochs={max_epochs}")
            history, summary   = train_single_budget(
                 max_epochs    = max_epochs,
                train_loader   =train_loader,
                val_loader=val_loader,
                config         = config,
                device         = device,
                checkpoint_dir = checkpoint_dir,
            )
            epoch_scores[max_epochs] = history
            sweep_rows.append(summary)
            print(
                f"epochs={max_epochs:<2} | best_ep={summary['best_epoch']:<2} | "
                f"best_val_loss={summary['best_val_loss']:.4f} | "
                f"best_val_acc={summary['best_val_acc']:.4f}"
            )

    df_sweep = pd.DataFrame(sweep_rows).sort_values("best_val_loss").reset_index(drop=True)

    if dev_dir is not None:
        dev_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        csv_path = dev_dir / f"tomato__{config.arch}__epoch_sweep__{timestamp}.csv"
        df_sweep.to_csv(csv_path, index=False)

    return epoch_scores, df_sweep


def _resolve_optional_path(var_name: str) -> Optional[Path]:
    """Convert an optional module/notebook path global (str or Path) to Path."""
    raw = globals().get(var_name)
    return Path(raw) if raw is not None else None


def main() -> None:
    """Entry point for running the sweep inside a notebook or script with loaders in scope."""
    scope = globals()
    if "train_loader" not in scope or "val_loader" not in scope:
        raise RuntimeError(
            "Expected `train_loader` and `val_loader` to be defined before running train.py."
        )

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = SweepConfig()

    heartbeat_fn = scope.get("kernel_heartbeat")
    heartbeat_factory = (lambda: heartbeat_fn(interval=30)) if callable(heartbeat_fn) else None

    epoch_scores, df_epoch_sweep = run_epoch_sweep(
        train_loader=scope["train_loader"],
        val_loader=scope["val_loader"],
        config=config,
        device=target_device,
        checkpoint_dir=_resolve_optional_path("CHECKPOINT_PATH"),
        dev_dir=_resolve_optional_path("DEV_PATH"),
        heartbeat_factory=heartbeat_factory,
    )

    # Expose sweep outputs at module scope for downstream notebook cells.
    scope["device"] = target_device
    scope["epoch_scores"] = epoch_scores
    scope["df_epoch_sweep"] = df_epoch_sweep

    display_fn = scope.get("display")
    if callable(display_fn):
        display_fn(df_epoch_sweep)
    else:
        print(df_epoch_sweep.to_string(index=False))


if __name__ == "__main__":
    main()
