from   contextlib                        import contextmanager       # Context manager wrapper for the heartbeat monitor 
from   dataclasses                       import (                    # Typed, serializable hyperparameter record 
                                           asdict, 
                                           dataclass
                                         ) 
from   datetime                          import datetime             # Timestamp formatting for filenames and logs 
import json                                                          # JSON export for run summaries 
import os                                                            # Environment variable lookup for portable paths 
from   pathlib                           import Path                 # Cross-platform filesystem paths 
import random                                                        # Python stdlib random number generator seeding 
import threading                                                     # Background daemon thread for heartbeat checks 
import time                                                          # Monotonic wall-clock timing 
from   typing                            import (                    # Static type annotations 
                                           Any,                      #  Disables dtype checking 
                                           Dict,                     #  Allows dtype enforcement in dictionary key/value pairs 
                                           List,                     #  Allows dtype enforcement in lists 
                                           Optional,                 #  Supports selective dtype enforcement 
                                           Tuple,                    #  Allows dtype enforcement for elements inside of a tuple 
                                         )
import matplotlib.pyplot                 as     plt                  # Loss/accuracy curve plotting
import numpy                             as     np                   # NumPy random number generator  seeding and finiteness checks
import pandas                            as     pd                   # Tabular epoch history export and loading
from   PIL                               import Image                # Image file decoding
import torch                                                         # Core PyTorch tensors, autograd, and serialization
import torch.nn                          as     nn                   # Neural network layers and loss functions
from   torch.utils.data                  import (                    # Batching and custom dataset base class
                                           DataLoader, 
                                           Dataset
                                         )
from   torchvision                       import models               # Pretrained backbones and weight enums
from   torchvision.transforms.functional import pil_to_tensor        # Fallback PIL-to-tensor conversion
import torchvision.transforms.v2         as     v2                   # Modern torchvision v2 transforms


# ---------------------------------------------------------------------------
# 1. Configuration & Label Definitions
# ---------------------------------------------------------------------------
ARCH_NAME:        str   = "mobilenet_v3_small"  # Default backbone: mobilenet_v3_small, mobilenet_v3_large, resnet18
NUM_EPOCHS:       int   = 10                    # Default number of training/validation passes
BEST_LR:          float = 0.001                 # Default AdamW learning rate for linear probing
WEIGHT_DECAY:     float = 0.05                  # Default AdamW weight decay
BATCH_SIZE:       int   = 32                    # Mini-batch size shared across splits
NUM_WORKERS:      int   = 0                     # Keep at 0 on Windows/Jupyter to avoid multiprocessing issues
SEED:             int   = 42                    # Base RNG seed for reproducibility
IMAGE_EXTENSIONS        = {".jpg", ".jpeg", ".png", ".bmp", ".webp"} # Supported image suffixes
DEFAULT_PROJECT_PATH    = Path(
                            r"C:/Users/duffl/anaconda3/_CT161_GitHub_Repos/ml-zoomcamp-homework/11_capstone_3"
                          )                                               # Fallback Windows project root if env var is unset.

# Numeric class ID -> dataset folder name and compact reporting code.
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
NUM_CLASSES: int       = len(CLASSES)                                              # Total target classes.
CLASS_NAMES: List[str] = [CLASSES[i]["disease_name"] for i in range(NUM_CLASSES)]  # Ordered class labels.

# Schema for the exported per-epoch CSV training log.
HISTORY_COLUMNS: List[str] =  [
                                "model_name_col",
                                "epoch_col",
                                "train_loss_col",
                                "val_loss_col",
                                "train_acc_col",
                                "val_acc_col",
                                "epoch_time_start_col",
                                "epoch_time_end_col",
                              ]


@dataclass(frozen = True)
class RunConfig:
    """Immutable hyperparameter and training configuration for a single run."""

    arch:            str   = ARCH_NAME     # Backbone architecture identifier.
    num_epochs:      int   = NUM_EPOCHS    # Number of epochs to train.
    learning_rate:   float = BEST_LR       # Optimizer learning rate.
    weight_decay:    float = WEIGHT_DECAY  # Optimizer weight decay.
    batch_size:      int   = BATCH_SIZE    # DataLoader batch size.
    num_workers:     int   = NUM_WORKERS   # DataLoader worker count.
    seed:            int   = SEED          # Base RNG seed.
    frozen_backbone: bool  = True          # True for linear probing; False when fine-tuning backbone.


# ---------------------------------------------------------------------------
# 2. Paths, Seeding & Heartbeat Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for repeatable runs."""
    random.seed(seed)                               # Seed stdlib random.
    np.random.seed(seed)                            # Seed NumPy RNG.
    torch.manual_seed(seed)                         # Seed PyTorch CPU RNG.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)            # Seed all CUDA devices.
        torch.backends.cudnn.deterministic = True   # Favor deterministic cuDNN kernels.
        torch.backends.cudnn.benchmark     = False  # Avoid autotuner non-determinism.


@contextmanager
def kernel_heartbeat(interval: float = 30.0):
    """Periodically print elapsed time so long epochs or plots clearly show activity."""
    stop_event = threading.Event()                  # Event used to stop the daemon reporter.
    start_time = time.monotonic()                   # Monotonic clock immune to wall-clock adjustments.

    def report() -> None:
        while not stop_event.wait(interval):        # Sleep until interval or shutdown signal.
            elapsed = time.monotonic() - start_time
            print(f"Kernel is working... {elapsed:.0f} seconds elapsed", flush=True)

    thread = threading.Thread(target=report, daemon=True)  # Daemon avoids blocking exit.
    thread.start()
    try:
        yield                                       # Execute wrapped training or plotting block.
    finally:
        stop_event.set()                            # Tell background thread to stop.
        thread.join(timeout = 2.0)                  # Give thread 2 seconds to finish cleanly.
        elapsed = time.monotonic() - start_time
        print(f"Cell finished after {elapsed:.1f} seconds.", flush = True)


# ---------------------------------------------------------------------------
# 3. Dataset, Architecture Specs & DataLoaders
# ---------------------------------------------------------------------------
class TomatoDetectionDataset(Dataset):
    """Loads classification crops from <data_dir>/<split>/images/<class_name>/<file>."""

    def __init__(self, data_dir: Path, split: str = "train", transform = None):
        self.image_root  = Path(data_dir) / split / "images"    # Split-specific image directory.
        self.transform   = transform                            # Optional torchvision transform pipeline.
        self.class_to_id = {
            info["disease_name"]: class_id for class_id, info in CLASSES.items()
        }                                                       # Map folder name -> integer label.
        self.samples: List[Tuple[Path, int]] = []               # Indexed (file_path, class_id) pairs.

        if not self.image_root.is_dir():
            raise FileNotFoundError(f"Images directory not found: {self.image_root}")

        for class_dir in sorted(self.image_root.iterdir()):
            if not class_dir.is_dir():
                continue                                        # Skip non-directory entries at split root.

            class_name = class_dir.name
            if class_name not in self.class_to_id:
                print(f"Skipping unknown class folder: {class_name}")
                continue                                        # Ignore folders outside CLASSES.

            class_id   = self.class_to_id[class_name]
            for image_path in sorted(class_dir.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((image_path, class_id)) # Record valid image sample.

        print(f"Found {len(self.samples)} images in {self.image_root}")

    def __len__(self) -> int:
        return len(self.samples)                                # Total indexed images.

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path, class_id = self.samples[index]              # Fetch path and label.
        with Image.open(image_path) as img:
            image = img.convert("RGB")                          # Normalize color channels to RGB.

        if self.transform is not None:
            image = self.transform(image)                       # Apply augmentations/normalization.
        else:
            image = pil_to_tensor(image).float() / 255.0        # Fallback float tensor in [0, 1].

        return image, torch.tensor(class_id, dtype=torch.long)


def get_arch_spec(arch: str):
    """Return normalized key, pretrained weights enum, and default preprocessing transform."""
    arch_key = arch.lower().replace("-", "_")                   # Normalize hyphenated architecture names.

    if arch_key   == "mobilenet_v3_small":
        weights   =  models.MobileNet_V3_Small_Weights.DEFAULT
    elif arch_key == "mobilenet_v3_large":
        weights   =  models.MobileNet_V3_Large_Weights.DEFAULT
    elif arch_key == "resnet18":
        weights   =  models.ResNet18_Weights.DEFAULT
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}")

    return arch_key, weights, weights.transforms()


def build_dataloaders(
    data_path:   Path,
    arch:        str            = ARCH_NAME,
    batch_size:  int            = BATCH_SIZE,
    num_workers: int            = NUM_WORKERS,
    pin_memory:  Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders aligned with `arch` weights."""
    _, _, base_preprocess = get_arch_spec(arch)                               # Official eval transform.
    image_size = getattr(base_preprocess, "crop_size", [224])[0]              # Target square resolution.
    mean       = getattr(base_preprocess, "mean",      (0.485, 0.456, 0.406)) # Normalization mean.
    std        = getattr(base_preprocess, "std",       (0.229, 0.224, 0.225)) # Normalization std.

    # Augment only the training split; keep validation and test deterministic.
    train_transforms = v2.Compose(
                         [
                           v2.Resize((image_size, image_size)),      # Resize before affine ops.
                           v2.RandomHorizontalFlip(p = 0.5),         # Augmentation: Random horizontal mirror.
                           v2.RandomVerticalFlip(  p = 0.5),         # Augmentation: Random vertical mirror.
                           v2.RandomAffine(                          # Augmentation: Mild rotation and shift.
                              degrees       = 30,                    #  Up to 30* image rotation 
                              translate     = (0.1, 0.1),
                              interpolation = v2.InterpolationMode.BILINEAR,
                              fill          = 0,
                           ),
                           v2.ToImage(),                             # Convert PIL image to v2 Image tensor.
                           v2.ToDtype(                               # Scale uint8 [0, 255] -> float32 [0.0, 1.0].
                             torch.float32, 
                             scale          = True
                           ),   
                           v2.Normalize(                             # Match backbone pretraining stats.
                             mean           = mean, 
                             std            = std
                           ),
                         ]
                       )

    train_dataset  = TomatoDetectionDataset(data_path, split = "train", transform = train_transforms)
    val_dataset    = TomatoDetectionDataset(data_path, split = "val",   transform = base_preprocess)
    test_dataset   = TomatoDetectionDataset(data_path, split = "test",  transform = base_preprocess)

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory  # Pin only for GPU transfers.

    train_loader   =  DataLoader(
                        train_dataset,
                        batch_size  = batch_size,
                        shuffle     = True,
                        num_workers = num_workers,
                        pin_memory  = use_pin_memory,
                    )
    val_loader     =  DataLoader(
                        val_dataset,
                        batch_size  = batch_size,
                        shuffle     = False,
                        num_workers = num_workers,
                        pin_memory  = use_pin_memory,
                      )
    test_loader    =  DataLoader(
                        test_dataset,
                        batch_size  = batch_size,
                        shuffle     = False,
                        num_workers = num_workers,
                        pin_memory  = use_pin_memory,
                      )

    print(
        f"Data loaders created: {len(train_dataset)} train, "
        f"{len(val_dataset)} validation, {len(test_dataset)} test images"
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# 4. Model Factory, Training, Checkpointing & Evaluation
# ---------------------------------------------------------------------------
def make_model(
    learning_rate: float = BEST_LR,
    weight_decay:  float = WEIGHT_DECAY,
    arch:          str   = ARCH_NAME,
    num_classes:   int   = NUM_CLASSES,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, nn.Module, torch.optim.Optimizer]:
    """Build a frozen pretrained backbone with a replaced classification head and AdamW."""
    target_device        = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch_key, weights, _ = get_arch_spec(arch)

    if arch_key in ("mobilenet_v3_small", "mobilenet_v3_large"):
        model = (
            models.mobilenet_v3_small(weights=weights)
            if arch_key == "mobilenet_v3_small"
            else models.mobilenet_v3_large(weights=weights)
        )
        for param in model.parameters():
            param.requires_grad = False                             # Freeze backbone weights for linear probing.
        in_features          = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)  # Swap final classifier layer.
        trainable_params     = list(model.classifier[-1].parameters())
    elif arch_key == "resnet18":
        model                = models.resnet18(weights=weights)
        for param in model.parameters():
            param.requires_grad = False                             # Freeze ResNet feature extractor.
        model.fc             = nn.Linear(                           # Swap FC head.
                                 model.fc.in_features, 
                                 num_classes
                               ) 
        trainable_params     = list(model.fc.parameters())
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}")

    model     = model.to(target_device)                             # Move model to compute device.
    criterion = nn.CrossEntropyLoss()                               # Multi-class logits loss.
    optimizer = torch.optim.AdamW(                                  # Optimize only the unfrozen head.
                    trainable_params,
                    lr           = learning_rate,
                    weight_decay = weight_decay,
                )                                                   
    return model, criterion, optimizer


def run_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    """Run one training epoch (when optimizer is given) or one evaluation pass."""
    is_train = optimizer is not None
    model.train(        # Switch Dropout/BatchNorm between train and eval modes.
      mode = is_train
    )

    running_loss = 0.0  # Cumulative sample-weighted loss.
    correct      = 0    # Cumulative exact top-1 matches.
    total        = 0    # Total samples processed.

    grad_context = torch.enable_grad() if is_train else torch.inference_mode()
    with grad_context:
        for inputs, labels in loader:
            inputs       =  inputs.to(                       # Stage batch inputs
                              device, 
                              non_blocking = True
                            )
            labels       =  labels.to(                       # Stage batch labels
                              device, 
                              non_blocking = True
                            )

            if is_train:
                optimizer.zero_grad(set_to_none = True)      # Clear previous gradients.

            outputs      =  model(inputs)                    # Forward pass -> logits.
            loss         =  criterion(outputs, labels)       # Compute batch loss.

            if is_train:
                loss.backward()                              # Backpropagate through unfrozen head.
                optimizer.step()                             # Apply parameter update.

            batch_size   =  labels.size(0)                   # Handles partial final batch.
            running_loss += loss.item() * batch_size
            correct      += (outputs.argmax(dim=1) == labels).sum().item()
            total        += batch_size

    if total == 0:
        return 0.0, 0.0                                      # Guard against empty splits.
    return running_loss / total, correct / total


def save_checkpoint(
    checkpoint_path: Path,
    arch:            str,
    epoch:           int,
    model:           nn.Module,
    optimizer:       torch.optim.Optimizer,
    config:          RunConfig,
    train_loss:      float,
    train_acc:       float,
    val_loss:        float,
    val_acc:         float,
    tag:             str = "epoch",
) -> None:
    """Persist weights, optimizer state, config, class names, and epoch metrics."""
    payload: Dict[str, Any] = {
                                "tag":                  tag,
                                "model":                arch,
                                "class_names":          CLASS_NAMES,
                                "epoch":                epoch,
                                "model_state_dict":     model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "hyperparameters":      asdict(config),
                                "train_loss":           train_loss,
                                "train_accuracy":       train_acc,
                                "val_loss":             val_loss,
                                "val_accuracy":         val_acc,
                              }
    torch.save(payload, checkpoint_path)               # Serialize checkpoint to disk.


def train_and_evaluate(
    config: Optional[RunConfig]       = None,
    paths:  Optional[Dict[str, Path]] = None,
) -> Path:
    """Train with per-epoch checkpoints, restore best val loss, test, and export logs."""
    run_config = config or RunConfig()                 # Use provided config or defaults.
    run_paths  = paths  or build_paths()               # Reuse resolved project directories.

    set_seed(run_config.seed)                          # Deterministic initialization.
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Pick GPU if available.

    train_loader, val_loader, test_loader = build_dataloaders(
                                    data_path     = run_paths["data"],
                                    arch          = run_config.arch,
                                    batch_size    = run_config.batch_size,
                                    num_workers   = run_config.num_workers,
                                  )
    model, criterion, optimizer = make_model(
                                    learning_rate = run_config.learning_rate,
                                    weight_decay  = run_config.weight_decay,
                                    arch          = run_config.arch,
                                    num_classes   = NUM_CLASSES,
                                    device        = device,
                                  )

    history_rows: List[Dict[str, Any]] = []                           # Rows for CSV export.
    best_val_loss = float("inf")                                      # Lowest finite val loss seen.
    best_epoch    = 0                                                 # Epoch with best_val_loss.
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None         # CPU copy of best weights.
    end_ts        = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")      # Fallback timestamp if 0 epochs.

    with kernel_heartbeat(interval = 30.0):                           # perform heartbeat check every 30 seconds
        for epoch_num in range(1, run_config.num_epochs + 1):
            start_ts   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") # Epoch start time.

            train_loss, train_acc = run_epoch(
                                      model, 
                                      train_loader, 
                                      criterion, 
                                      device, 
                                      optimizer
                                    )
            val_loss, val_acc     = run_epoch(
                                      model, 
                                      val_loader, 
                                      criterion, 
                                      device, 
                                      optimizer = None
                                    )

            end_ts     = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") # Epoch end time.

            epoch_ckpt = (
                            run_paths["checkpoints"]
                            / f"tomato__{run_config.arch}__epoch_{epoch_num:02d}__{end_ts}.pth"
                         )
            save_checkpoint(
                checkpoint_path = epoch_ckpt,
                arch            = run_config.arch,
                epoch           = epoch_num,
                model           = model,
                optimizer       = optimizer,
                config          = run_config,
                train_loss      = train_loss,
                train_acc       = train_acc,
                val_loss        = val_loss,
                val_acc         = val_acc,
                tag             = "epoch",
            )

            # Update best snapshot on strictly lower finite validation loss (or first epoch fallback).
            if (np.isfinite(val_loss) and val_loss < best_val_loss) or best_state_dict is None:
                best_val_loss   = val_loss
                best_epoch      = epoch_num
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            print(f"\nCheckpoint saved: {epoch_ckpt}")
            print("-" * 80)
            print(f"Epoch {epoch_num}/{run_config.num_epochs}         {end_ts}")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")

            history_rows.append({
                "model_name_col":       run_config.arch,
                "epoch_col":            epoch_num,
                "train_loss_col":       train_loss,
                "val_loss_col":         val_loss,
                "train_acc_col":        train_acc,
                "val_acc_col":          val_acc,
                "epoch_time_start_col": start_ts,
                "epoch_time_end_col":   end_ts,
            })

    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})  # Restore best weights.
        best_ckpt = (
            run_paths["checkpoints"]
            / f"tomato__{run_config.arch}__best_ep{best_epoch:02d}__{end_ts}.pth"
        )
        torch.save(
            {
                "tag":              "best",
                "model":            run_config.arch,
                "class_names":      CLASS_NAMES,
                "best_epoch":       best_epoch,
                "best_val_loss":    best_val_loss,
                "model_state_dict": best_state_dict,
                "hyperparameters":  asdict(run_config),
            },
            best_ckpt,
        )
        print(f"\nBest checkpoint saved (epoch {best_epoch}): {best_ckpt}")

    test_loss, test_acc = run_epoch(
                            model, 
                            test_loader, 
                            criterion, 
                            device, 
                            optimizer = None
                          )  # Held-out test eval.
    print(
        f"\n{run_config.arch}: Evaluation complete (best ep {best_epoch}) | "
        f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
    )

    df_history      = pd.DataFrame(                  # Enforce schema ordering
                        history_rows, 
                        columns = HISTORY_COLUMNS
                      )                  # Enforce schema ordering
    history_path    = run_paths["dev"] / f"tomato__{run_config.arch}__training_history__{end_ts}.csv"
    df_history.to_csv(
      history_path, 
      index = False
    )  # Write CSV history.
    print(f"Training history saved: {history_path}")

    summary_path    = run_paths["dev"] / f"tomato__{run_config.arch}__summary__{end_ts}.json"
    summary_payload = {
                        "architecture":    run_config.arch,
                        "best_epoch":      best_epoch,
                        "best_val_loss":   best_val_loss,
                        "test_loss":       test_loss,
                        "test_accuracy":   test_acc,
                        "hyperparameters": asdict(run_config),
                        "history_csv":     str(history_path),
                      }
    summary_path.write_text(                       # Write JSON summary
      json.dumps(
        summary_payload, 
        indent = 2
      ), 
      encoding = "utf-8"
    ) 
    print(f"Run summary saved: {summary_path}")

    return history_path


# ---------------------------------------------------------------------------
# 5. History Inspection & Plotting
# ---------------------------------------------------------------------------
def resolve_history_csv(dev_dir: Path, arch: str, history_path: Optional[Path] = None) -> Path:
    """Return an explicit history CSV path or the most recent matching CSV in `dev_dir`."""
    if history_path is not None:
        return Path(history_path)  # Use caller-provided path directly.

    history_files = sorted(dev_dir.glob(f"tomato__{arch}__training_history__*.csv"))
    if not history_files:
        raise FileNotFoundError(f"No training history CSV found in {dev_dir}")
    return history_files[-1]       # Pick latest timestamped run.


def find_best_checkpoint(
    history_path:   Path,
    arch:           str,
    checkpoint_dir: Path,
) -> Tuple[pd.DataFrame, str, Path]:
    """Select the epoch with lowest validation loss and return filtered rows + checkpoint path."""
    df_train_history =  pd.read_csv(history_path)
    df_filtered      =  (  # Filter to architecture and order epochs cleanly.
                          df_train_history[df_train_history["model_name_col"] == arch]
                          .sort_values("epoch_col")
                          .reset_index(drop = True)
                        )
    if df_filtered.empty:
        raise ValueError(f"No rows found for model_name_col == {arch!r}")

    best_row    = df_filtered.loc[df_filtered["val_loss_col"].idxmin()]  # Lowest validation loss row.
    model_name  = str(best_row["model_name_col"])
    epoch       = int(best_row["epoch_col"])
    timestamp   = str(best_row["epoch_time_end_col"])

    best_epoch_checkpoint = checkpoint_dir / f"tomato__{arch}__epoch_{epoch:02d}__{timestamp}.pth"
    print("Per-epoch best checkpoint:", best_epoch_checkpoint)
    return df_filtered, model_name, best_epoch_checkpoint


def plot_training_history(
    df_filtered:    pd.DataFrame,
    model_name:     str,
    dev_dir:        Path,
    expected_epochs: Optional[int] = None,
) -> Path:
    """Validate and save side-by-side loss and accuracy plots for a training run."""
    histories = {
        "validation loss":     df_filtered["val_loss_col"],
        "training accuracy":   df_filtered["train_acc_col"],
        "validation accuracy": df_filtered["val_acc_col"],
        "training loss":       df_filtered["train_loss_col"],
    }

    row_count   = len(df_filtered)
    if expected_epochs is not None and row_count != expected_epochs:
        raise ValueError(f"df_filtered has {row_count} rows; expected {expected_epochs} epochs.")

    epochs      = df_filtered["epoch_col"].tolist()  # Actual epoch indices from CSV.

    for name, values in histories.items():
        if len(values) != row_count:
            raise ValueError(f"{name} has {len(values)} values; expected {row_count}.")
        if values.isna().any():
            raise ValueError(f"{name} contains missing values.")

    run_ts      = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = dev_dir / f"tomato__{model_name}__metrics_{run_ts}.png"
    output_path.parent.mkdir(
      parents   = True, # Create any missing parent directories if needed 
      exist_ok  = True  # Supress warning message if directories already exist 
    )

    with kernel_heartbeat(interval = 30.0):
        fig, axes = plt.subplots(1, 2, figsize = (12, 4))  # Side-by-side loss and accuracy panels.

        axes[0].plot(epochs, histories["training loss"],   marker="o", label="Train loss")
        axes[0].plot(epochs, histories["validation loss"], marker="o", label="Validation loss")
        axes[0].set_title(f"{model_name} Loss Across Epochs")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_xticks(epochs)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, histories["training accuracy"],   marker = "o", label = "Train accuracy")
        axes[1].plot(epochs, histories["validation accuracy"], marker = "o", label = "Validation accuracy")
        axes[1].set_title(f"{model_name} Accuracy Across Epochs")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_xticks(epochs)
        axes[1].set_ylim(0, 1)  # Accuracy metrics are normalized to [0, 1].
        axes[1].legend()
        axes[1].grid(True, alpha = 0.3)

        fig.tight_layout()
        fig.savefig(
          output_path, 
          dpi         = 300, 
          bbox_inches = "tight"
        )  # Save before plt.show() clears figure.
        plt.show()
        plt.close(fig)

    print(f"Chart saved: {output_path}")
    return output_path


def main() -> None:
    """Execute training, resolve the best epoch checkpoint, and plot metrics."""
    config       =  RunConfig()
    paths        =  build_paths()
    history_path =  train_and_evaluate(
                      config = config, 
                      paths  = paths
                    )

    resolved_csv =  resolve_history_csv(
                      paths["dev"], 
                      config.arch, 
                      history_path = history_path
                    )
    df_filtered, model_name, _ =  find_best_checkpoint(
                                    history_path    = resolved_csv,
                                    arch            = config.arch,
                                    checkpoint_dir  = paths["checkpoints"],
                                  )
    plot_training_history(
        df_filtered     = df_filtered,
        model_name      = model_name,
        dev_dir         = paths["dev"],
        expected_epochs = config.num_epochs,
    )


if __name__ == "__main__":
    main()