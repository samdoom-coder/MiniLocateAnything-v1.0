import torch
from dataclasses import dataclass


@dataclass
class Config:

    # -------------------------------------------------
    # Models
    # -------------------------------------------------

    VISION_MODEL = "google/siglip-base-patch16-224"
    LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

    # -------------------------------------------------
    # Special Tokens
    # -------------------------------------------------

    LOC_TOKEN = "<loc>"

    # -------------------------------------------------
    # Dataset
    # -------------------------------------------------

    COCO_ROOT = "/kaggle/input/datasets/davidebelgenio/coco-train2014-plus-annotations/train2014/train2014"

    MAX_TEXT_LENGTH = 32

    # -------------------------------------------------
    # Training
    # -------------------------------------------------

    BATCH_SIZE = 4
    NUM_EPOCHS = 2

    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.01

    NUM_WORKERS = 4

    MAX_GRAD_NORM = 1.0

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------
    # Model Dimensions
    # ------------------------------------------------

    VISION_DIM = 768
    LLM_DIM = 896  
    PROJECTOR_HIDDEN = 1024

    # -------------------------------------------------
    # Checkpoints
    # -------------------------------------------------

    CHECKPOINT_DIR = "checkpoints"
    

    # -------------------------------------------------
    # Image
    # -------------------------------------------------

    IMAGE_SIZE = 224