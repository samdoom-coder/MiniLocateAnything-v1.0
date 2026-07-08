import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from huggingface_hub import hf_hub_download

from transformers import AutoTokenizer, AutoProcessor

from MiniLocateAnything.config import Config
from MiniLocateAnything.model import MiniLocateAnything

cfg = Config()

device = cfg.DEVICE

processor = AutoProcessor.from_pretrained(
    cfg.VISION_MODEL
)

tokenizer = AutoTokenizer.from_pretrained(
    cfg.LLM_MODEL
)

if cfg.LOC_TOKEN not in tokenizer.get_vocab():

    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                cfg.LOC_TOKEN
            ]
        }
    )

    model = MiniLocateAnything(
    tokenizer=tokenizer,
    processor=processor
)

checkpoint_path = hf_hub_download(
    repo_id="Brutalsky111/MiniLocateAnything-v0.1",  # Replace if your repo name is different
    filename="epoch_2.pt",
    repo_type="model"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device
)

model.load_state_dict(
    checkpoint["model"]
)

model.to(device)

model.eval()

def predict_bbox(image_path, text):

    image = Image.open(image_path).convert("RGB")

    width, height = image.size

    pixel_values = processor(
        images=image,
        return_tensors="pt"
    )["pixel_values"].to(device)

    encoding = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        max_length=cfg.MAX_TEXT_LENGTH,
        truncation=True
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():

        pred = model(
            pixel_values,
            input_ids,
            attention_mask
        )

    pred = pred.squeeze().cpu()

    x1 = pred[0].item() * width
    y1 = pred[1].item() * height
    x2 = pred[2].item() * width
    y2 = pred[3].item() * height

    return image, [x1, y1, x2, y2]

print("✅ Model Loaded")
print("This file has been edited!")