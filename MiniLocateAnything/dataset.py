import os
import json

import torch

from torch.utils.data import Dataset

from PIL import Image

from datasets import load_dataset

from transformers import (
    AutoProcessor,
    AutoTokenizer,
)

from MiniLocateAnything.config import Config


class RefCOCODataset(Dataset):

    def __init__(
    self,
    processor,
    tokenizer,
    split="train"
):

        self.cfg = Config()

        # ---------------------------------------------------------
        # Load RefCOCO
        # ---------------------------------------------------------

        self.dataset = load_dataset(
            "jxu124/refcoco"
        )[split]

        # ---------------------------------------------------------
        # Vision Processor
        # ---------------------------------------------------------

        self.processor = processor

        # ---------------------------------------------------------
        # Tokenizer
        # ---------------------------------------------------------

        self.tokenizer = tokenizer


    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, idx):

        sample = self.dataset[idx]

        # ---------------------------------------------------------
        # Real COCO filename
        # ---------------------------------------------------------

        image_info = json.loads(
            sample["raw_image_info"]
        )

        image_name = image_info["file_name"]

        image_path = os.path.join(
            self.cfg.COCO_ROOT,
            image_name
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        width, height = image.size

        # ---------------------------------------------------------
        # Vision
        # ---------------------------------------------------------

        pixel_values = self.processor(

            images=image,

            return_tensors="pt"

        )["pixel_values"].squeeze(0)

        # ---------------------------------------------------------
        # Caption
        # ---------------------------------------------------------

        text = sample["captions"][0].strip()

        text = text + " " + self.cfg.LOC_TOKEN

        encoding = self.tokenizer(

            text,

            padding="max_length",

            truncation=True,

            max_length=self.cfg.MAX_TEXT_LENGTH,

            return_tensors="pt"

        )

        input_ids = encoding["input_ids"].squeeze(0)

        attention_mask = encoding["attention_mask"].squeeze(0)

        # ---------------------------------------------------------
        # Bounding Box
        # ---------------------------------------------------------

        x1, y1, x2, y2 = sample["bbox"]

        bbox = torch.tensor(

            [

                x1 / width,
                y1 / height,
                x2 / width,
                y2 / height

            ],

            dtype=torch.float32

        )

        return {

            "pixel_values": pixel_values,

            "input_ids": input_ids,

            "attention_mask": attention_mask,

            "bbox": bbox

        }

   