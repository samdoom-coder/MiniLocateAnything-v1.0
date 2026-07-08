import os

import torch

from torch.utils.data import DataLoader

from tqdm.auto import tqdm

from transformers import (
    AutoProcessor,
    AutoTokenizer,
)

from MiniLocateAnything.config import Config
from MiniLocateAnything.dataset import RefCOCODataset
from MiniLocateAnything.model import MiniLocateAnything
from MiniLocateAnything.losses import LocalizationLoss


cfg = Config()

os.makedirs(
    cfg.CHECKPOINT_DIR,
    exist_ok=True
)


def train_one_epoch(

    model,

    train_loader,

    criterion,

    optimizer,

    device,

    scheduler=None

):

    model.train()

    running_loss = 0.0

    progress = tqdm(

        train_loader,

        desc="Training"

    )

    for batch in progress:

        pixel_values = batch["pixel_values"].to(device)

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        bbox = batch["bbox"].to(device)

        optimizer.zero_grad()

        pred_bbox = model(

            pixel_values,

            input_ids,

            attention_mask

        )

        loss = criterion(

            pred_bbox.float(),

            bbox.float()

        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(

            list(model.projector.parameters())

            +

            list(model.box_head.parameters()),

            max_norm=1.0

        )

        optimizer.step()

        running_loss += loss.item()

        progress.set_postfix(

            loss=f"{loss.item():.4f}"

        )

    if scheduler is not None:

        scheduler.step()

    return running_loss / len(train_loader)

# ---------------------------------------------------------
# Processor
# ---------------------------------------------------------

processor = AutoProcessor.from_pretrained(
    cfg.VISION_MODEL
)

# ---------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------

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

# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------

train_dataset = RefCOCODataset(
    processor=processor,
    tokenizer=tokenizer,
    split="train"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.BATCH_SIZE,
    shuffle=True,
    num_workers=cfg.NUM_WORKERS,
    pin_memory=True
)

# ---------------------------------------------------------
# Model
# ---------------------------------------------------------

model = MiniLocateAnything(
    tokenizer=tokenizer,
    processor=processor
).to(cfg.DEVICE)

# ---------------------------------------------------------
# Loss
# ---------------------------------------------------------

criterion = LocalizationLoss()

# ---------------------------------------------------------
# Optimizer
# ---------------------------------------------------------

optimizer = torch.optim.AdamW(

    list(model.projector.parameters())

    +

    list(model.box_head.parameters()),

    lr=cfg.LEARNING_RATE,

    weight_decay=cfg.WEIGHT_DECAY

)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=cfg.NUM_EPOCHS
)


print("\nStarting Training...\n")

for epoch in range(cfg.NUM_EPOCHS):

    loss = train_one_epoch(

        model=model,

        train_loader=train_loader,

        criterion=criterion,

        optimizer=optimizer,

        device=cfg.DEVICE,

        scheduler=scheduler

    )

    print(

        f"Epoch {epoch+1}/{cfg.NUM_EPOCHS}"

        f"  Loss: {loss:.4f}"

    )


# save the checkpoint 
torch.save(

    {

        "epoch": epoch,

        "model": model.state_dict(),

        "optimizer": optimizer.state_dict(),

        "loss": loss

    },

    os.path.join(

        cfg.CHECKPOINT_DIR,

        f"epoch_{epoch+1}.pt"

    )

)

print("Trainable Parameters:")

print(
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)

print("Model Device:", next(model.parameters()).device)

print("Dataset:", len(train_dataset))
print("Batches:", len(train_loader))