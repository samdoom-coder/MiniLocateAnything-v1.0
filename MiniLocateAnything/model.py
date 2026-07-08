import torch
import torch.nn as nn

from transformers import (
    SiglipModel,
    AutoProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
)

from MiniLocateAnything.config import Config


class MiniLocateAnything(nn.Module):

    def __init__(
        self,
        tokenizer,
        processor
    ):

        super().__init__()

        self.cfg = Config()

        # ---------------------------------------------------------
        # Vision Encoder
        # ---------------------------------------------------------

        self.vision_model = SiglipModel.from_pretrained(
            self.cfg.VISION_MODEL
        )

        self.processor = processor
        self.tokenizer = tokenizer

        self.loc_token_id = self.tokenizer.convert_tokens_to_ids(
            self.cfg.LOC_TOKEN
        )

        # ---------------------------------------------------------
        # LLM
        # ---------------------------------------------------------

        self.llm = AutoModelForCausalLM.from_pretrained(
            self.cfg.LLM_MODEL,
            torch_dtype=torch.float32
        )

        self.llm.resize_token_embeddings(
            len(self.tokenizer)
        )

        # ---------------------------------------------------------
        # Freeze Vision
        # ---------------------------------------------------------

        for p in self.vision_model.parameters():
            p.requires_grad = False

        # ---------------------------------------------------------
        # Freeze LLM
        # ---------------------------------------------------------

        for p in self.llm.parameters():
            p.requires_grad = False

        # ---------------------------------------------------------
        # Projector
        #
        # 768  -> 896
        # ---------------------------------------------------------

        self.projector = nn.Sequential(

            nn.Linear(
                self.cfg.VISION_DIM,
                self.cfg.LLM_DIM
            ),

            nn.GELU(),

            nn.Linear(
                self.cfg.LLM_DIM,
                self.cfg.LLM_DIM
            )

        )

        # ---------------------------------------------------------
        # Bounding Box Head
        # ---------------------------------------------------------

        self.box_head = nn.Sequential(

            nn.Linear(
                self.cfg.LLM_DIM,
                self.cfg.LLM_DIM
            ),

            nn.ReLU(),

            nn.Linear(
                self.cfg.LLM_DIM,
                4
            ),

            nn.Sigmoid()

        )

    def forward(
        self,
        pixel_values,
        input_ids,
        attention_mask,
    ):

        # ---------------------------------------------------------
        # Vision Encoder
        #
        # (B,3,224,224)
        # ->
        # (B,196,768)
        # ---------------------------------------------------------

        vision_outputs = self.vision_model.vision_model(
            pixel_values=pixel_values
        )

        image_embeddings = vision_outputs.last_hidden_state

        # ---------------------------------------------------------
        # Projector
        #
        # (B,196,768)
        # ->
        # (B,196,896)
        # ---------------------------------------------------------

        image_embeddings = self.projector(image_embeddings)

        # ---------------------------------------------------------
        # Text Embeddings
        # ---------------------------------------------------------

        text_embeddings = self.llm.get_input_embeddings()(
            input_ids
        )

        image_embeddings = image_embeddings.to(
            text_embeddings.dtype
        )

        # ---------------------------------------------------------
        # Concatenate
        #
        # (196 + T)
        # ---------------------------------------------------------

        multimodal_embeddings = torch.cat(
            [
                image_embeddings,
                text_embeddings
            ],
            dim=1
        )

        # ---------------------------------------------------------
        # Attention Mask
        # ---------------------------------------------------------

        image_attention = torch.ones(
            input_ids.size(0),
            image_embeddings.size(1),
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )

        attention_mask = torch.cat(
            [
                image_attention,
                attention_mask
            ],
            dim=1
        )

        # ---------------------------------------------------------
        # Qwen
        # ---------------------------------------------------------

        outputs = self.llm(

            inputs_embeds=multimodal_embeddings,

            attention_mask=attention_mask,

            output_hidden_states=True,

            return_dict=True

        )

        hidden = outputs.hidden_states[-1]

        # ---------------------------------------------------------
        # Locate <loc> token
        # ---------------------------------------------------------

        batch_size = input_ids.size(0)

        vision_tokens = image_embeddings.size(1)

        loc_hidden = []

        for b in range(batch_size):

            loc_index = (
                input_ids[b] == self.loc_token_id
            ).nonzero(as_tuple=False)

            if len(loc_index) == 0:

                raise ValueError(
                    "<loc> token missing."
                )

            loc_index = loc_index[0].item()

            loc_hidden.append(

                hidden[
                    b,
                    vision_tokens + loc_index
                ]

            )

        loc_hidden = torch.stack(
            loc_hidden,
            dim=0
        )

        # ---------------------------------------------------------
        # Bounding Box
        # ---------------------------------------------------------

        bbox = self.box_head(
            loc_hidden
        )

        return bbox