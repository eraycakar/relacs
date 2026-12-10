import os

import torch
import torch.nn as nn
from loguru import logger as logging
from transformers import GPT2Config, GPT2Model

from cosmos_tokenizer.networks import TokenizerConfigs
from cosmos_tokenizer.video_lib import CausalVideoTokenizer
from src.labels import INFRACTION_TYPES

TOKENIZER_NAME = "Cosmos-0.1-Tokenizer-CV8x16x16"
TEMPORAL_COMPRESSION = 8
SPATIAL_COMPRESSION = 16


def build_tokenizer(tokenizer_dir, device="cuda", dtype=None):
    # bfloat16 3D pooling is not implemented on CPU
    dtype = dtype or ("bfloat16" if str(device).startswith("cuda") else "float32")
    config = dict(TokenizerConfigs["CV"].value)
    config.update(spatial_compression=SPATIAL_COMPRESSION, temporal_compression=TEMPORAL_COMPRESSION)
    return CausalVideoTokenizer(
        checkpoint_enc=os.path.join(tokenizer_dir, "encoder.jit"),
        tokenizer_config=config,
        device=device,
        dtype=dtype,
    )


def _head(hidden_dim, out_dim):
    return nn.Sequential(nn.Linear(64, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim))


class RelacsModel(nn.Module):
    """Cosmos video tokenizer -> GPT-2 over latent tokens -> distance, penalty, state value, infractions."""

    def __init__(self, autoencoder, num_frames=16):
        super().__init__()
        assert num_frames % TEMPORAL_COMPRESSION == 0, "num_frames must be a multiple of 8"
        self.num_frames = num_frames
        self.autoencoder = autoencoder

        self.project_layer = nn.Linear(16, 64)
        self.gpt2 = GPT2Model(GPT2Config(n_positions=4096, n_embd=64, n_layer=12, n_head=8))

        self.mlp_rc = _head(16, 1)
        self.mlp_ip = _head(16, 1)
        self.mlp_state_val = _head(16, 1)
        self.mlp_infractions = _head(32, len(INFRACTION_TYPES))

    def tokenize(self, video):
        """uint8 (B, T, H, W, 3) -> (B, T/8 * H/16 * W/16, 16)."""
        x = video.to(self.project_layer.weight.device, torch.float32) / 127.5 - 1.0
        x = x.permute(0, 4, 1, 2, 3).to(self.autoencoder._dtype)

        # Prepend a blank frame so that every kept latent frame covers 8 real frames.
        x = torch.cat([torch.zeros_like(x[:, :, :1]), x], dim=2)
        latent = self.autoencoder.encode(x)[0][:, :, 1:]
        return latent.permute(0, 2, 3, 4, 1).flatten(1, 3).float()

    def forward(self, video):
        tokens = self.project_layer(self.tokenize(video))
        last_hidden = self.gpt2(inputs_embeds=tokens, return_dict=True).last_hidden_state[:, -1]
        return (
            self.mlp_rc(last_hidden),
            self.mlp_ip(last_hidden),
            self.mlp_state_val(last_hidden),
            self.mlp_infractions(last_hidden),
        )


def load_checkpoint(model, path, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    logging.info(f"Loaded {path} (epoch {checkpoint.get('epoch', '?')})")
    return checkpoint
