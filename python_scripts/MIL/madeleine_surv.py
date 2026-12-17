"""
madeleine_surv.py — MADELEINE's pretrained slide encoder with a Cox risk head.

Used by MIL.py / evaluate_survival.py as --model_type madeleine, to fine-tune
MADELEINE (https://github.com/mahmoodlab/MADELEINE) on survival end to end, on
CONCH v1 patch features (10x, 256 px: TRIDENT's features_conch_v1).

The encoder is MADELEINE's own: its shared pre-attention MLP, its gated-attention
heads and its post-attention projector, with the pretrained weights. The forward
pass is the one of MADELEINE.encode_he (what TRIDENT uses to write
slide_features_madeleine), with one difference: a padding mask. MADELEINE's
softmax runs over every token it is given, so in a padded batch the padding
patches would take attention; here they are masked out. On an unpadded bag the
embedding is the same as encode_he's (embedding_matches_encode_he checks it).

The weights are read from a local copy of the Hugging Face repo MahmoodLab/madeleine
(model_config.json + model.pt), built directly rather than through MADELEINE's
create_model_from_pretrained, which re-downloads from Hugging Face on every call
and so fails on a server without internet access.
"""

import json
import os
from argparse import Namespace

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_madeleine(weights_dir):
    """(MADELEINE model with the pretrained weights, on CPU; its config)."""
    try:
        from madeleine.models.Model import MADELEINE
    except ImportError as e:
        raise ImportError(
            "The madeleine package is needed for --model_type madeleine: "
            "pip install git+https://github.com/mahmoodlab/MADELEINE.git"
        ) from e
    for name in ("model_config.json", "model.pt"):
        if not os.path.isfile(os.path.join(weights_dir, name)):
            raise FileNotFoundError(
                f"{name} not found in {weights_dir}: point --madeleine_dir at a "
                f"download of the Hugging Face repo MahmoodLab/madeleine."
            )
    with open(os.path.join(weights_dir, "model_config.json"), encoding="utf-8") as f:
        cfg = Namespace(**json.load(f))
    model = MADELEINE(config=cfg, stain_encoding=False)
    state = torch.load(
        os.path.join(weights_dir, "model.pt"), map_location="cpu", weights_only=False
    )
    # Saved from a DataParallel model in some versions: keys start with "module.".
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.cpu(), cfg


def _masked_attention(raw, mask, activation):
    """Attention weights from raw scores (B, T, 1), padding (mask False) excluded."""
    if activation == "softmax":
        if mask is not None:
            raw = raw.masked_fill(~mask, float("-inf"))
        return F.softmax(raw, dim=1)
    if activation == "leaky_relu":
        att = F.leaky_relu(raw)
    elif activation == "relu":
        att = F.relu(raw)
    elif activation == "sigmoid":
        att = torch.sigmoid(raw)
    else:
        raise NotImplementedError(f"MADELEINE attention activation {activation!r}.")
    return att if mask is None else att * mask


class MadeleineSurv(nn.Module):
    """MADELEINE slide encoder + linear Cox head: (B, T, D) patches -> (B,) risk."""

    def __init__(self, madeleine, activation, dropout=0.0):
        super().__init__()
        self.pre_attn = madeleine.wsi_embedders.pre_attn
        self.attn = madeleine.wsi_embedders.attn
        self.projector = madeleine.projector
        self.activation = activation
        self.n_heads = len(self.attn)
        self.in_dim = self.pre_attn[0].in_features
        self.embedding_dim = self.projector.out_features
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.embedding_dim, 1)

    def encoder_parameters(self):
        for module in (self.pre_attn, self.attn, self.projector):
            yield from module.parameters()

    def head_parameters(self):
        return self.head.parameters()

    def embed(self, X, mask=None):
        """Slide embedding (B, embedding_dim), as MADELEINE.encode_he, masked."""
        emb = self.pre_attn(X)
        B, T, _ = emb.shape
        # MADELEINE's rearrange 'b t (e c) -> b t e c', c = n_heads.
        emb = emb.view(B, T, -1, self.n_heads)
        m = None if mask is None else mask.bool().unsqueeze(-1)
        pooled = []
        for i, net in enumerate(self.attn):
            _, raw = net(emb[..., i], return_raw_attention=True)
            att = _masked_attention(raw, m, self.activation)
            pooled.append((emb[..., i] * att).sum(dim=1))
        # (B, e, c) flattened e-major, as encode_he's view(bs, d_out * n_heads).
        z = torch.stack(pooled, dim=-1).reshape(B, -1)
        return self.projector(z)

    def forward(self, X, mask=None):
        return self.head(self.dropout(self.embed(X, mask))).squeeze(-1)


def build_madeleine_surv(weights_dir, dropout=0.0):
    madeleine, cfg = load_madeleine(weights_dir)
    return MadeleineSurv(madeleine, cfg.activation, dropout=dropout)


@torch.no_grad()
def embedding_matches_encode_he(weights_dir, n_tokens=50, atol=1e-4):
    """Max abs difference between MadeleineSurv.embed and MADELEINE.encode_he on a
    random bag, and the same with the bag padded (the padding must not matter)."""
    madeleine, cfg = load_madeleine(weights_dir)
    madeleine.eval()
    surv = MadeleineSurv(madeleine, cfg.activation).eval()
    x = torch.randn(1, n_tokens, surv.in_dim)
    ref = madeleine.encode_he(x, "cpu")
    plain = (surv.embed(x) - ref).abs().max().item()
    padded = torch.cat([x, torch.randn(1, 17, surv.in_dim)], dim=1)
    mask = torch.zeros(1, n_tokens + 17, dtype=torch.bool)
    mask[:, :n_tokens] = True
    masked = (surv.embed(padded, mask) - ref).abs().max().item()
    return plain, masked, max(plain, masked) <= atol
