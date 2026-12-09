"""Inference architecture matching the verified ARGUS GazeNet V4 trainer."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.gaze.gaze_net import EYE_CROP_HEIGHT, EYE_CROP_WIDTH, FACE_GEOM_DIM


class _SEBlock(nn.Module):
    def __init__(self, ch: int, red: int = 4) -> None:
        super().__init__()
        mid = max(8, ch // red)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(F.adaptive_avg_pool2d(x, 1)))))
        return x * w


class _DSConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.se = _SEBlock(in_ch) if use_se else nn.Identity()
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.res = stride == 1 and in_ch == out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn2(self.pw(self.se(F.silu(self.bn1(self.dw(x)))))))
        return x + h if self.res else h


class DualEyeAttentionFusion(nn.Module):
    """Lightweight symmetric dual-eye + head-pose self-attention pooling over [eL, eR, diff, geom] tokens."""

    def __init__(self, token_dim: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=token_dim, num_heads=num_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, e_l: torch.Tensor, e_r: torch.Tensor, g_proj: torch.Tensor) -> torch.Tensor:
        e_diff = torch.abs(e_l - e_r)
        tokens = torch.stack((e_l, e_r, e_diff, g_proj), dim=1)  # (B, 4, D)
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        pooled = self.norm(tokens + attn_out).mean(dim=1)
        return pooled


@dataclass(frozen=True)
class ARGUSGazeNetV4Config:
    backbone: str = "ds_cnn_v4_attn"
    eye_emb_dim: int = 128
    geom_dim: int = FACE_GEOM_DIM
    geom_emb_dim: int = 48
    fusion_hidden_dim: int = 160
    attn_heads: int = 4
    dropout: float = 0.2
    eye_height: int = EYE_CROP_HEIGHT
    eye_width: int = EYE_CROP_WIDTH
    vertical_loss_weight: float = 1.35
    distill_weight: float = 0.20


class ARGUSGazeNetV4(nn.Module):
    """Dual-eye CNN + Cross-Eye Attention + Head-Pose Fusion outputting [yaw, pitch] & aleatoric log_var."""

    def __init__(self, config: Optional[ARGUSGazeNetV4Config] = None) -> None:
        super().__init__()
        self.config = config or ARGUSGazeNetV4Config()
        ed, gd, hd = self.config.eye_emb_dim, self.config.geom_emb_dim, self.config.fusion_hidden_dim
        self.eye_encoder = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            _DSConvBlock(24, 40, stride=1, use_se=False),
            _DSConvBlock(40, 64, stride=2, use_se=True),
            _DSConvBlock(64, 96, stride=2, use_se=True),
            _DSConvBlock(96, 128, stride=2, use_se=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, ed),
            nn.LayerNorm(ed),
            nn.SiLU(),
        )
        self.geom_encoder = nn.Sequential(
            nn.Linear(self.config.geom_dim, gd),
            nn.LayerNorm(gd),
            nn.SiLU(),
            nn.Linear(gd, gd),
            nn.SiLU(),
        )
        self.geom_to_token = nn.Linear(gd, ed)
        self.dual_eye_attn = DualEyeAttentionFusion(token_dim=ed, num_heads=self.config.attn_heads)
        self.geom_prior = nn.Linear(gd, 2)
        fused_dim = 3 * ed + gd  # [attn_pooled, eL, eR, geom_emb]
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hd),
            nn.LayerNorm(hd),
            nn.SiLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hd, 64),
            nn.SiLU(),
        )
        self.gaze_residual = nn.Linear(64, 2)
        self.log_var_head = nn.Linear(64, 2)

    def forward_with_uncertainty(
        self, left_eye: torch.Tensor, right_eye: torch.Tensor, face_geom: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        e_l = self.eye_encoder(left_eye)
        e_r = self.eye_encoder(torch.flip(right_eye, dims=[-1]))
        g_emb = self.geom_encoder(face_geom)
        attn_emb = self.dual_eye_attn(e_l, e_r, self.geom_to_token(g_emb))
        h = self.fusion(torch.cat((attn_emb, e_l, e_r, g_emb), dim=-1))
        yp = self.geom_prior(g_emb) + self.gaze_residual(h)
        lv = torch.clamp(self.log_var_head(h), min=-8.0, max=3.5)
        return yp, lv

    def forward(self, left_eye: torch.Tensor, right_eye: torch.Tensor, face_geom: torch.Tensor) -> torch.Tensor:
        yp, _ = self.forward_with_uncertainty(left_eye, right_eye, face_geom)
        return yp


def load_v4_checkpoint(path: Path) -> ARGUSGazeNetV4:
    """Load only weights and require the exact V4 architecture and tensor dimensions."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = ARGUSGazeNetV4Config()
    if checkpoint.get("format_version") != "nrl_argus_gazenet_v4_exp":
        raise ValueError("Unexpected GazeNet V4 checkpoint format")
    if checkpoint.get("config") != expected.__dict__:
        raise ValueError("Checkpoint configuration does not match the verified V4 release")
    model = ARGUSGazeNetV4(expected)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()
