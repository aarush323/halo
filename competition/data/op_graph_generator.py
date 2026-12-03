"""Family-disjoint PyTorch op-graph generator for the kernel post-training track.

The generator builds KernelBench-shaped problems (``class Model(nn.Module)``, ``get_inputs()``,
``get_init_inputs()``) from three registries that are disjoint by construction, not by random seed:

``TRAIN_FAMILIES``     60 topology families, 600 problems, used for tuning.
``DEV_FAMILIES``       12 per bottleneck class, 48 problems, used for model selection.
``LOCKED_OOD_FAMILIES`` 25 per bottleneck class, 100 problems, never used for tuning.

A family is a fixed ordered composition of operators plus a set of shape slots. Two problems share a
topology family only when they come from the same registry entry, and no family ID, no topology
signature and no operator sequence appears in two registries. ``assert_registries_disjoint()``
enforces that and runs on import of the profile builder.

Every problem is emitted as a JSONL row with the full ``reference_code`` so the firewall can
fingerprint it and a trainer can load it without rerunning the generator.

Usage::

    python3 competition/data/op_graph_generator.py --out data_cache/op_graphs
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:  # The validation executor is optional: the generator still emits JSONL without torch.
    import torch
except Exception:  # pragma: no cover - exercised on hosts without torch
    torch = None

BOTTLENECK_CLASSES = ("memory_bound", "reduction_scan", "layout_odd_tail", "compute_gemm")
SPLITS = ("train", "dev", "locked_ood")
DTYPE = "float32"
GENERATOR_VERSION = "1.0.0"

_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\(")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+|[^\sA-Za-z0-9_]")
# The contamination firewall drops anything at or above this Jaccard score. The generator enforces
# the same bound between splits, so a family that passes here cannot be a firewall violation.
FIREWALL_JACCARD_DROP = 0.50
JACCARD_NGRAM = 5


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def _log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------------------------------
# Family registry types
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Family:
    """One topology family: a fixed operator composition plus named shape slots.

    Attributes:
        family_id: Stable registry key, unique across all three registries.
        bottleneck_class: One of ``BOTTLENECK_CLASSES``.
        summary: One-line description used for the problem statement.
        consts: Module-level constant template. ``<<name>>`` tokens are substituted per problem.
        inputs: Expressions passed to ``torch.stack``-free ``get_inputs`` return list.
        init: Body of ``Model.__init__`` (unindented).
        forward: Body of ``Model.forward`` (unindented); must ``return``.
        init_params: Constructor parameter names, in order. Each name is also a global constant.
        forward_params: ``forward`` parameter names after ``self``. The first must be ``x``.
        values: Slot name -> tuple of candidate values, sampled per problem.
        n_variants: How many distinct problems this family contributes to the train split.
    """

    family_id: str
    bottleneck_class: str
    summary: str
    consts: str
    inputs: str
    init: str
    forward: str
    init_params: tuple[str, ...] = ()
    forward_params: tuple[str, ...] = ("x",)
    values: dict[str, tuple] = field(default_factory=dict)
    n_variants: int = 10


def _f(
    family_id: str,
    bottleneck_class: str,
    summary: str,
    consts: str,
    inputs: str,
    init: str,
    forward: str,
    init_params: tuple[str, ...] = (),
    forward_params: tuple[str, ...] = ("x",),
    values: dict[str, tuple] | None = None,
    n_variants: int = 10,
) -> Family:
    """Build a :class:`Family` with newline-trimmed code blocks."""
    return Family(
        family_id=family_id,
        bottleneck_class=bottleneck_class,
        summary=summary,
        consts=consts.strip("\n"),
        inputs=inputs.strip("\n"),
        init=init.strip("\n"),
        forward=forward.strip("\n"),
        init_params=tuple(init_params),
        forward_params=tuple(forward_params),
        values=dict(values or {}),
        n_variants=n_variants,
    )


# Shape slots reused by the memory-bound families. Each family overrides a subset.
_SHAPE_2D = {"N": (2, 4, 8), "H": (32, 64), "W": (32, 64)}
_GEMM_SLOTS = {"M": (2048, 3072, 4096), "K": (97, 389, 1003), "N": (128, 256, 512)}


# --------------------------------------------------------------------------------------------------
# TRAIN families: 60 topologies, 10 problems each, 600 problems.
# --------------------------------------------------------------------------------------------------

TRAIN_FAMILIES: tuple[Family, ...] = (
    # ---------------- memory-bound fusion chains (24) ----------------
    _f(
        "mb_conv_bias_gn_silu_res",
        "memory_bound",
        "depthwise 3x3 conv -> bias -> GroupNorm -> SiLU -> residual add",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.stem_conv = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
self.stem_bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.stem_norm = nn.GroupNorm(8, C)
""",
        """
skip = x
h = self.stem_conv(x)
h = h + self.stem_bias
h = self.stem_norm(h)
h = F.silu(h)
return h + skip
""",
        values={**_SHAPE_2D, "C": (32, 64, 128)},
    ),
    _f(
        "mb_conv_bn_relu_conv1x1_res",
        "memory_bound",
        "3x3 conv -> BatchNorm -> ReLU -> 1x1 conv -> BatchNorm -> residual",
        """
N = <<N>>
C = <<C>>
M = <<M>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.body_conv3 = nn.Conv2d(C, M, 3, padding=1, bias=False)
self.body_bn3 = nn.BatchNorm2d(M)
self.head_conv1 = nn.Conv2d(M, C, 1, bias=False)
self.head_bn1 = nn.BatchNorm2d(C)
""",
        """
skip = x
h = self.body_conv3(x)
h = self.body_bn3(h)
h = F.relu(h)
h = self.head_conv1(h)
h = self.head_bn1(h)
return F.relu(h + skip)
""",
        values={**_SHAPE_2D, "C": (32, 64), "M": (32, 96, 128)},
    ),
    _f(
        "mb_dwconv_pwconv_silu_res",
        "memory_bound",
        "3x3 depthwise conv -> 1x1 pointwise conv -> BatchNorm -> SiLU -> residual",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.depth_mix = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
self.point_mix = nn.Conv2d(C, C, 1, bias=False)
self.post_norm = nn.BatchNorm2d(C)
""",
        """
skip = x
h = self.depth_mix(x)
h = self.point_mix(h)
h = self.post_norm(h)
h = F.silu(h)
return h + skip
""",
        values={**_SHAPE_2D, "C": (32, 64, 96)},
    ),
    _f(
        "mb_preln_linear_gelu_linear_res",
        "memory_bound",
        "LayerNorm -> Linear -> bias -> GELU -> Linear -> residual add on a 3D stack",
        """
B = <<N>>
S = <<S>>
D = <<D>>
HID = <<HID>>
""",
        "[torch.randn(B, S, D)]",
        """
self.pre_norm = nn.LayerNorm(D)
self.up_proj = nn.Linear(D, HID, bias=False)
self.up_bias = nn.Parameter(torch.zeros(HID))
self.down_proj = nn.Linear(HID, D, bias=False)
""",
        """
skip = x
h = self.pre_norm(x)
h = self.up_proj(h)
h = h + self.up_bias
h = F.gelu(h)
h = self.down_proj(h)
return h + skip
""",
        values={"N": (2, 4, 8), "S": (256, 512, 1024), "D": (512, 768), "HID": (1024, 2048, 3072)},
    ),
    _f(
        "mb_mlp_scale_shift_res",
        "memory_bound",
        "Linear -> bias -> ReLU -> Linear -> per-feature scale and shift -> residual",
        """
B = <<N>>
D = <<D>>
HID = <<HID>>
""",
        "[torch.randn(B, D)]",
        """
self.dense_a = nn.Linear(D, HID, bias=True)
self.dense_b = nn.Linear(HID, D, bias=False)
self.out_scale = nn.Parameter(torch.ones(D))
self.out_shift = nn.Parameter(torch.zeros(D))
""",
        """
skip = x
h = self.dense_a(x)
h = F.relu(h)
h = self.dense_b(h)
h = h * self.out_scale + self.out_shift
return h + skip
""",
        values={"N": (512, 1024, 2048), "D": (512, 768, 1024), "HID": (1024, 2048)},
    ),
    _f(
        "mb_convtranspose_bn_relu_bias",
        "memory_bound",
        "4x4 stride-2 transposed conv -> BatchNorm -> ReLU -> per-channel bias",
        """
N = <<N>>
C = <<C>>
CO = <<CO>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.upsample_conv = nn.ConvTranspose2d(C, CO, 4, stride=2, padding=1, bias=False)
self.up_norm = nn.BatchNorm2d(CO)
self.up_bias = nn.Parameter(torch.zeros(1, CO, 1, 1))
""",
        """
h = self.upsample_conv(x)
h = self.up_norm(h)
h = F.relu(h)
return h + self.up_bias
""",
        values={**_SHAPE_2D, "C": (32, 64), "CO": (16, 32, 64)},
    ),
    _f(
        "mb_conv_gn_mish_proj",
        "memory_bound",
        "3x3 conv -> GroupNorm -> Mish -> 1x1 projection -> scaled residual",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
G = <<G>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.act_conv = nn.Conv2d(C, C, 3, padding=1, bias=True)
self.act_norm = nn.GroupNorm(G, C)
self.act_bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.act_proj = nn.Conv2d(C, C, 1, bias=False)
""",
        """
skip = x
h = self.act_conv(x)
h = self.act_norm(h)
h = F.mish(h)
h = self.act_proj(h + self.act_bias)
return h * 0.5 + skip
""",
        values={**_SHAPE_2D, "C": (32, 64), "G": (4, 8, 16)},
    ),
    _f(
        "mb_swiglu_rmsnorm_res",
        "memory_bound",
        "RMSNorm -> SwiGLU -> down projection -> bias -> residual add",
        """
B = <<N>>
S = <<S>>
D = <<D>>
HID = <<HID>>
""",
        "[torch.randn(B, S, D)]",
        """
self.gate_norm = nn.RMSNorm(D)
self.gate_proj = nn.Linear(D, HID, bias=False)
self.value_proj = nn.Linear(D, HID, bias=False)
self.mix_proj = nn.Linear(HID, D, bias=False)
self.mix_bias = nn.Parameter(torch.zeros(D))
""",
        """
skip = x
h = self.gate_norm(x)
h = F.silu(self.gate_proj(h)) * self.value_proj(h)
h = self.mix_proj(h)
return h + self.mix_bias + skip
""",
        values={"N": (2, 4), "S": (256, 512, 768), "D": (512, 768), "HID": (1024, 2048)},
    ),
    _f(
        "mb_conv_affine_res",
        "memory_bound",
        "3x3 conv -> per-channel affine -> GELU -> residual add",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.affine_conv = nn.Conv2d(C, C, 3, padding=1, bias=False)
self.affine_scale = nn.Parameter(torch.ones(1, C, 1, 1))
self.affine_shift = nn.Parameter(torch.zeros(1, C, 1, 1))
""",
        """
skip = x
h = self.affine_conv(x)
h = h * self.affine_scale + self.affine_shift
h = F.gelu(h, approximate="tanh")
return h + skip
""",
        values={**_SHAPE_2D, "C": (32, 64, 128)},
    ),
    _f(
        "mb_bn_hardswish_conv1x1",
        "memory_bound",
        "BatchNorm -> Hardswish -> 1x1 conv with bias -> LeakyReLU",
        """
N = <<N>>
C = <<C>>
CO = <<CO>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.entry_norm = nn.BatchNorm2d(C)
self.entry_conv = nn.Conv2d(C, CO, 1, bias=True)
""",
        """
h = self.entry_norm(x)
h = F.hardswish(h)
h = self.entry_conv(h)
return F.leaky_relu(h, negative_slope=0.01)
""",
        values={**_SHAPE_2D, "C": (32, 64), "CO": (32, 96, 128)},
    ),
    _f(
        "mb_ln_linear_silu_res",
        "memory_bound",
        "LayerNorm -> Linear -> SiLU -> Linear -> residual add, then a row scale",
        """
B = <<N>>
D = <<D>>
HID = <<HID>>
""",
        "[torch.randn(B, D)]",
        """
self.mlp_norm = nn.LayerNorm(D)
self.mlp_up = nn.Linear(D, HID, bias=True)
self.mlp_down = nn.Linear(HID, D, bias=True)
self.mlp_row = nn.Parameter(torch.ones(1, D))
""",
        """
skip = x
h = self.mlp_norm(x)
h = F.silu(self.mlp_up(h))
h = self.mlp_down(h) * self.mlp_row
return h + skip
""",
        values={"N": (512, 1024, 2048), "D": (384, 512, 768), "HID": (1536, 2048)},
    ),
    _f(
        "mb_conv5x5_reflect_pad_relu",
        "memory_bound",
        "reflect pad -> 5x5 conv -> bias -> ReLU -> 3x3 conv",
        """
N = <<N>>
C = <<C>>
M = <<M>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.wide_conv5 = nn.Conv2d(C, M, 5, padding=0, bias=True)
self.wide_conv3 = nn.Conv2d(M, M, 3, padding=1, bias=False)
""",
        """
h = F.pad(x, (2, 2, 2, 2), mode="reflect")
h = self.wide_conv5(h)
h = F.relu(h)
h = self.wide_conv3(h)
return h
""",
        values={**_SHAPE_2D, "C": (16, 32, 64), "M": (32, 64)},
    ),
    _f(
        "mb_conv1x1_gn_tanh_res",
        "memory_bound",
        "1x1 conv -> GroupNorm -> Tanh -> residual add",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
G = <<G>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.squeeze_conv1 = nn.Conv2d(C, C, 1, bias=False)
self.squeeze_norm = nn.GroupNorm(G, C)
""",
        """
skip = x
h = self.squeeze_conv1(x)
h = self.squeeze_norm(h)
h = torch.tanh(h)
return h + skip
""",
        values={**_SHAPE_2D, "C": (32, 64), "G": (4, 8, 16)},
    ),
    _f(
        "mb_linear_gelu_linear_layernorm",
        "memory_bound",
        "Linear -> bias -> GELU -> Linear -> LayerNorm",
        """
B = <<N>>
S = <<S>>
D = <<D>>
HID = <<HID>>
""",
        "[torch.randn(B, S, D)]",
        """
self.ff_up = nn.Linear(D, HID, bias=False)
self.ff_bias = nn.Parameter(torch.zeros(HID))
self.ff_down = nn.Linear(HID, D, bias=True)
self.ff_norm = nn.LayerNorm(D)
""",
        """
h = self.ff_up(x)
h = h + self.ff_bias
h = F.gelu(h)
h = self.ff_down(h)
return self.ff_norm(h)
""",
        values={"N": (2, 4), "S": (256, 512, 1024), "D": (512, 768), "HID": (1024, 2048)},
    ),
    _f(
        "mb_conv_stride2_bn_silu_pool",
        "memory_bound",
        "5x5 stride-2 conv -> BatchNorm -> SiLU -> 3x3 average pool -> 1x1 conv",
        """
N = <<N>>
C = <<C>>
M = <<M>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.down_conv = nn.Conv2d(C, M, 5, stride=2, padding=2, bias=False)
self.down_norm = nn.BatchNorm2d(M)
self.down_pool = nn.AvgPool2d(3, stride=1, padding=1)
self.down_proj = nn.Conv2d(M, M, 1, bias=True)
""",
        """
h = self.down_conv(x)
h = self.down_norm(h)
h = F.silu(h)
h = self.down_pool(h)
return self.down_proj(h)
""",
        values={**_SHAPE_2D, "C": (16, 32, 64), "M": (32, 64, 128)},
    ),
    _f(
        "mb_dwconv_bias_gn_hardswish",
        "memory_bound",
        "5x5 depthwise conv -> bias -> GroupNorm -> SiLU -> 3x3 grouped conv",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
G = <<G>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.block_dw5 = nn.Conv2d(C, C, 5, padding=2, groups=C, bias=False)
self.block_bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.block_norm = nn.GroupNorm(G, C)
self.block_dw3 = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
""",
        """
h = self.block_dw5(x)
h = h + self.block_bias
h = self.block_norm(h)
h = F.silu(h)
return self.block_dw3(h)
""",
        values={**_SHAPE_2D, "C": (32, 64), "G": (4, 8)},
    ),
    _f(
        "mb_conv_dilated_bn_elu_res",
        "memory_bound",
        "3x3 dilated conv -> BatchNorm -> ELU -> residual add",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
DIL = <<DIL>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.dilated_conv = nn.Conv2d(C, C, 3, padding=DIL, dilation=DIL, bias=False)
self.dilated_norm = nn.BatchNorm2d(C)
""",
        """
skip = x
h = self.dilated_conv(x)
h = self.dilated_norm(h)
h = F.elu(h, alpha=1.0)
return h + skip
""",
        values={**_SHAPE_2D, "C": (32, 64), "DIL": (2, 3)},
    ),
    _f(
        "mb_linear_softplus_bias_res",
        "memory_bound",
        "Linear -> bias -> Softplus -> Linear -> bias add -> residual",
        """
B = <<N>>
D = <<D>>
HID = <<HID>>
""",
        "[torch.randn(B, D)]",
        """
self.sp_up = nn.Linear(D, HID, bias=False)
self.sp_bias1 = nn.Parameter(torch.zeros(HID))
self.sp_down = nn.Linear(HID, D, bias=False)
self.sp_bias2 = nn.Parameter(torch.zeros(D))
""",
        """
skip = x
h = self.sp_up(x) + self.sp_bias1
h = F.softplus(h, beta=1.0, threshold=20.0)
h = self.sp_down(h) + self.sp_bias2
return h + skip
""",
        values={"N": (256, 512, 1024), "D": (512, 768), "HID": (1024, 2048)},
    ),
    _f(
        "mb_conv_bn_leaky_res",
        "memory_bound",
        "3x3 conv -> BatchNorm -> LeakyReLU -> 3x3 conv -> residual add",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.leaky_conv1 = nn.Conv2d(C, C, 3, padding=1, bias=False)
self.leaky_norm1 = nn.BatchNorm2d(C)
self.leaky_conv2 = nn.Conv2d(C, C, 3, padding=1, bias=False)
""",
        """
skip = x
h = self.leaky_conv1(x)
h = self.leaky_norm1(h)
h = F.leaky_relu(h, negative_slope=0.1)
h = self.leaky_conv2(h)
return h + skip
""",
        values={**_SHAPE_2D, "C": (32, 64, 96)},
    ),
    _f(
        "mb_gn_conv3x3_silu_bias",
        "memory_bound",
        "GroupNorm -> 3x3 conv -> SiLU -> per-channel bias -> 1x1 conv",
        """
N = <<N>>
C = <<C>>
M = <<M>>
H = <<H>>
W = <<W>>
G = <<G>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.front_norm = nn.GroupNorm(G, C)
self.front_conv3 = nn.Conv2d(C, M, 3, padding=1, bias=False)
self.front_bias = nn.Parameter(torch.zeros(1, M, 1, 1))
self.front_conv1 = nn.Conv2d(M, M, 1, bias=False)
""",
        """
h = self.front_norm(x)
h = self.front_conv3(h)
h = F.silu(h)
h = h + self.front_bias
return self.front_conv1(h)
""",
        values={**_SHAPE_2D, "C": (32, 64), "M": (32, 64, 96), "G": (4, 8)},
    ),
    _f(
        "mb_linear_se_sigmoid_gate",
        "memory_bound",
        "Linear -> SiLU -> Linear -> sigmoid gate -> broadcast multiply -> residual",
        """
B = <<N>>
D = <<D>>
R = <<R>>
""",
        "[torch.randn(B, D)]",
        """
self.se_compress = nn.Linear(D, R, bias=True)
self.se_expand = nn.Linear(R, D, bias=True)
""",
        """
skip = x
gate = F.silu(self.se_compress(x))
gate = torch.sigmoid(self.se_expand(gate))
return x * gate + skip
""",
        values={"N": (256, 512, 1024), "D": (512, 768, 1024), "R": (64, 128)},
    ),
    _f(
        "mb_conv_bn_relu_maxpool",
        "memory_bound",
        "3x3 conv -> BatchNorm -> ReLU -> 3x3 max pool stride 2 -> 1x1 conv -> ReLU",
        """
N = <<N>>
C = <<C>>
M = <<M>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.pool_conv3 = nn.Conv2d(C, M, 3, padding=1, bias=False)
self.pool_norm = nn.BatchNorm2d(M)
self.pool_max = nn.MaxPool2d(3, stride=2, padding=1)
self.pool_conv1 = nn.Conv2d(M, M, 1, bias=True)
""",
        """
h = self.pool_conv3(x)
h = self.pool_norm(h)
h = F.relu(h)
h = self.pool_max(h)
h = self.pool_conv1(h)
return F.relu(h)
""",
        values={**_SHAPE_2D, "C": (16, 32, 64), "M": (32, 64)},
    ),
    _f(
        "mb_ln_linear_tanh_linear",
        "memory_bound",
        "LayerNorm -> Linear -> Tanh -> Linear -> bias add (tanh MLP stack)",
        """
B = <<N>>
S = <<S>>
D = <<D>>
HID = <<HID>>
""",
        "[torch.randn(B, S, D)]",
        """
self.tanh_norm = nn.LayerNorm(D)
self.tanh_up = nn.Linear(D, HID, bias=True)
self.tanh_down = nn.Linear(HID, D, bias=False)
self.tanh_bias = nn.Parameter(torch.zeros(D))
""",
        """
h = self.tanh_norm(x)
h = torch.tanh(self.tanh_up(h))
h = self.tanh_down(h)
return h + self.tanh_bias
""",
        values={"N": (2, 4), "S": (256, 512), "D": (512, 768), "HID": (1024, 2048)},
    ),
    _f(
        "mb_convtranspose3_bn_gelu_res",
        "memory_bound",
        "3x3 stride-2 transposed conv -> BatchNorm -> GELU -> 3x3 conv residual",
        """
N = <<N>>
C = <<C>>
CO = <<CO>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.dec_up = nn.ConvTranspose2d(C, CO, 3, stride=2, padding=1, output_padding=1, bias=False)
self.dec_norm = nn.BatchNorm2d(CO)
self.dec_conv = nn.Conv2d(CO, CO, 3, padding=1, bias=False)
""",
        """
h = self.dec_up(x)
h = self.dec_norm(h)
h = F.gelu(h)
return self.dec_conv(h) + h
""",
        values={**_SHAPE_2D, "C": (16, 32), "CO": (32, 64)},
    ),
    # ---------------- reductions and scans (14) ----------------
    _f(
        "rd_softmax_dim1_scale",
        "reduction_scan",
        "row softmax over dim 1, log of it, then a per-column scale",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.softmax_scale = nn.Parameter(torch.ones(D))
self.softmax_shift = nn.Parameter(torch.zeros(D))
""",
        """
h = torch.softmax(x, dim=1)
h = torch.log(h + 1e-6)
return h * self.softmax_scale + self.softmax_shift
""",
        values={"N": (4, 8, 16), "S": (512, 1024), "D": (256, 512)},
    ),
    _f(
        "rd_logsoftmax_last_dim",
        "reduction_scan",
        "log-softmax over the last dim then exponentiate the result",
        """
B = <<N>>
D = <<D>>
""",
        "[torch.randn(B, D)]",
        """
self.temperature = 0.5
self.rescale = nn.Parameter(torch.ones(D))
""",
        """
h = torch.log_softmax(x / self.temperature, dim=-1)
return torch.exp(h) * self.rescale
""",
        values={"N": (1024, 2048, 4096), "D": (384, 512, 1024, 2048)},
    ),
    _f(
        "rd_logsumexp_normalize",
        "reduction_scan",
        "logsumexp over dim 1 subtracted from the input, then a row-wise max sweep",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.lse_bias = nn.Parameter(torch.zeros(D))
self.lse_scale = nn.Parameter(torch.ones(D))
""",
        """
lse = torch.logsumexp(x, dim=1, keepdim=True)
h = x - lse
h = h * self.lse_scale + self.lse_bias
return torch.cummax(h, dim=1).values
""",
        values={"N": (4, 8), "S": (256, 512, 1024), "D": (256, 512)},
    ),
    _f(
        "rd_sum_mean_broadcast",
        "reduction_scan",
        "sum over dim 1 times the mean over dim 2, log-compressed and softened",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.bcast_eps = 1e-6
self.bcast_gain = nn.Parameter(torch.ones(1, 1, D))
""",
        """
s = torch.sum(x, dim=1, keepdim=True)
m = torch.mean(x, dim=2, keepdim=True)
h = torch.log1p(torch.abs(s * m))
return torch.softmax(h * self.bcast_gain, dim=1) + self.bcast_eps
""",
        values={"N": (4, 8, 16), "S": (256, 512), "D": (128, 256, 512)},
    ),
    _f(
        "rd_amax_amin_normalize",
        "reduction_scan",
        "amax and amin over dim 2, min-max normalize, then shift",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.range_shift = nn.Parameter(torch.zeros(1, 1, D))
""",
        """
hi = torch.amax(x, dim=2, keepdim=True)
lo = torch.amin(x, dim=2, keepdim=True)
h = (x - lo) / (hi - lo + 1e-5)
return h + self.range_shift
""",
        values={"N": (4, 8, 16), "S": (256, 512), "D": (128, 256)},
    ),
    _f(
        "rd_cumsum_dim1_scale",
        "reduction_scan",
        "cumulative sum over dim 1, then a learned scale and a cumulative mean",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.scan_scale = nn.Parameter(torch.ones(1, S, 1) * <<SCALE>>)
""",
        """
h = torch.cumsum(x, dim=1)
h = h * self.scan_scale
return h / (torch.arange(1, S + 1, device=x.device).reshape(1, S, 1))
""",
        values={"N": (4, 8, 16), "S": (512, 1024), "D": (128, 256), "SCALE": (0.5, 1.5, 2.0)},
    ),
    _f(
        "rd_cumprod_dim2_log1p",
        "reduction_scan",
        "cumulative product over dim 2 on a rectified input, log1p, then a row shift",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.rand(B, S, D) + 0.5]",
        """
self.prod_eps = 1e-4
self.prod_scale = nn.Parameter(torch.ones(S, 1))
""",
        """
h = torch.log1p(torch.cumprod(x, dim=2) + self.prod_eps)
h = h - torch.mean(h, dim=2, keepdim=True)
return h * self.prod_scale
""",
        values={"N": (4, 8, 16), "S": (128, 256), "D": (128, 256)},
    ),
    _f(
        "rd_topk_gather_sum",
        "reduction_scan",
        "top-k values over dim 1 scattered back with gather and summed",
        """
B = <<N>>
S = <<S>>
D = <<D>>
K = <<K>>
""",
        "[torch.randn(B, S, D)]",
        """
self.take_k = <<K>>
self.scatter_eps = 1e-3
""",
        """
vals, idx = torch.topk(x, self.take_k, dim=1)
dense = torch.zeros_like(x).scatter_(1, idx, vals)
return torch.sum(dense + self.scatter_eps, dim=1)
""",
        values={"N": (4, 8), "S": (256, 512, 1024), "D": (64, 128, 256), "K": (8, 16, 32)},
    ),
    _f(
        "rd_max_var_cat",
        "reduction_scan",
        "unbiased variance over dim 1 concatenated with the mean absolute deviation",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.cat_eps = 1e-5
""",
        """
vr = torch.var(x, dim=1, unbiased=True, keepdim=True)
centre = torch.median(x, dim=1, keepdim=True).values
mad = torch.mean(torch.abs(x - centre), dim=1, keepdim=True)
return torch.cat([vr, mad + self.cat_eps], dim=-1)
""",
        values={"N": (4, 8, 16), "S": (256, 512), "D": (128, 256)},
    ),
    _f(
        "rd_median_diff_tail",
        "reduction_scan",
        "median over dim 1, subtract it, then mean absolute of the tail",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.median_eps = 1e-6
""",
        """
med = torch.median(x, dim=1, keepdim=True).values
h = x - med
return torch.mean(torch.abs(h[:, S // 2 :, :]), dim=1) + self.median_eps
""",
        values={"N": (4, 8, 16), "S": (256, 384, 512), "D": (64, 128)},
    ),
    _f(
        "rd_norm_l1_l2_mix",
        "reduction_scan",
        "L1 norm over dim 1 and L2 norm over dim 2, mixed and broadcast",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.mix_ratio = 0.35
""",
        """
l1 = torch.linalg.vector_norm(x, ord=1, dim=1, keepdim=True)
l2 = torch.linalg.vector_norm(x, ord=2, dim=2, keepdim=True)
return l1 * self.mix_ratio + l2
""",
        values={"N": (4, 8, 16), "S": (256, 512), "D": (128, 256)},
    ),
    _f(
        "rd_std_correction_scale",
        "reduction_scan",
        "standard deviation over dim 2 with a constant floor, then a tanh rescale",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.std_gain = nn.Parameter(torch.ones(1, S, 1))
self.std_bias = nn.Parameter(torch.zeros(1, S, 1))
""",
        """
sd = torch.std(x, dim=2, unbiased=True, keepdim=True)
sd = torch.maximum(sd, torch.zeros_like(sd) + 1e-3)
return torch.tanh(sd * self.std_gain) + self.std_bias
""",
        values={"N": (4, 8, 16), "S": (128, 256, 512), "D": (128, 256)},
    ),
    _f(
        "rd_logcumsumexp_gate",
        "reduction_scan",
        "log-cumsum-exp over dim 1 multiplied by a sigmoid gate",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.gate_logits = nn.Parameter(torch.zeros(1, 1, D))
""",
        """
h = torch.logcumsumexp(x, dim=1)
return h * torch.sigmoid(self.gate_logits)
""",
        values={"N": (4, 8, 16), "S": (256, 512), "D": (128, 256)},
    ),
    _f(
        "rd_kthvalue_values_norm",
        "reduction_scan",
        "k-th smallest value over dim 2, then an L2 normalization over dim 1",
        """
B = <<N>>
S = <<S>>
D = <<D>>
K = <<K>>
""",
        "[torch.randn(B, S, D)]",
        """
self.order_k = <<K>>
self.order_eps = 1e-6
""",
        """
v = torch.kthvalue(x, self.order_k, dim=2, keepdim=True).values
den = torch.linalg.vector_norm(v, ord=2, dim=1, keepdim=True) + self.order_eps
return v / den
""",
        values={"N": (4, 8, 16), "S": (128, 256), "D": (128, 256), "K": (5, 9, 17)},
    ),
    # ---------------- layout, permutations and odd tails (12) ----------------
    _f(
        "ly_transpose_contiguous_bias",
        "layout_odd_tail",
        "transpose two axes, contiguous copy, then a 1x1 convolution bias",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.perm_bias = nn.Parameter(torch.zeros(D, S))
""",
        """
h = x.transpose(1, 2).contiguous()
h = h * (1.0 + self.perm_bias)
return h
""",
        values={"N": (4, 8, 16), "S": (512, 1024), "D": (256, 512)},
    ),
    _f(
        "ly_reshape_odd97_linear",
        "layout_odd_tail",
        "flatten an odd 97-wide tail, project, reshape back, then a row cumsum",
        """
B = <<N>>
S = <<S>>
D = 97
HID = <<HID>>
""",
        "[torch.randn(B, S, D)]",
        """
self.tail_proj = nn.Linear(D, HID, bias=True)
""",
        """
h = x.reshape(B * S, D)
h = self.tail_proj(h)
h = h.reshape(B, S, HID)
return torch.cumsum(h, dim=1)
""",
        values={"N": (4, 8, 16), "S": (256, 384, 512), "HID": (128, 256)},
    ),
    _f(
        "ly_permute_oddtail_topk",
        "layout_odd_tail",
        "permute (0, 2, 1) on a 1003-wide tail, keep the top 64, permute back",
        """
B = <<N>>
S = <<S>>
D = 1003
""",
        "[torch.randn(B, S, D)]",
        """
self.perm_k = 64
self.perm_eps = 1e-6
""",
        """
h = x.permute(0, 2, 1)
vals, idx = torch.topk(h, self.perm_k, dim=-1)
h = torch.zeros_like(h).scatter_(-1, idx, vals)
h = h.permute(0, 2, 1).contiguous()
return h + self.perm_eps
""",
        values={"N": (2, 4), "S": (96, 128, 192, 256, 320)},
    ),
    _f(
        "ly_unfold_5x5_proj_gate",
        "layout_odd_tail",
        "unfold 5x5 patches, project and gate them, fold back and activate",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
OUT = <<OUT>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.patch_proj = nn.Linear(C * 25, OUT, bias=True)
self.patch_gate = nn.Linear(C * 25, OUT, bias=False)
""",
        """
cols = F.unfold(x, kernel_size=5, padding=2).transpose(1, 2)
h = self.patch_proj(cols) * torch.sigmoid(self.patch_gate(cols))
h = h.transpose(1, 2).reshape(N, OUT, H, W)
return F.silu(h)
""",
        values={**_SHAPE_2D, "C": (8, 16, 32), "OUT": (16, 32)},
    ),
    _f(
        "ly_split_cat_channels",
        "layout_odd_tail",
        "split the channel axis in three uneven parts, gate each, then a row softmax",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.split_proj = nn.Conv2d(C, C, 1, bias=False)
""",
        """
a, b, c = torch.split(x, [C // 4, C // 4, C - C // 2], dim=1)
h = torch.cat([F.relu(a), torch.tanh(b), torch.sigmoid(c) * c], dim=1)
h = self.split_proj(h - h.mean(dim=1, keepdim=True))
return torch.softmax(h, dim=1)
""",
        values={**_SHAPE_2D, "C": (32, 64, 128)},
    ),
    _f(
        "ly_chunk3_dim2_sum_stack",
        "layout_odd_tail",
        "chunk the last axis in three, reduce each chunk, average the stacked sums",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.chunk_eps = 1e-6
""",
        """
parts = torch.chunk(x, 3, dim=2)
sums = [torch.sum(p, dim=2, keepdim=True) for p in parts]
stacked = torch.cat(sums, dim=2)
return torch.mean(stacked, dim=2, keepdim=True) + self.chunk_eps
""",
        values={"N": (4, 8, 16), "S": (256, 512), "D": (126, 255, 384)},
    ),
    _f(
        "ly_flatten_odd_linear_reshape",
        "layout_odd_tail",
        "flatten an odd 1003 tail, project to 97, GELU, reshape",
        """
B = <<N>>
D = 1003
HID = 97
""",
        "[torch.randn(B, D)]",
        """
self.flat_proj = nn.Linear(D, HID, bias=False)
self.flat_bias = nn.Parameter(torch.zeros(HID))
""",
        """
h = self.flat_proj(x.reshape(B, D)) + self.flat_bias
h = F.gelu(h)
return h.reshape(B, 1, HID)
""",
        values={"N": (64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072)},
    ),
    _f(
        "ly_narrow_pad_cat",
        "layout_odd_tail",
        "narrow a dim, circular-pad it back, then average it with the original",
        """
B = <<N>>
S = <<S>>
D = <<D>>
""",
        "[torch.randn(B, S, D)]",
        """
self.row_proj = nn.Linear(2 * D, D, bias=True)
""",
        """
core = x.narrow(1, 2, S - 4)
core = F.pad(core, (0, 0, 2, 2), mode="circular")
h = torch.cat([x, core], dim=-1)
return (self.row_proj(h) + x) * 0.5
""",
        values={"N": (4, 8, 16), "S": (128, 192, 256), "D": (128, 192)},
    ),
    _f(
        "ly_repeat_interleave_odd",
        "layout_odd_tail",
        "repeat-interleave the channel axis by an odd factor, then normalize",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
REP = <<REP>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.repeat_norm = nn.GroupNorm(<<G>>, C * REP)
self.repeat_act = nn.SiLU()
""",
        """
h = torch.repeat_interleave(x, REP, dim=1)
h = self.repeat_norm(h)
return self.repeat_act(h)
""",
        values={**_SHAPE_2D, "C": (16, 32), "REP": (3, 5), "G": (8, 16)},
    ),
    _f(
        "ly_roll_odd_gelu_cat",
        "layout_odd_tail",
        "roll the last axis by an odd offset, add the unrolled input, concatenate",
        """
B = <<N>>
S = <<S>>
D = 97
""",
        "[torch.randn(B, S, D)]",
        """
self.roll_proj = nn.Linear(2 * D, D, bias=False)
""",
        """
rolled = torch.roll(x, shifts=<<SHIFT>>, dims=2)
h = torch.cat([x, F.gelu(rolled + x)], dim=-1)
return self.roll_proj(h)
""",
        values={"N": (4, 8, 16), "S": (192, 256, 384, 512), "SHIFT": (1, 13, 47)},
    ),
    _f(
        "ly_heads_rope_free_view",
        "layout_odd_tail",
        "view into 97-element heads, transpose, cumulative max within each head, flatten back",
        """
B = <<N>>
R = <<R>>
H = 97
S = <<S>>
""",
        "[torch.randn(B, S, R * H)]",
        """
self.head_ramp = nn.Parameter(torch.linspace(0.5, 1.5, R).reshape(1, R, 1, 1))
""",
        """
h = x.view(B, S, R, H).transpose(1, 2)
h = h * self.head_ramp
h = torch.cummax(h, dim=-1).values
return h.transpose(1, 2).contiguous().view(B, S, R * H)
""",
        values={"N": (2, 4), "S": (192, 256, 384, 512), "R": (2, 4)},
    ),
    _f(
        "ly_pixel_shuffle_conv",
        "layout_odd_tail",
        "pixel-shuffle to a 3x upsampled map, convolve, then pixel-unshuffle back",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.shuffle_conv = nn.Conv2d(C // 9, C // 9, 3, padding=1, bias=False)
self.shuffle_norm = nn.BatchNorm2d(C // 9)
""",
        """
h = F.pixel_shuffle(x, 3)
h = self.shuffle_conv(h)
h = self.shuffle_norm(h)
return F.pixel_unshuffle(h, 3)
""",
        values={"N": (2, 4), "H": (32, 64), "W": (32, 64), "C": (18, 36, 72)},
    ),
    # ---------------- compute / GEMM (10) ----------------
    _f(
        "ge_matmul_bias_tall_skinny",
        "compute_gemm",
        "tall-skinny matmul with an odd axis, bias, then a 1-D average-pool",
        """
M = <<M>>
K = <<K>>
N = <<N>>
""",
        "[torch.randn(M, K), torch.randn(K, N)]",
        """
self.gemm_bias = nn.Parameter(torch.zeros(N))
self.gemm_gain = nn.Parameter(torch.ones(M, 1))
""",
        """
h = torch.matmul(x, w) + self.gemm_bias
h = h * self.gemm_gain
return F.avg_pool1d(h.unsqueeze(0), 3, stride=1, padding=1).squeeze(0)
""",
        forward_params=("x", "w"),
        values={**_GEMM_SLOTS},
    ),
    _f(
        "ge_baddbmm_alpha_beta",
        "compute_gemm",
        "batched addmm with alpha and beta scaling, then a column RMS norm",
        """
B = <<B>>
M = <<M>>
K = <<K>>
N = <<N>>
""",
        "[torch.randn(B, M, K), torch.randn(B, K, N)]",
        """
self.bb_alpha = 0.75
self.bb_beta = 0.25
""",
        """
h = torch.baddbmm(x.new_zeros(B, M, N), x, w, alpha=self.bb_alpha, beta=self.bb_beta)
rms = torch.rsqrt(h.pow(2).mean(dim=1, keepdim=True) + 1e-6)
return h * rms
""",
        forward_params=("x", "w"),
        values={"B": (4, 8), "M": (256, 512), "K": (97, 389), "N": (128, 256)},
    ),
    _f(
        "ge_bmm_transposed",
        "compute_gemm",
        "batched matmul against a transposed operand, centred and scaled",
        """
B = <<B>>
M = <<M>>
K = <<K>>
N = <<N>>
""",
        "[torch.randn(B, M, K), torch.randn(B, N, K)]",
        """
self.bmm_scale = <<SCALE>>
self.bmm_bias = nn.Parameter(torch.zeros(N))
""",
        """
h = torch.bmm(x, w.transpose(1, 2))
h = h - h.mean(dim=1, keepdim=True)
return h * self.bmm_scale + self.bmm_bias
""",
        forward_params=("x", "w"),
        values={"B": (4, 8, 16), "M": (128, 256), "K": (97, 129), "N": (128, 256), "SCALE": (0.5, 1.0)},
    ),
    _f(
        "ge_addmm_gelu_norm",
        "compute_gemm",
        "addmm with a tall odd first axis, then LeakyReLU and a column RMS norm",
        """
M = <<M>>
K = <<K>>
N = <<N>>
""",
        "[torch.randn(M, K), torch.randn(K, N), torch.randn(M, N)]",
        """
self.am_alpha = 0.9
self.am_beta = 0.4
""",
        """
h = torch.addmm(bias, x, w, alpha=self.am_alpha, beta=self.am_beta)
h = F.leaky_relu(h, negative_slope=0.2)
rms = torch.rsqrt(h.pow(2).mean(dim=0, keepdim=True) + 1e-6)
return h * rms
""",
        forward_params=("x", "w", "bias"),
        values={**_GEMM_SLOTS},
    ),
    _f(
        "ge_einsum_qk",
        "compute_gemm",
        "cosine attention logits with learned position bias",
        """
B = <<B>>
H = <<H>>
Q = <<Q>>
D = <<D>>
""",
        "[torch.randn(B, H, Q, D), torch.randn(B, H, Q, D)]",
        """
self.qk_scale = 0.125
self.qk_bias = nn.Parameter(torch.zeros(Q, Q))
""",
        """
queries = F.normalize(x, dim=-1)
keys = F.normalize(k, dim=-1)
scores = torch.einsum("bhqd,bhkd->bhqk", queries, keys)
scores = scores * self.qk_scale
return scores + self.qk_bias
""",
        forward_params=("x", "k"),
        values={"B": (2, 4), "H": (4, 8), "Q": (512, 1024), "D": (97, 128)},
    ),
    _f(
        "ge_matmul_chain3",
        "compute_gemm",
        "three chained matmuls with SiLU and a row-wise L2 normalisation",
        """
M = <<M>>
K = <<K>>
N = <<N>>
P = <<P>>
""",
        "[torch.randn(M, K)]",
        """
self.chain_w1 = nn.Parameter(torch.randn(K, N) * 0.02)
self.chain_w2 = nn.Parameter(torch.randn(N, P) * 0.02)
self.chain_w3 = nn.Parameter(torch.randn(P, K) * 0.02)
""",
        """
h = F.silu(torch.matmul(x, self.chain_w1))
h = torch.matmul(h, self.chain_w2)
h = torch.matmul(h, self.chain_w3)
return h / (torch.linalg.vector_norm(h, ord=2, dim=1, keepdim=True) + 1e-6)
""",
        values={"M": (1024, 2048), "K": (97, 389), "N": (512, 768), "P": (128, 256)},
    ),
    _f(
        "ge_linear_tall_skinny_gelu",
        "compute_gemm",
        "linear projection with an odd input width, GELU, then a bias",
        """
M = <<M>>
K = <<K>>
N = <<N>>
""",
        "[torch.randn(M, K)]",
        """
self.ts_proj = nn.Linear(K, N, bias=False)
self.ts_bias = nn.Parameter(torch.zeros(N))
self.ts_scale = nn.Parameter(torch.ones(N))
""",
        """
h = F.gelu(self.ts_proj(x)) + self.ts_bias
return h * self.ts_scale
""",
        values={**_GEMM_SLOTS},
    ),
    _f(
        "ge_conv1x1_as_gemm",
        "compute_gemm",
        "1x1 convolution on a flattened map, GELU, then a channel mean subtraction",
        """
N = <<N>>
C = <<C>>
H = <<H>>
W = <<W>>
CO = <<CO>>
""",
        "[torch.randn(N, C, H, W)]",
        """
self.gemm_conv1 = nn.Conv2d(C, CO, 1, bias=False)
self.gemm_bn = nn.BatchNorm2d(CO)
""",
        """
h = F.gelu(self.gemm_bn(self.gemm_conv1(x)))
return h - h.mean(dim=1, keepdim=True)
""",
        values={**_SHAPE_2D, "C": (64, 128), "CO": (128, 256)},
    ),
    _f(
        "ge_attention_causal_gate",
        "compute_gemm",
        "causal-masked attention with a learned output projection and a residual",
        """
B = <<B>>
H = <<H>>
Q = <<Q>>
D = 64
""",
        "[torch.randn(B, H, Q, D)]",
        """
self.attn_q = nn.Linear(D, D, bias=False)
self.attn_k = nn.Linear(D, D, bias=False)
self.attn_v = nn.Linear(D, D, bias=False)
self.attn_o = nn.Linear(D, D, bias=True)
""",
        """
q = self.attn_q(x)
k = self.attn_k(x)
v = self.attn_v(x)
mask = torch.tril(torch.ones(Q, Q, dtype=torch.bool))
scores = torch.matmul(q, k.transpose(-1, -2)) * (D ** -0.5)
scores = scores.masked_fill(~mask, float("-inf"))
weights = torch.softmax(scores, dim=-1)
return self.attn_o(torch.matmul(weights, v)) + x
""",
        values={"B": (2, 4), "H": (2, 4, 8), "Q": (256, 384, 512)},
    ),
    _f(
        "ge_einsum_odd_k_mix",
        "compute_gemm",
        "einsum over an odd 1003 axis, sigmoid-gated by a second contraction, then RMS-normalised",
        """
B = <<B>>
K = 1003
N = <<N>>
""",
        "[torch.randn(B, 4, K)]",
        """
self.mix_weight = nn.Parameter(torch.randn(K, N) * 0.02)
self.mix_gate = nn.Parameter(torch.randn(K, N) * 0.02)
self.mix_norm = nn.LayerNorm(N)
""",
        """
value = torch.einsum("bmk,kn->bmn", x, self.mix_weight)
gate = torch.sigmoid(torch.einsum("bmk,kn->bmn", x, self.mix_gate))
return self.mix_norm(value * gate)
""",
        values={"B": (2, 4, 8), "N": (97, 128, 256, 448)},
    ),
)


DEV_FAMILIES: tuple[Family, ...] = (
    # ---------------- memory-bound fusion (12) ----------------
    _f(
        "dmb_conv_bn_silu_cat_res",
        "memory_bound",
        "3x3 conv -> BatchNorm -> SiLU concatenated with the input, then a 1x1 projection",
        """
N = 4
C = 32
H = 52
W = 52
""",
        "[torch.randn(N, C, H, W)]",
        """
self.cat_conv3 = nn.Conv2d(C, C, 3, padding=1, bias=False)
self.cat_bn = nn.BatchNorm2d(C)
self.cat_proj1 = nn.Conv2d(2 * C, C, 1, bias=True)
""",
        """
branch = self.cat_conv3(x)
branch = self.cat_bn(branch)
branch = F.silu(branch)
joined = torch.cat([x, branch], dim=1)
return self.cat_proj1(joined)
""",
        n_variants=1,
    ),
    _f(
        "dmb_gelu_conv1x1_bias_res",
        "memory_bound",
        "1x1 conv -> GELU -> 3x3 grouped conv -> bias -> scaled residual",
        """
N = 4
C = 56
H = 44
W = 44
""",
        "[torch.randn(N, C, H, W)]",
        """
self.pre_gelu_conv1 = nn.Conv2d(C, C, 1, bias=False)
self.pre_gelu_bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.post_gelu_dw = nn.Conv2d(C, C, 3, padding=1, groups=8, bias=False)
""",
        """
skip = x
h = F.gelu(self.pre_gelu_conv1(x))
h = self.post_gelu_dw(h)
h = h + self.pre_gelu_bias
return h + skip * 0.25
""",
        n_variants=1,
    ),
    _f(
        "dmb_dwconv_ln_tanh_pw",
        "memory_bound",
        "9x9 depthwise -> bias -> BatchNorm -> Mish -> 1x1 pointwise",
        """
N = 8
C = 48
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.dwn_conv5 = nn.Conv2d(C, C, 9, padding=4, groups=C, bias=True)
self.dwn_bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.dwn_norm = nn.BatchNorm2d(C)
self.dwn_conv3 = nn.Conv2d(C, C, 1, bias=False)
""",
        """
h = self.dwn_conv5(x)
h = h + self.dwn_bias
h = self.dwn_norm(h)
h = F.mish(h)
return self.dwn_conv3(h) * 0.5
""",
        n_variants=1,
    ),
    _f(
        "dmb_rmsnorm_swiglu_res",
        "memory_bound",
        "RMSNorm, gated projection and residual with token-dependent mixing",
        """
B = 3
S = 384
D = 768
HID = 1536
""",
        "[torch.randn(B, S, D)]",
        """
self.mlp_norm = nn.RMSNorm(D)
self.mlp_gate = nn.Linear(D, HID, bias=True)
self.mlp_value = nn.Linear(D, HID, bias=False)
self.mlp_down = nn.Linear(HID, D, bias=False)
""",
        """
features = self.mlp_norm(x)
gate = self.mlp_gate(features)
update = self.mlp_down(F.silu(gate) * self.mlp_value(features))
return torch.lerp(x, update, gate.mean(dim=-1, keepdim=True).sigmoid())
""",
        n_variants=1,
    ),
    _f(
        "dmb_upconv_dw_silu_pw",
        "memory_bound",
        "transposed conv -> depthwise 3x3 -> SiLU -> 1x1 projection -> residual",
        """
N = 2
C = 64
CO = 32
H = 24
W = 24
""",
        "[torch.randn(N, C, H, W)]",
        """
self.dec_upconv = nn.ConvTranspose2d(C, CO, 4, stride=2, padding=1, bias=False)
self.dec_dw = nn.Conv2d(CO, CO, 3, padding=1, groups=CO, bias=True)
self.dec_pw = nn.Conv2d(CO, CO, 1, bias=False)
""",
        """
skip = self.dec_upconv(x)
h = self.dec_dw(skip)
h = F.silu(h)
h = self.dec_pw(h)
return h + skip
""",
        n_variants=1,
    ),
    _f(
        "dmb_ln_gelu_bias_mul_res",
        "memory_bound",
        "GroupNorm -> Linear -> SiLU -> Linear -> per-feature scale and shift",
        """
B = 1024
D = 640
HID = 1280
""",
        "[torch.randn(B, D)]",
        """
self.mix_ln = nn.LayerNorm(D)
self.mix_up = nn.Linear(D, HID, bias=False)
self.mix_down = nn.Linear(HID, D, bias=True)
self.mix_gain = nn.Parameter(torch.ones(D))
""",
        """
h = self.mix_ln(x)
h = F.silu(self.mix_up(h))
h = self.mix_down(h)
return h * self.mix_gain - h.mean(dim=-1, keepdim=True)
""",
        n_variants=1,
    ),
    _f(
        "dmb_stride2_bn_gelu_pool",
        "memory_bound",
        "stride-2 3x3 conv -> LayerNorm -> Mish -> 1x1 conv -> residual",
        """
N = 4
C = 40
M = 80
H = 64
W = 64
""",
        "[torch.randn(N, C, H, W)]",
        """
self.stage_conv = nn.Conv2d(C, M, 3, stride=2, padding=1, bias=False)
self.stage_norm = nn.GroupNorm(10, M)
self.stage_proj = nn.Conv2d(M, M, 1, bias=True)
self.stage_skip = nn.Conv2d(C, M, 1, stride=2, bias=False)
""",
        """
h = self.stage_conv(x)
h = self.stage_norm(h)
h = F.mish(h)
h = self.stage_proj(h)
return h + self.stage_skip(x)
""",
        n_variants=1,
    ),
    _f(
        "dmb_conv_mish_gn_res",
        "memory_bound",
        "7x7 grouped conv -> SiLU -> 1x1 projection -> bias -> scaled residual",
        """
N = 4
C = 72
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.body_conv = nn.Conv2d(C, C, 7, padding=3, groups=9, bias=True)
self.body_bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.body_tail = nn.Conv2d(C, C, 1, bias=False)
""",
        """
skip = x
h = self.body_tail(F.silu(self.body_conv(x)) + self.body_bias)
return h * 0.5 + skip
""",
        n_variants=1,
    ),
    _f(
        "dmb_bn_conv_leaky_hardswish",
        "memory_bound",
        "LayerNorm over channels -> 3x3 conv -> SiLU -> 1x1 conv -> residual",
        """
N = 8
C = 44
CO = 88
H = 36
W = 36
""",
        "[torch.randn(N, C, H, W)]",
        """
self.front_ln = nn.GroupNorm(4, C)
self.front_conv3 = nn.Conv2d(C, CO, 3, padding=1, bias=False)
self.front_conv1 = nn.Conv2d(CO, CO, 1, bias=True)
self.front_skip = nn.Conv2d(C, CO, 1, bias=False)
""",
        """
h = self.front_ln(x)
h = self.front_conv3(h)
h = F.silu(h)
h = self.front_conv1(h)
return h + self.front_skip(x)
""",
        n_variants=1,
    ),
    _f(
        "dmb_two_branch_dw_sum",
        "memory_bound",
        "3x3 and 5x5 depthwise branches summed, then a 1x1 projection and SiLU",
        """
N = 4
C = 44
H = 48
W = 48
""",
        "[torch.randn(N, C, H, W)]",
        """
self.branch_dw3 = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
self.branch_dw5 = nn.Conv2d(C, C, 5, padding=2, groups=C, bias=False)
self.branch_proj = nn.Conv2d(C, C, 1, bias=True)
""",
        """
left = F.relu(self.branch_dw3(x))
right = self.branch_dw5(x)
h = left + right
h = self.branch_proj(h)
return F.silu(h)
""",
        n_variants=1,
    ),
    _f(
        "dmb_norm_tanh_gate_sigmoid",
        "memory_bound",
        "RMSNorm -> Linear -> Tanh multiplied by a sigmoid gate of the raw input",
        """
B = 1536
D = 896
HID = 896
""",
        "[torch.randn(B, D)]",
        """
self.gate_norm = nn.RMSNorm(D)
self.gate_up = nn.Linear(D, HID, bias=True)
self.gate_side = nn.Linear(D, HID, bias=False)
""",
        """
h = torch.tanh(self.gate_up(self.gate_norm(x)))
return h * torch.sigmoid(self.gate_side(x))
""",
        n_variants=1,
    ),
    _f(
        "dmb_conv_leaky_pool_gn_silu",
        "memory_bound",
        "3x3 conv -> LeakyReLU -> 2x2 max pool -> GroupNorm -> SiLU",
        """
N = 8
C = 24
M = 96
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.tail_conv = nn.Conv2d(C, M, 3, padding=1, bias=True)
self.tail_pool = nn.MaxPool2d(2)
self.tail_norm = nn.GroupNorm(8, M)
""",
        """
h = self.tail_conv(x)
h = F.leaky_relu(h, negative_slope=0.02)
h = self.tail_pool(h)
h = self.tail_norm(h)
return F.silu(h)
""",
        n_variants=1,
    ),
    # ---------------- reductions and scans (12) ----------------
    _f(
        "drd_softmax_dim1_gate",
        "reduction_scan",
        "softmax over dim 1 pooled over rows with learned sigmoid gates and a column bias",
        """
B = 8
S = 384
D = 320
""",
        "[torch.randn(B, S, D)]",
        """
self.row_gate = nn.Parameter(torch.ones(B, S, 1))
self.col_bias = nn.Parameter(torch.zeros(D))
""",
        """
prob = torch.softmax(x, dim=1)
weighted = prob * self.row_gate.sigmoid()
return weighted.sum(dim=1) + self.col_bias
""",
        n_variants=1,
    ),
    _f(
        "drd_mean_shift_l2_norm",
        "reduction_scan",
        "mean over dim 1 subtracted, then an L2 norm over dim 2",
        """
B = 8
S = 512
D = 256
""",
        "[torch.randn(B, S, D)]",
        """
self.centering_eps = 1e-6
""",
        """
centre = torch.mean(x, dim=1, keepdim=True)
shifted = x - centre
normed = torch.linalg.vector_norm(shifted, ord=2, dim=2, keepdim=True)
return normed / (S ** 0.5) + self.centering_eps
""",
        n_variants=1,
    ),
    _f(
        "drd_cumsum_scale_bias",
        "reduction_scan",
        "affine transform of the prefix mean squared energy",
        """
B = 8
S = 192
D = 384
""",
        "[torch.randn(B, S, D)]",
        """
self.scan_gain = nn.Parameter(torch.ones(D) * 0.5)
self.scan_bias = nn.Parameter(torch.zeros(D))
""",
        """
counts = torch.arange(1, D + 1, device=x.device)
h = x.square().cumsum(dim=-1) / counts
return h * self.scan_gain + self.scan_bias
""",
        n_variants=1,
    ),
    _f(
        "drd_max_then_layernorm",
        "reduction_scan",
        "minimum over dim 1 then a RMS norm over the reduced axis",
        """
B = 8
S = 256
D = 192
""",
        "[torch.randn(B, S, D)]",
        """
self.reduce_norm = nn.RMSNorm(D)
""",
        """
h = torch.min(x, dim=1).values
return self.reduce_norm(h)
""",
        n_variants=1,
    ),
    _f(
        "drd_logsumexp_neg_exp",
        "reduction_scan",
        "softmax over dim 1 divided by its own logsumexp, then a column bias",
        """
B = 8
S = 320
D = 224
""",
        "[torch.randn(B, S, D)]",
        """
self.lse_eps = 1e-6
self.lse_bias = nn.Parameter(torch.zeros(D))
""",
        """
prob = torch.softmax(x, dim=1)
lse = torch.logsumexp(x, dim=1, keepdim=True)
h = prob / (lse + self.lse_eps)
return h - h.mean(dim=1, keepdim=True) + self.lse_bias
""",
        n_variants=1,
    ),
    _f(
        "drd_var_pow_over_mean",
        "reduction_scan",
        "variance over dim 2 raised to a learned power and divided by the mean",
        """
B = 8
S = 288
D = 128
""",
        "[torch.randn(B, S, D) ** 2]",
        """
self.var_eps = 1e-4
self.var_power = nn.Parameter(torch.ones(1) * 1.5)
""",
        """
var = torch.var(x, dim=2, unbiased=False, keepdim=True)
mean = torch.mean(x, dim=1, keepdim=True)
powered = torch.pow(var.abs() + self.var_eps, torch.sigmoid(self.var_power))
return powered / (mean + self.var_eps)
""",
        n_variants=1,
    ),
    _f(
        "drd_topk_weighted_sum",
        "reduction_scan",
        "top-k over dim 2 weighted by a learned ramp and summed",
        """
B = 8
S = 256
D = 256
K = 24
""",
        "[torch.randn(B, S, D)]",
        """
self.topk_count = K
self.topk_weights = nn.Parameter(torch.linspace(1.0, 0.1, K))
""",
        """
vals, _ = torch.topk(x, self.topk_count, dim=2)
weighted = vals * self.topk_weights
return torch.sum(weighted, dim=2)
""",
        n_variants=1,
    ),
    _f(
        "drd_logcumsumexp_clamp_std",
        "reduction_scan",
        "log-cumsum-exp over dim 1, clamped, then a mean over the sequence",
        """
B = 8
S = 352
D = 192
""",
        "[torch.randn(B, S, D)]",
        """
self.clamp_eps = 1e-6
""",
        """
h = torch.logcumsumexp(x, dim=1)
h = torch.clamp(h, min=-5.0, max=5.0)
return torch.mean(h, dim=1, keepdim=True) + self.clamp_eps
""",
        n_variants=1,
    ),
    _f(
        "drd_sum_over_amax_softmax",
        "reduction_scan",
        "sum over dim 2 divided by the amax over dim 1, then a softmax",
        """
B = 8
S = 416
D = 144
""",
        "[torch.rand(B, S, D) + 0.1]",
        """
self.ratio_eps = 1e-5
""",
        """
total = torch.sum(x, dim=2, keepdim=True)
peak = torch.amax(x, dim=1, keepdim=True)
log_ratio = torch.log(total + self.ratio_eps) - torch.log(peak)
return torch.softmax(log_ratio, dim=1)
""",
        n_variants=1,
    ),
    _f(
        "drd_std_gain_bias",
        "reduction_scan",
        "root-mean-square over dim 1 with a per-column bias and gain",
        """
B = 8
S = 576
D = 208
""",
        "[torch.randn(B, S, D)]",
        """
self.std_gain = nn.Parameter(torch.ones(D))
self.std_bias = nn.Parameter(torch.zeros(D))
""",
        """
rms = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-6)
return torch.tanh(rms * self.std_gain) + self.std_bias
""",
        n_variants=1,
    ),
    _f(
        "drd_softmax_rowsum_sub",
        "reduction_scan",
        "softmax over dim 2 raised to a learned temperature, then a row bias",
        """
B = 8
S = 384
D = 288
""",
        "[torch.randn(B, S, D)]",
        """
self.sub_eps = 1e-6
self.sub_temp = nn.Parameter(torch.ones(D))
""",
        """
prob = torch.softmax(x, dim=2)
prob = torch.pow(prob + self.sub_eps, torch.sigmoid(self.sub_temp))
return prob - prob.mean(dim=2, keepdim=True)
""",
        n_variants=1,
    ),
    _f(
        "drd_cumsum_softmax_axis",
        "reduction_scan",
        "cumulative product over dim 1 followed by a log-softmax over the same axis",
        """
B = 8
S = 448
D = 160
""",
        "[torch.randn(B, S, D)]",
        """
self.scan_temperature = 1.5
""",
        """
h = torch.cumsum(torch.log1p(torch.abs(x)), dim=1)
return torch.log_softmax(h / self.scan_temperature, dim=1)
""",
        n_variants=1,
    ),
    # ---------------- layout, permutations and odd tails (12) ----------------
    _f(
        "dly_reshape_97_norm_cumsum",
        "layout_odd_tail",
        "flatten an odd 97-wide tail, RMS-normalise, reshape back, reverse the sequence",
        """
B = 4
S = 512
D = 97
""",
        "[torch.randn(B, S, D)]",
        """
self.tail_norm = nn.RMSNorm(D)
""",
        """
h = x.reshape(B * S, D)
h = self.tail_norm(h)
h = h.reshape(B, S, D)
return torch.flip(h, dims=[1])
""",
        n_variants=1,
    ),
    _f(
        "dly_permute_1003_sort",
        "layout_odd_tail",
        "permute (0, 2, 1) on a 1003-wide tail, log1p of the absolute value, permute back",
        """
B = 2
S = 192
D = 1003
""",
        "[torch.randn(B, S, D)]",
        """
self.sort_eps = 1e-6
""",
        """
h = x.permute(0, 2, 1)
h = torch.log1p(torch.abs(h))
h = h - h.mean(dim=-1, keepdim=True)
return h.permute(0, 2, 1).contiguous() + self.sort_eps
""",
        n_variants=1,
    ),
    _f(
        "dly_project_odd_then_residual",
        "layout_odd_tail",
        "project a 193-wide odd axis to 129, sigmoid-gate it, add a residual",
        """
B = 4
S = 256
D = 193
HID = 129
""",
        "[torch.randn(B, S, D)]",
        """
self.odd_proj = nn.Linear(D, HID, bias=True)
""",
        """
h = self.odd_proj(x)
gate = torch.sigmoid(h)
return h * gate + x.mean(dim=-1, keepdim=True)
""",
        n_variants=1,
    ),
    _f(
        "dly_split_three_uneven",
        "layout_odd_tail",
        "split channels unevenly, gate each part differently, concatenate and project",
        """
N = 4
C = 96
H = 32
W = 32
""",
        "[torch.randn(N, C, H, W)]",
        """
self.split_proj = nn.Conv2d(C, C, 1, bias=True)
""",
        """
first, second = torch.split(x, [C // 3, C - C // 3], dim=1)
gated = F.gelu(first) * torch.sigmoid(first)
joined = torch.cat([gated, second], dim=1)
return self.split_proj(joined)
""",
        n_variants=1,
    ),
    _f(
        "dly_pad_odd_add_bias",
        "layout_odd_tail",
        "constant-pad a 97-wide odd tail on both sides and add a bias",
        """
B = 4
S = 320
D = 97
""",
        "[torch.randn(B, S, D)]",
        """
self.pad_bias = nn.Parameter(torch.zeros(1, 1, D + 2))
""",
        """
padded = F.pad(x, (1, 1), mode="constant", value=0.0)
return padded + self.pad_bias
""",
        n_variants=1,
    ),
    _f(
        "dly_heads_gate_softmax",
        "layout_odd_tail",
        "softmax gate across heads followed by a weighted head reduction",
        """
B = 2
S = 384
R = 4
H = 97
""",
        "[torch.randn(B, S, R * H)]",
        """
self.head_gate = nn.Parameter(torch.linspace(0.5, 1.5, R).reshape(1, R, 1, 1))
""",
        """
heads = x.unflatten(-1, (R, H)).movedim(2, 1)
logits = heads.mean(dim=-1, keepdim=True) * self.head_gate
return (heads * logits.softmax(dim=1)).sum(dim=1)
""",
        n_variants=1,
    ),
    _f(
        "dly_unfold_project_odd",
        "layout_odd_tail",
        "4x4 unfold into im2col columns, projected then softmaxed over patches",
        """
N = 4
C = 32
H = 40
W = 40
OUT = 97
""",
        "[torch.randn(N, C, H, W)]",
        """
self.cols_proj = nn.Linear(C * 16, OUT, bias=True)
self.cols_norm = nn.RMSNorm(OUT)
""",
        """
cols = F.unfold(x, kernel_size=4, padding=1).transpose(1, 2)
projected = torch.softmax(self.cols_proj(cols), dim=2)
projected = projected.transpose(1, 2).reshape(N, OUT, H - 1, W - 1)
return self.cols_norm(projected.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
""",
        n_variants=1,
    ),
    _f(
        "dly_narrow_chunk_cumsum",
        "layout_odd_tail",
        "narrow the last axis, chunk it in three, accumulate the chunks, then cumsum",
        """
B = 4
S = 288
D = 129
""",
        "[torch.randn(B, S, D)]",
        """
self.narrow_eps = 1e-6
""",
        """
core = x.narrow(2, 1, D - 1)
parts = torch.chunk(core, 3, dim=1)
accumulated = parts[0] + parts[1] + parts[2]
return torch.cumsum(accumulated, dim=1) + self.narrow_eps
""",
        n_variants=1,
    ),
    _f(
        "dly_roll_gelu_bias",
        "layout_odd_tail",
        "roll a 193-wide odd tail by an offset, GELU, then a bias",
        """
B = 4
S = 224
D = 193
""",
        "[torch.randn(B, S, D)]",
        """
self.roll_bias = nn.Parameter(torch.zeros(1, 1, D))
""",
        """
h = torch.roll(x, shifts=11, dims=2)
h = F.gelu(h)
return h + self.roll_bias
""",
        n_variants=1,
    ),
    _f(
        "dly_pixel_shuffle_dw",
        "layout_odd_tail",
        "pixel-shuffle by 3 then a depthwise 3x3 conv and a 1x1 projection",
        """
N = 2
C = 45
H = 32
W = 32
""",
        "[torch.randn(N, C, H, W)]",
        """
self.shuf_dw = nn.Conv2d(C // 9, C // 9, 3, padding=1, groups=C // 9, bias=True)
self.shuf_pw = nn.Conv2d(C // 9, C // 9, 1, bias=False)
""",
        """
h = F.pixel_shuffle(x, 3)
h = self.shuf_dw(h)
h = F.silu(h)
return self.shuf_pw(h)
""",
        n_variants=1,
    ),
    _f(
        "dly_repeat3_conv_bias",
        "layout_odd_tail",
        "repeat-interleave channels by 3 then a 3x3 conv and a per-channel bias",
        """
N = 4
C = 24
H = 48
W = 48
""",
        "[torch.randn(N, C, H, W)]",
        """
self.rep_conv = nn.Conv2d(C * 3, C, 3, padding=1, bias=False)
self.rep_bias = nn.Parameter(torch.zeros(1, C, 1, 1))
""",
        """
h = torch.repeat_interleave(x, 3, dim=1)
h = self.rep_conv(h)
return h + self.rep_bias
""",
        n_variants=1,
    ),
    _f(
        "dly_flatten_1003_softmax",
        "layout_odd_tail",
        "flatten a 1003-wide tail, project to 97, then a log-softmax over rows",
        """
B = 512
D = 1003
HID = 97
""",
        "[torch.randn(B, D)]",
        """
self.flat_proj = nn.Linear(D, HID, bias=True)
""",
        """
h = self.flat_proj(x.reshape(B, D))
return torch.log_softmax(h * 0.5, dim=1)
""",
        n_variants=1,
    ),
    # ---------------- compute / GEMM (12) ----------------
    _f(
        "dge_matmul_odd_layernorm",
        "compute_gemm",
        "matmul with an odd contraction axis followed by a LayerNorm",
        """
M = 3072
K = 97
N = 384
""",
        "[torch.randn(M, K), torch.randn(K, N)]",
        """
self.out_norm = nn.LayerNorm(N)
""",
        """
h = torch.matmul(x, w)
return self.out_norm(h)
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "dge_addmm_tall_tanh_center",
        "compute_gemm",
        "addmm with a tall first axis, then a Tanh and a layer normalisation",
        """
M = 4096
K = 1003
N = 192
""",
        "[torch.randn(M, K), torch.randn(K, N), torch.randn(M, N)]",
        """
self.add_alpha = 0.8
self.add_norm = nn.LayerNorm(N)
""",
        """
h = torch.addmm(bias, x, w, alpha=self.add_alpha, beta=1.0)
h = torch.tanh(h)
return self.add_norm(h)
""",
        forward_params=("x", "w", "bias"),
        n_variants=1,
    ),
    _f(
        "dge_bmm_odd_center",
        "compute_gemm",
        "batched matmul with an odd inner axis, median centering and per-column soft thresholding",
        """
B = 8
M = 256
K = 97
N = 192
""",
        "[torch.randn(B, M, K), torch.randn(B, K, N)]",
        """
self.threshold = nn.Parameter(torch.full((N,), 0.5))
""",
        """
product = torch.bmm(x, w)
centered = product - product.median(dim=1, keepdim=True).values
return centered.sign() * (centered.abs() - self.threshold.abs()).clamp_min(0)
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "dge_linear_odd_norm_gelu",
        "compute_gemm",
        "linear projection with an odd input width, then a LayerNorm and GELU",
        """
M = 2048
K = 389
N = 512
""",
        "[torch.randn(M, K)]",
        """
self.proj_up = nn.Linear(K, N, bias=True)
self.proj_norm = nn.LayerNorm(N)
""",
        """
h = self.proj_up(x)
h = self.proj_norm(h)
return F.gelu(h)
""",
        n_variants=1,
    ),
    _f(
        "dge_conv1x1_gelu_groupnorm",
        "compute_gemm",
        "1x1 conv over a flattened map, SiLU, then a LayerNorm over channels",
        """
N = 4
C = 96
CO = 160
H = 56
W = 56
""",
        "[torch.randn(N, C, H, W)]",
        """
self.gemm_conv = nn.Conv2d(C, CO, 1, bias=True)
self.gemm_norm = nn.GroupNorm(16, CO)
""",
        """
h = self.gemm_conv(x)
h = F.silu(h)
return torch.tanh(self.gemm_norm(h))
""",
        n_variants=1,
    ),
    _f(
        "dge_chain_mish_gate",
        "compute_gemm",
        "two chained matmuls with GELU, then a learned column scale and shift",
        """
M = 1536
K = 97
N = 640
P = 389
""",
        "[torch.randn(M, K)]",
        """
self.ch_w1 = nn.Parameter(torch.randn(K, N) * 0.02)
self.ch_w2 = nn.Parameter(torch.randn(N, P) * 0.02)
self.ch_gain = nn.Parameter(torch.ones(P))
self.ch_shift = nn.Parameter(torch.zeros(P))
""",
        """
h = F.gelu(torch.matmul(x, self.ch_w1))
h = torch.matmul(h, self.ch_w2)
return h * self.ch_gain + self.ch_shift
""",
        n_variants=1,
    ),
    _f(
        "dge_attention_scores_sigmoid",
        "compute_gemm",
        "attention scores with an odd head width passed through a sigmoid",
        """
B = 2
H = 8
Q = 384
D = 97
""",
        "[torch.randn(B, H, Q, D), torch.randn(B, H, Q, D)]",
        """
self.score_scale = 0.1
""",
        """
scores = torch.matmul(x, k.transpose(-1, -2)) * self.score_scale
return torch.sigmoid(scores)
""",
        forward_params=("x", "k"),
        n_variants=1,
    ),
    _f(
        "dge_einsum_odd_cumsum",
        "compute_gemm",
        "einsum contraction over an odd axis, then a sigmoid gate over columns",
        """
B = 4
M = 512
K = 193
N = 129
""",
        "[torch.randn(B, M, K)]",
        """
self.ein_weight = nn.Parameter(torch.randn(K, N) * 0.02)
self.ein_bias = nn.Parameter(torch.zeros(N))
""",
        """
h = torch.einsum("bmk,kn->bmn", x, self.ein_weight)
h = h + self.ein_bias
return h * torch.sigmoid(h)
""",
        n_variants=1,
    ),
    _f(
        "dge_grouped_split_matmul",
        "compute_gemm",
        "split the batch in two groups, matmul each against its own weight, concatenate",
        """
B = 4
M = 384
K = 389
N = 256
""",
        "[torch.randn(B, M, K)]",
        """
self.split_w1 = nn.Parameter(torch.randn(K, N) * 0.02)
self.split_w2 = nn.Parameter(torch.randn(K, N) * 0.02)
""",
        """
left, right = torch.chunk(x, 2, dim=0)
first = torch.matmul(left, self.split_w1)
second = torch.matmul(right, self.split_w2)
return torch.cat([first, second], dim=0)
""",
        n_variants=1,
    ),
    _f(
        "dge_matmul_gelu_colsum",
        "compute_gemm",
        "batched matmul against a shared matrix, GELU, then a sum over the batch",
        """
B = 8
M = 512
K = 97
N = 320
""",
        "[torch.randn(B, M, K), torch.randn(K, N)]",
        """
self.colsum_eps = 1e-6
""",
        """
h = torch.matmul(x, w)
h = F.gelu(h)
return torch.sum(h, dim=0) + self.colsum_eps
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "dge_tall_skinny_tanh_scale",
        "compute_gemm",
        "tall-skinny linear with an odd width, GLU gate, then a learned column scale",
        """
M = 6144
K = 97
N = 256
""",
        "[torch.randn(M, K)]",
        """
self.skinny_proj = nn.Linear(K, N, bias=True)
self.skinny_gate = nn.Linear(K, N, bias=False)
self.skinny_scale = nn.Parameter(torch.ones(N))
""",
        """
h = self.skinny_proj(x) * torch.sigmoid(self.skinny_gate(x))
return h * self.skinny_scale
""",
        n_variants=1,
    ),
    _f(
        "dge_einsum_three_operand",
        "compute_gemm",
        "einsum over three operands with odd axes, then a RMS norm over rows",
        """
B = 4
M = 256
K = 97
N = 193
P = 129
""",
        "[torch.randn(B, M, K), torch.randn(B, K, N), torch.randn(B, N, P)]",
        """
self.tri_scale = 0.5
self.tri_norm = nn.RMSNorm(P)
""",
        """
h = torch.einsum("bmk,bkn,bnp->bmp", x, a, b)
return self.tri_norm(h * self.tri_scale)
""",
        forward_params=("x", "a", "b"),
        n_variants=1,
    ),
)


LOCKED_OOD_FAMILIES: tuple[Family, ...] = (
    # ---------------- memory-bound fusion (25) ----------------
    _f(
        "obb_linear_bias_elu_res",
        "memory_bound",
        "Linear -> bias -> tanh -> Linear -> scaled residual",
        """
B = 768
D = 640
HID = 1280
""",
        "[torch.randn(B, D)]",
        """
self.fc1 = nn.Linear(D, HID, bias=False)
self.b1 = nn.Parameter(torch.zeros(HID))
self.fc2 = nn.Linear(HID, D, bias=False)
self.beta = nn.Parameter(torch.ones(1) * 0.5)
""",
        """
residual = x
h = torch.tanh(self.fc1(x) + self.b1)
h = self.fc2(h)
return h * self.beta + residual
""",
        n_variants=1,
    ),
    _f(
        "obb_convtranspose_gn_gelu_cat",
        "memory_bound",
        "transposed conv -> GroupNorm -> GELU -> channel concat and average pool",
        """
N = 4
C = 36
CO = 72
H = 28
W = 28
""",
        "[torch.randn(N, C, H, W)]",
        """
self.up = nn.ConvTranspose2d(C, CO, 4, stride=2, padding=1, bias=False)
self.norm = nn.GroupNorm(8, CO)
""",
        """
y = F.gelu(self.norm(self.up(x)))
z = F.avg_pool2d(torch.cat([y, y], dim=1), 2)
return torch.relu(z)
""",
        n_variants=1,
    ),
    _f(
        "obb_dwconv7_pwconv_gelu_bn",
        "memory_bound",
        "dw 7x7 -> pw 1x1 -> bias -> GELU -> batch norm",
        """
N = 4
C = 80
H = 48
W = 48
""",
        "[torch.randn(N, C, H, W)]",
        """
self.dw = nn.Conv2d(C, C, 7, padding=3, groups=C, bias=False)
self.pw = nn.Conv2d(C, C, 1, bias=False)
self.bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.bn = nn.BatchNorm2d(C)
""",
        """
x = self.dw(x)
x = self.pw(x) + self.bias
x = F.gelu(x)
return self.bn(x)
""",
        n_variants=1,
    ),
    _f(
        "obb_ln_linear_sigmoid_gate",
        "memory_bound",
        "LayerNorm -> Linear -> sigmoid gate multiplying the normalized input",
        """
B = 6
S = 320
D = 704
HID = 704
""",
        "[torch.randn(B, S, D)]",
        """
self.norm = nn.LayerNorm(D)
self.fc = nn.Linear(D, HID, bias=True)
""",
        """
n = self.norm(x)
g = torch.sigmoid(self.fc(n))
return n * g + x
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_bn_tanh_conv1x1_res",
        "memory_bound",
        "3x3 conv -> BN -> Tanh -> 1x1 conv -> residual",
        """
N = 8
C = 56
H = 32
W = 32
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv1 = nn.Conv2d(C, C, 3, padding=1, bias=False)
self.bn = nn.BatchNorm2d(C)
self.conv2 = nn.Conv2d(C, C, 1, bias=True)
""",
        """
residual = x
h = F.gelu(self.bn(self.conv1(x)))
h = torch.sigmoid(self.conv2(h))
return h * residual + residual
""",
        n_variants=1,
    ),
    _f(
        "obb_mlp_three_stage_gelu_skip",
        "memory_bound",
        "three-stage MLP with GELU and a residual skip",
        """
B = 1024
D = 384
H1 = 1024
H2 = 768
""",
        "[torch.randn(B, D)]",
        """
self.a = nn.Linear(D, H1, bias=True)
self.b = nn.Linear(H1, H2, bias=True)
self.c = nn.Linear(H2, D, bias=False)
""",
        """
skip = x
x = F.gelu(self.a(x))
x = F.gelu(self.b(x))
x = self.c(x)
return x + skip
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_stride2_gn_relu_bias",
        "memory_bound",
        "5x5 stride-2 conv -> GroupNorm -> ReLU -> per-channel bias",
        """
N = 4
C = 48
M = 96
H = 64
W = 64
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, M, 5, stride=2, padding=2, bias=False)
self.norm = nn.GroupNorm(12, M)
self.bias = nn.Parameter(torch.zeros(1, M, 1, 1))
""",
        """
x = self.conv(x)
x = self.norm(x)
x = F.relu(x)
return x + self.bias
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_softplus_scale_res",
        "memory_bound",
        "3x3 conv -> Softplus -> scale -> residual",
        """
N = 4
C = 72
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, C, 3, padding=1, bias=True)
self.scale = nn.Parameter(torch.ones(1, C, 1, 1))
""",
        """
residual = x
x = F.softplus(self.conv(x)) * self.scale
return x + residual
""",
        n_variants=1,
    ),
    _f(
        "obb_bn_conv_leaky_hardswish",
        "memory_bound",
        "BatchNorm -> 3x3 conv -> LeakyReLU -> Hardswish -> 1x1 conv",
        """
N = 8
C = 44
CO = 88
H = 36
W = 36
""",
        "[torch.randn(N, C, H, W)]",
        """
self.bn = nn.BatchNorm2d(C)
self.conv1 = nn.Conv2d(C, CO, 3, padding=1, bias=False)
self.conv2 = nn.Conv2d(CO, CO, 1, bias=True)
""",
        """
x = self.bn(x)
x = F.leaky_relu(self.conv1(x), negative_slope=0.05)
x = F.hardswish(x)
return self.conv2(x)
""",
        n_variants=1,
    ),
    _f(
        "obb_linear_gelu_gate_mul_res",
        "memory_bound",
        "two parallel Linears with GELU and SiLU gates multiplied, then down-projected",
        """
B = 4
S = 448
D = 576
HID = 1152
""",
        "[torch.randn(B, S, D)]",
        """
self.g = nn.Linear(D, HID, bias=False)
self.u = nn.Linear(D, HID, bias=True)
self.d = nn.Linear(HID, D, bias=False)
""",
        """
skip = x
x = self.d(F.gelu(self.g(x)) * F.silu(self.u(x)))
return x + skip
""",
        n_variants=1,
    ),
    _f(
        "obb_conv3d_temporal_bn_relu",
        "memory_bound",
        "3D conv over a short temporal axis -> BatchNorm3d -> ReLU",
        """
N = 2
C = 16
T = 8
H = 32
W = 32
""",
        "[torch.randn(N, C, T, H, W)]",
        """
self.conv = nn.Conv3d(C, C, 3, padding=1, bias=False)
self.bn = nn.BatchNorm3d(C)
""",
        """
x = self.conv(x)
x = self.bn(x)
return F.relu(x)
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_gn_silu_res_pool",
        "memory_bound",
        "3x3 conv -> GroupNorm -> SiLU -> residual -> average pool",
        """
N = 4
C = 64
H = 56
W = 56
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, C, 3, padding=1, bias=False)
self.norm = nn.GroupNorm(16, C)
self.pool = nn.AvgPool2d(2)
""",
        """
x = self.pool(x)
residual = x
x = F.silu(self.norm(self.conv(x)))
return x + residual
""",
        n_variants=1,
    ),
    _f(
        "obb_linear_layernorm_bias_tanh",
        "memory_bound",
        "Linear -> GroupNorm over features -> bias -> SiLU -> Linear",
        """
B = 4096
D = 320
HID = 640
""",
        "[torch.randn(B, D)]",
        """
self.fc1 = nn.Linear(D, HID, bias=True)
self.norm = nn.LayerNorm(HID)
self.bias = nn.Parameter(torch.zeros(HID))
self.fc2 = nn.Linear(HID, D, bias=False)
""",
        """
h = self.norm(self.fc1(x)) + self.bias
h = F.silu(h)
h = h * torch.sigmoid(h)
return self.fc2(h)
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_dilated4_bn_mish_res",
        "memory_bound",
        "dilated 3x3 conv -> BN -> Mish -> residual",
        """
N = 4
C = 52
H = 48
W = 48
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, C, 3, padding=4, dilation=4, bias=False)
self.bn = nn.BatchNorm2d(C)
""",
        """
residual = x
x = F.mish(self.bn(self.conv(x)))
return x + residual
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_asym_kernel_relu",
        "memory_bound",
        "asymmetric 1x7 conv -> 7x1 conv -> bias -> ReLU",
        """
N = 4
C = 60
H = 44
W = 44
""",
        "[torch.randn(N, C, H, W)]",
        """
self.a = nn.Conv2d(C, C, (1, 7), padding=(0, 3), bias=False)
self.b = nn.Conv2d(C, C, (7, 1), padding=(3, 0), bias=False)
self.bias = nn.Parameter(torch.zeros(1, C, 1, 1))
""",
        """
x = self.a(x)
x = self.b(x) + self.bias
return F.relu(x)
""",
        n_variants=1,
    ),
    _f(
        "obb_gate_two_linear_tanh",
        "memory_bound",
        "two sigmoid gates on Linear outputs combined by multiply and tanh",
        """
B = 512
D = 448
HID = 448
""",
        "[torch.randn(B, D)]",
        """
self.wz = nn.Linear(D, HID, bias=True)
self.wr = nn.Linear(D, HID, bias=True)
self.w = nn.Linear(D, HID, bias=False)
""",
        """
z = torch.sigmoid(self.wz(x))
r = torch.sigmoid(self.wr(x))
return torch.tanh(self.w(x) * r) * z + x
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_stride2_bn_silu_strided_res",
        "memory_bound",
        "stride-2 3x3 conv -> BN -> SiLU -> residual on a strided view",
        """
N = 8
C = 96
H = 64
W = 64
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, C, 3, stride=2, padding=1, bias=False)
self.bn = nn.BatchNorm2d(C)
""",
        """
residual = x[:, :, ::2, ::2]
x = F.silu(self.bn(self.conv(x)))
return x + residual
""",
        n_variants=1,
    ),
    _f(
        "obb_linear_scalar_scale_gelu",
        "memory_bound",
        "Linear residual branch scaled by a learned scalar with GELU",
        """
B = 1536
D = 768
HID = 768
""",
        "[torch.randn(B, D)]",
        """
self.fc = nn.Linear(D, HID, bias=True)
self.alpha = nn.Parameter(torch.ones(1) * 0.5)
""",
        """
return x + torch.tanh(self.alpha) * F.gelu(self.fc(x))
""",
        n_variants=1,
    ),
    _f(
        "obb_dwconv5_pwconv_gelu_bias",
        "memory_bound",
        "5x5 depthwise -> 1x1 pointwise -> bias -> GELU",
        """
N = 4
C = 88
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.dw = nn.Conv2d(C, C, 5, padding=2, groups=C, bias=True)
self.pw = nn.Conv2d(C, C, 1, bias=False)
self.bias = nn.Parameter(torch.zeros(1, C, 1, 1))
""",
        """
x = self.pw(self.dw(x)) + self.bias
return F.gelu(x)
""",
        n_variants=1,
    ),
    _f(
        "obb_ln_mlp_gelu_out_scale",
        "memory_bound",
        "LayerNorm -> Linear -> GELU -> Linear -> learned output scale",
        """
B = 3
S = 512
D = 832
HID = 1664
""",
        "[torch.randn(B, S, D)]",
        """
self.norm = nn.LayerNorm(D)
self.up = nn.Linear(D, HID, bias=True)
self.down = nn.Linear(HID, D, bias=True)
self.scale = nn.Parameter(torch.ones(D))
""",
        """
x = self.norm(x)
x = self.down(F.gelu(self.up(x)))
return x * self.scale
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_bn_elu_add_const",
        "memory_bound",
        "3x3 conv -> BN -> ELU -> add a broadcast constant tensor",
        """
N = 4
C = 28
H = 72
W = 72
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, C, 3, padding=1, bias=False)
self.bn = nn.BatchNorm2d(C)
self.const = nn.Parameter(torch.zeros(1, C, 1, 1))
""",
        """
x = F.elu(self.bn(self.conv(x)))
return x + self.const
""",
        n_variants=1,
    ),
    _f(
        "obb_two_branch_conv_sum",
        "memory_bound",
        "two parallel 3x3 convs with different padding summed",
        """
N = 4
C = 68
H = 36
W = 36
""",
        "[torch.randn(N, C, H, W)]",
        """
self.a = nn.Conv2d(C, C, 3, padding=1, bias=True)
self.b = nn.Conv2d(C, C, 3, padding=0, bias=True)
""",
        """
y = self.a(x)
z = self.b(F.pad(x, (1, 1, 1, 1), mode="replicate"))
return F.silu(y + z)
""",
        n_variants=1,
    ),
    _f(
        "obb_linear_silu_stack_two",
        "memory_bound",
        "stacked SiLU MLP with bias on every layer",
        """
B = 2048
D = 256
H1 = 512
H2 = 1024
H3 = 256
""",
        "[torch.randn(B, D)]",
        """
self.a = nn.Linear(D, H1, bias=True)
self.b = nn.Linear(H1, H2, bias=True)
self.c = nn.Linear(H2, H3, bias=False)
""",
        """
x = F.silu(self.a(x))
x = F.silu(self.b(x))
return self.c(x)
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_pixel_shuffle_bn_relu",
        "memory_bound",
        "3x3 conv -> pixel shuffle 2x -> BN -> ReLU",
        """
N = 2
C = 128
H = 24
W = 24
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, C, 3, padding=1, bias=False)
self.bn = nn.BatchNorm2d(C // 4)
""",
        """
x = self.conv(x)
x = F.pixel_shuffle(x, 2)
x = self.bn(x)
return F.relu(x)
""",
        n_variants=1,
    ),
    _f(
        "obb_conv_gn_silu_bias_scaled_skip",
        "memory_bound",
        "7x7 conv -> GN -> SiLU -> bias with a scaled residual",
        """
N = 2
C = 24
H = 96
W = 96
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, C, 7, padding=3, bias=False)
self.norm = nn.GroupNorm(6, C)
self.bias = nn.Parameter(torch.zeros(1, C, 1, 1))
self.beta = nn.Parameter(torch.ones(1) * 0.8)
""",
        """
skip = x
x = F.silu(self.norm(self.conv(x))) + self.bias
return x + self.beta * skip
""",
        n_variants=1,
    ),
    # ---------------- reductions and scans (25) ----------------
    _f(
        "obr_logsumexp_dim2_mean",
        "reduction_scan",
        "logsumexp over dim 2 averaged over the batch",
        """
B = 6
S = 448
D = 352
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-5
""",
        """
lse = torch.logsumexp(x, dim=2, keepdim=True)
return torch.mean(lse, dim=0) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_cumsum_dim2_layernorm",
        "reduction_scan",
        "cumulative sum over dim 2 then a LayerNorm over the last axis",
        """
B = 4
S = 224
D = 416
""",
        "[torch.randn(B, S, D)]",
        """
self.norm = nn.LayerNorm(D)
""",
        """
x = torch.cumsum(x, dim=2)
return self.norm(x)
""",
        n_variants=1,
    ),
    _f(
        "obr_amax_amin_scale",
        "reduction_scan",
        "per-feature midrange centering and range normalization",
        """
B = 6
S = 512
D = 240
""",
        "[torch.randn(B, S, D)]",
        """
self.scale = nn.Parameter(torch.ones(D))
""",
        """
hi = torch.amax(x, dim=1)
lo = torch.amin(x, dim=1)
centered = x - ((hi + lo) * 0.5).unsqueeze(1)
return centered * (self.scale / (hi - lo).clamp_min(1e-6)).unsqueeze(1)
""",
        n_variants=1,
    ),
    _f(
        "obr_topk_indices_sum",
        "reduction_scan",
        "top-k indices reduced to a float histogram sum",
        """
B = 6
S = 384
D = 192
K = 12
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
_, idx = torch.topk(x, K, dim=1)
return torch.sum(idx.float(), dim=1) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_median_dim2_abs",
        "reduction_scan",
        "median over dim 2 then the absolute value and a bias",
        """
B = 6
S = 320
D = 288
""",
        "[torch.randn(B, S, D)]",
        """
self.bias = nn.Parameter(torch.zeros(S))
""",
        """
m = torch.median(x, dim=2).values
return torch.abs(m) + self.bias
""",
        n_variants=1,
    ),
    _f(
        "obr_std_dim1_sigmoid",
        "reduction_scan",
        "standard deviation over dim 1 passed through a sigmoid",
        """
B = 6
S = 672
D = 256
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
sd = torch.std(x, dim=1, unbiased=False)
return torch.sigmoid(sd) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_logcumsumexp_dim2_gelu",
        "reduction_scan",
        "log-cumsum-exp over dim 2 followed by GELU",
        """
B = 4
S = 288
D = 320
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = torch.logcumsumexp(x, dim=2)
return F.gelu(x) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_norm_l2_dim1_softmax",
        "reduction_scan",
        "L2 norm over dim 1 then softmax over the remaining axis",
        """
B = 6
S = 512
D = 176
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
n = torch.linalg.vector_norm(x, ord=2, dim=1)
return torch.softmax(n, dim=1) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_cumprod_dim1_log",
        "reduction_scan",
        "cumulative product over dim 1 of a rectified input, then log",
        """
B = 4
S = 256
D = 384
""",
        "[torch.rand(B, S, D) * 0.5 + 0.75]",
        """
self.eps = 1e-4
""",
        """
x = torch.cumprod(x, dim=1)
return torch.log(x + self.eps)
""",
        n_variants=1,
    ),
    _f(
        "obr_max_softmax_dim1",
        "reduction_scan",
        "max over dim 1 followed by a softmax over the max values",
        """
B = 6
S = 416
D = 224
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
m = torch.max(x, dim=1).values
return torch.softmax(m, dim=1) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_sum_div_std",
        "reduction_scan",
        "sum over dim 2 divided by the standard deviation over dim 2",
        """
B = 6
S = 352
D = 192
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-5
""",
        """
s = torch.sum(x, dim=2, keepdim=True)
d = torch.std(x, dim=2, unbiased=True, keepdim=True)
return s / (d + self.eps)
""",
        n_variants=1,
    ),
    _f(
        "obr_cummax_diff",
        "reduction_scan",
        "cumulative max over dim 1 minus the input",
        """
B = 4
S = 480
D = 208
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
c = torch.cummax(x, dim=1).values
return (c - x) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_cummin_gelu",
        "reduction_scan",
        "cumulative min over dim 2 followed by GELU",
        """
B = 4
S = 320
D = 272
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
c = torch.cummin(x, dim=2).values
return F.gelu(c) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_mean_abs_log1p",
        "reduction_scan",
        "mean of the absolute values over dim 1 with log1p",
        """
B = 6
S = 544
D = 160
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
m = torch.mean(torch.abs(x), dim=1)
return torch.log1p(m + self.eps)
""",
        n_variants=1,
    ),
    _f(
        "obr_var_dim2_rsqrt",
        "reduction_scan",
        "reciprocal square root of the variance over dim 2",
        """
B = 6
S = 288
D = 320
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-5
""",
        """
v = torch.var(x, dim=2, unbiased=False, keepdim=True)
return torch.rsqrt(v + self.eps)
""",
        n_variants=1,
    ),
    _f(
        "obr_softmax_masked_fill",
        "reduction_scan",
        "softmax over dim 2 with a lower-triangular mask",
        """
B = 4
S = 6
D = 512
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
mask = torch.triu(torch.ones(S, D, dtype=torch.bool), diagonal=1)
x = x.masked_fill(mask.unsqueeze(0), float("-inf"))
return torch.softmax(x, dim=2) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_lse_minus_max",
        "reduction_scan",
        "logsumexp over dim 1 minus the maximum, then a cumulative sum",
        """
B = 6
S = 448
D = 256
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
lse = torch.logsumexp(x, dim=1, keepdim=True)
mx = torch.max(x, dim=1, keepdim=True).values
h = lse - mx
return torch.cumsum(h, dim=2) * 0.5 + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_count_nonzero_ratio",
        "reduction_scan",
        "count of positive entries over dim 1 divided by the axis length",
        """
B = 6
S = 384
D = 224
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
c = torch.count_nonzero((x > 0).float(), dim=1).float()
return c / S + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_scatter_add_histogram",
        "reduction_scan",
        "scatter-add of values into 64 bins followed by a normalization",
        """
B = 6
S = 512
D = 128
""",
        "[torch.randn(B, S, D)]",
        """
self.bins = 64
self.eps = 1e-5
""",
        """
flat = x.reshape(B * S * D, 1)
idx = (torch.arange(flat.shape[0]) % self.bins).unsqueeze(1).expand_as(flat)
out = torch.zeros(flat.shape[0], self.bins)
out.scatter_add_(1, idx, flat)
out = out.reshape(B, S, D, self.bins).sum(dim=2)
return out / (flat.shape[0] + self.eps)
""",
        n_variants=1,
    ),
    _f(
        "obr_gather_topk_back",
        "reduction_scan",
        "top-k over dim 2 scattered back then normalised by the row maximum",
        """
B = 6
S = 256
D = 384
K = 16
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
vals, idx = torch.topk(x, K, dim=2)
dense = torch.zeros_like(x).scatter_(2, idx, vals)
peak = torch.amax(torch.abs(dense), dim=2, keepdim=True)
return dense / (peak + self.eps)
""",
        n_variants=1,
    ),
    _f(
        "obr_softmax_dim0_squeeze",
        "reduction_scan",
        "softmax over the batch axis after squeezing a channel axis",
        """
B = 8
S = 384
D = 192
""",
        "[torch.randn(B, 1, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = x.squeeze(1)
return torch.softmax(x, dim=0) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_entropy_from_softmax",
        "reduction_scan",
        "entropy of a softmax over dim 1 with a temperature",
        """
B = 6
S = 608
D = 320
""",
        "[torch.randn(B, S, D)]",
        """
self.temperature = 0.9
self.eps = 1e-6
""",
        """
p = torch.softmax(x / self.temperature, dim=1)
return -torch.sum(p * torch.log(p + self.eps), dim=1)
""",
        n_variants=1,
    ),
    _f(
        "obr_layernorm_var_reduce",
        "reduction_scan",
        "LayerNorm then a variance reduction over the sequence axis",
        """
B = 4
S = 256
D = 448
""",
        "[torch.randn(B, S, D)]",
        """
self.norm = nn.LayerNorm(D)
self.eps = 1e-6
""",
        """
x = self.norm(x)
return torch.var(x, dim=1, unbiased=True) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obr_bincount_ratio",
        "reduction_scan",
        "bincount of positive entries over dim 1 normalized by the axis length",
        """
B = 6
S = 352
D = 289
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
cnt = torch.count_nonzero(torch.relu(x), dim=2).float()
return cnt / (S + self.eps)
""",
        n_variants=1,
    ),
    _f(
        "obr_softmax_then_cumsum",
        "reduction_scan",
        "softmax over dim 1 followed by a cumulative sum over the same axis",
        """
B = 4
S = 384
D = 224
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
p = torch.softmax(x, dim=1)
return torch.cumsum(p, dim=1) + self.eps
""",
        n_variants=1,
    ),
    # ---------------- layout, permutations and odd tails (25) ----------------
    _f(
        "obl_reshape_97_permute_linear",
        "layout_odd_tail",
        "reshape an odd 97 tail, permute, project with a linear layer",
        """
B = 4
S = 384
D = 97
HID = 194
""",
        "[torch.randn(B, S, D)]",
        """
self.proj = nn.Linear(D, HID, bias=True)
""",
        """
x = self.proj(x)
x = x.transpose(1, 2).contiguous()
return x
""",
        n_variants=1,
    ),
    _f(
        "obl_permute_1003_cumsum",
        "layout_odd_tail",
        "permute a 1003-wide odd tail and take a cumulative sum",
        """
B = 2
S = 160
D = 1003
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = x.permute(0, 2, 1)
x = torch.cummax(x, dim=-1).values
return x.permute(0, 2, 1).contiguous() + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_flatten_1003_gelu_reshape",
        "layout_odd_tail",
        "flatten an odd 1003 tail, apply GELU and reshape to 97 columns",
        """
B = 384
D = 1003
HID = 97
""",
        "[torch.randn(B, D)]",
        """
self.proj = nn.Linear(D, HID, bias=False)
""",
        """
y = F.gelu(self.proj(x))
return y.reshape(B, 1, HID)
""",
        n_variants=1,
    ),
    _f(
        "obl_unfold_5x5_conv1x1",
        "layout_odd_tail",
        "5x5 unfold to im2col columns then a 1x1 conv over the folded sum",
        """
N = 4
C = 24
H = 32
W = 32
""",
        "[torch.randn(N, C, H, W)]",
        """
self.proj = nn.Conv2d(C, C, 1, bias=True)
""",
        """
cols = F.unfold(x, kernel_size=5, padding=2)
y = cols.reshape(N, C, 25, H, W).sum(dim=2)
return self.proj(y)
""",
        n_variants=1,
    ),
    _f(
        "obl_split4_channels_cat",
        "layout_odd_tail",
        "split channels in four parts, apply a different activation to each",
        """
N = 4
C = 100
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.proj = nn.Conv2d(C, C, 1, bias=False)
""",
        """
a, b, c, d = torch.split(x, C // 4, dim=1)
y = torch.cat([F.relu(a), F.gelu(b), torch.sigmoid(c), F.silu(d)], dim=1)
return self.proj(y)
""",
        n_variants=1,
    ),
    _f(
        "obl_chunk4_mean_stack",
        "layout_odd_tail",
        "chunk the last axis in four and keep the chunk medians",
        """
B = 4
S = 256
D = 128
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
parts = torch.chunk(x, 4, dim=2)
mids = [torch.median(p, dim=2, keepdim=True).values for p in parts]
return torch.log1p(torch.abs(torch.cat(mids, dim=2))) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_narrow_replicate_pad",
        "layout_odd_tail",
        "narrow a dimension then edge-pad it back and project with a bias",
        """
B = 4
S = 224
D = 192
""",
        "[torch.randn(B, S, D)]",
        """
self.proj = nn.Linear(D, D, bias=True)
""",
        """
core = x.narrow(1, 2, S - 4)
core = F.pad(core, (0, 0, 2, 2), mode="replicate")
return F.silu(self.proj(core))
""",
        n_variants=1,
    ),
    _f(
        "obl_roll_odd_97_cumsum",
        "layout_odd_tail",
        "roll an odd 97 tail then take a cumulative sum",
        """
B = 4
S = 288
D = 97
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = torch.roll(x, shifts=-5, dims=2)
x = torch.cumsum(x, dim=1)
return x + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_view_heads_193_softmax",
        "layout_odd_tail",
        "view into 193-wide heads, transpose, softmax over heads, flatten back",
        """
B = 2
S = 448
R = 3
H = 193
""",
        "[torch.randn(B, S, R * H)]",
        """
self.temperature = 0.85
""",
        """
x = x.view(B, S, R, H).transpose(1, 2)
x = torch.softmax(x / self.temperature, dim=-1)
return x.transpose(1, 2).contiguous().view(B, S, R * H)
""",
        n_variants=1,
    ),
    _f(
        "obl_pixel_unshuffle_conv",
        "layout_odd_tail",
        "pixel-unshuffle by 2 then a 3x3 conv",
        """
N = 2
C = 64
H = 48
W = 48
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C * 4, C, 3, padding=1, bias=True)
""",
        """
x = F.pixel_unshuffle(x, 2)
return self.conv(x)
""",
        n_variants=1,
    ),
    _f(
        "obl_repeat_interleave5_norm",
        "layout_odd_tail",
        "repeat-interleave channels by 5 then normalize",
        """
N = 4
C = 16
H = 40
W = 40
REP = 5
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C * REP, C, 3, padding=1, bias=True)
""",
        """
x = torch.repeat_interleave(x, REP, dim=1)
return F.gelu(self.conv(x))
""",
        n_variants=1,
    ),
    _f(
        "obl_transpose_1201_gelu",
        "layout_odd_tail",
        "transpose on a 1201-wide odd tail followed by GELU",
        """
B = 2
S = 128
D = 1201
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = x.transpose(1, 2).contiguous()
x = F.gelu(x)
return x.transpose(1, 2).contiguous() + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_cat_odd_shapes",
        "layout_odd_tail",
        "concatenate three odd-width tensors along the last axis",
        """
B = 4
S = 192
D = 97
E = 193
F = 389
""",
        "[torch.randn(B, S, D), torch.randn(B, S, E), torch.randn(B, S, F)]",
        """
self.proj = nn.Linear(D + E + F, D, bias=True)
""",
        """
y = torch.cat([x, a, b], dim=-1)
return self.proj(y)
""",
        forward_params=("x", "a", "b"),
        n_variants=1,
    ),
    _f(
        "obl_im2col_linear_odd",
        "layout_odd_tail",
        "3x3 unfold into a linear projection with an odd output width",
        """
N = 2
C = 16
H = 48
W = 48
OUT = 97
""",
        "[torch.randn(N, C, H, W)]",
        """
self.proj = nn.Linear(C * 9, OUT, bias=True)
""",
        """
cols = F.unfold(x, kernel_size=3, padding=1).transpose(1, 2)
y = self.proj(cols)
return y.transpose(1, 2).reshape(N, OUT, H, W)
""",
        n_variants=1,
    ),
    _f(
        "obl_swap_axes_5d",
        "layout_odd_tail",
        "swap two axes of a 5D tensor then reduce",
        """
N = 2
C = 8
T = 6
H = 32
W = 32
""",
        "[torch.randn(N, C, T, H, W)]",
        """
self.eps = 1e-6
""",
        """
x = x.transpose(1, 2).contiguous()
return torch.mean(x, dim=3) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_expand_sum_odd",
        "layout_odd_tail",
        "expand a singleton axis to an odd length and sum",
        """
B = 4
S = 288
D = 97
R = 5
""",
        "[torch.randn(B, S, 1, D)]",
        """
self.eps = 1e-6
""",
        """
x = x.expand(-1, -1, R, -1)
return torch.sum(x, dim=2) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_gather_odd_index",
        "layout_odd_tail",
        "gather along an odd 97-wide axis with a fixed permutation index",
        """
B = 4
S = 256
D = 97
""",
        "[torch.randn(B, S, D)]",
        """
self.gather_idx = torch.arange(D - 1, -1, -1)
""",
        """
idx = (self.gather_idx * 1).reshape(1, 1, D).expand(B, S, D)
return torch.gather(x, 2, idx)
""",
        n_variants=1,
    ),
    _f(
        "obl_index_select_odd",
        "layout_odd_tail",
        "index-select an odd subset of rows then normalize",
        """
B = 4
S = 193
D = 256
""",
        "[torch.randn(B, S, D)]",
        """
self.sel = torch.arange(0, 193, 2)
self.norm = nn.LayerNorm(D)
""",
        """
x = torch.index_select(x, 1, self.sel)
return self.norm(x)
""",
        n_variants=1,
    ),
    _f(
        "obl_diagonal_odd",
        "layout_odd_tail",
        "extract and re-embed the diagonal of an odd square map",
        """
B = 4
D = 97
""",
        "[torch.randn(B, D, D)]",
        """
self.proj = nn.Linear(D, D, bias=True)
""",
        """
d = torch.diagonal(x, dim1=1, dim2=2)
return self.proj(d)
""",
        n_variants=1,
    ),
    _f(
        "obl_outer_odd_product",
        "layout_odd_tail",
        "outer product of two odd-length vectors then a bias",
        """
B = 4
D = 97
E = 129
""",
        "[torch.randn(B, D), torch.randn(B, E)]",
        """
self.bias = nn.Parameter(torch.zeros(E))
""",
        """
return torch.bmm(x.unsqueeze(2), y.unsqueeze(1)).squeeze(1) + self.bias
""",
        forward_params=("x", "y"),
        n_variants=1,
    ),
    _f(
        "obl_pad_neg_inf_softmax",
        "layout_odd_tail",
        "pad the last axis with -inf then softmax",
        """
B = 4
S = 224
D = 97
PAD = 31
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = F.pad(x, (0, PAD), mode="constant", value=float("-inf"))
return torch.softmax(x, dim=2) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_squeeze_unsqueeze_odd",
        "layout_odd_tail",
        "squeeze and unsqueeze odd axes around a linear projection",
        """
B = 4
S = 1
D = 389
HID = 97
""",
        "[torch.randn(B, S, D)]",
        """
self.proj = nn.Linear(D, HID, bias=False)
""",
        """
x = x.squeeze(1)
y = self.proj(x)
return y.unsqueeze(1).unsqueeze(-1).squeeze(-1)
""",
        n_variants=1,
    ),
    _f(
        "obl_flip_odd_gelu",
        "layout_odd_tail",
        "flip the last axis then apply GELU",
        """
B = 4
S = 320
D = 193
""",
        "[torch.randn(B, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = torch.flip(x, dims=[2])
return F.gelu(x) + self.eps
""",
        n_variants=1,
    ),
    _f(
        "obl_broadcast_odd_add",
        "layout_odd_tail",
        "broadcast-add two odd-width tensors of different rank",
        """
B = 4
S = 256
D = 97
""",
        "[torch.randn(B, S, D), torch.randn(D, 1)]",
        """
self.eps = 1e-6
""",
        """
return x + y.squeeze(-1).reshape(1, 1, D) + self.eps
""",
        forward_params=("x", "y"),
        n_variants=1,
    ),
    _f(
        "obl_permute_4d_reduce_odd",
        "layout_odd_tail",
        "permute a 4D tensor to move an odd axis and reduce",
        """
B = 2
H = 6
S = 257
D = 97
""",
        "[torch.randn(B, H, S, D)]",
        """
self.eps = 1e-6
""",
        """
x = x.permute(0, 2, 1, 3).contiguous()
return torch.mean(x, dim=2) + self.eps
""",
        n_variants=1,
    ),
    # ---------------- compute / GEMM (25) ----------------
    _f(
        "obg_matmul_odd97_bias_gelu",
        "compute_gemm",
        "matmul with a 97-wide contraction axis, a bias, a GELU and a row sum",
        """
M = 2560
K = 97
N = 448
""",
        "[torch.randn(M, K), torch.randn(K, N)]",
        """
self.bias = nn.Parameter(torch.zeros(N))
""",
        """
h = F.gelu(torch.matmul(x, w) + self.bias)
return torch.sum(h, dim=1, keepdim=True)
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_addmm_odd389",
        "compute_gemm",
        "addmm over a 389-wide contraction axis with alpha, beta and a column sum",
        """
M = 1408
K = 389
N = 320
""",
        "[torch.randn(M, K), torch.randn(K, N), torch.randn(M, N)]",
        """
self.alpha = 0.7
""",
        """
h = torch.addmm(bias, x, w, alpha=self.alpha, beta=0.5)
return torch.sum(h * h, dim=0, keepdim=True)
""",
        forward_params=("x", "w", "bias"),
        n_variants=1,
    ),
    _f(
        "obg_matmul_relu_bias_chain",
        "compute_gemm",
        "matmul, bias, ReLU, then a second bias add",
        """
M = 1664
K = 193
N = 320
""",
        "[torch.randn(M, K), torch.randn(K, N)]",
        """
self.b1 = nn.Parameter(torch.zeros(N))
self.b2 = nn.Parameter(torch.zeros(N))
""",
        """
h = torch.matmul(x, w) + self.b1
return torch.relu(h) + self.b2
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_bmm_odd97_scale",
        "compute_gemm",
        "scaled batched matmul followed by row log-sum-exp",
        """
B = 6
M = 320
K = 97
N = 224
""",
        "[torch.randn(B, M, K), torch.randn(B, K, N)]",
        """
self.scale = 0.75
""",
        """
scores = torch.bmm(x, w) * self.scale
return torch.logsumexp(scores, dim=-1)
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_linear_odd1201",
        "compute_gemm",
        "linear projection with a 1201-wide input and a SiLU",
        """
M = 1536
K = 1201
N = 256
""",
        "[torch.randn(M, K)]",
        """
self.proj = nn.Linear(K, N, bias=True)
""",
        """
h = F.silu(self.proj(x))
return h - torch.mean(h, dim=1, keepdim=True)
""",
        n_variants=1,
    ),
    _f(
        "obg_conv1x1_odd_channels",
        "compute_gemm",
        "1x1 conv over an odd channel count with a bias",
        """
N = 4
C = 97
CO = 193
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, CO, 1, bias=True)
""",
        """
return self.conv(x)
""",
        n_variants=1,
    ),
    _f(
        "obg_matmul_chain_odd_three",
        "compute_gemm",
        "three chained matmuls with GELU, a residual and a final layer norm",
        """
M = 1024
K = 97
N = 448
P = 193
""",
        "[torch.randn(M, K)]",
        """
self.w1 = nn.Parameter(torch.randn(K, N) * 0.02)
self.w2 = nn.Parameter(torch.randn(N, P) * 0.02)
self.w3 = nn.Parameter(torch.randn(P, K) * 0.02)
self.norm = nn.LayerNorm(K)
""",
        """
h = F.gelu(torch.matmul(x, self.w1))
h = F.gelu(torch.matmul(h, self.w2))
return self.norm(torch.matmul(h, self.w3) + x)
""",
        n_variants=1,
    ),
    _f(
        "obg_attention_odd_head",
        "compute_gemm",
        "attention core with a 97-wide head, softmax and value projection",
        """
B = 2
H = 6
Q = 320
D = 97
""",
        "[torch.randn(B, H, Q, D)]",
        """
self.wq = nn.Linear(D, D, bias=False)
self.wk = nn.Linear(D, D, bias=False)
self.wv = nn.Linear(D, D, bias=False)
""",
        """
q = self.wq(x)
k = self.wk(x)
v = self.wv(x)
s = torch.matmul(q, k.transpose(-1, -2)) * (D ** -0.5)
return torch.matmul(torch.softmax(s, dim=-1), v)
""",
        n_variants=1,
    ),
    _f(
        "obg_einsum_odd389",
        "compute_gemm",
        "einsum contraction over an odd 389 axis with a softmax over rows",
        """
B = 4
M = 384
K = 389
N = 193
""",
        "[torch.randn(B, M, K)]",
        """
self.w = nn.Parameter(torch.randn(K, N) * 0.02)
self.temperature = 0.75
""",
        """
h = torch.einsum("bmk,kn->bmn", x, self.w)
return torch.softmax(h / self.temperature, dim=1)
""",
        n_variants=1,
    ),
    _f(
        "obg_tensordot_odd1003",
        "compute_gemm",
        "tensordot over a 1003 axis with a bias",
        """
B = 4
M = 384
K = 1003
N = 193
""",
        "[torch.randn(B, M, K)]",
        """
self.w = nn.Parameter(torch.randn(K, N) * 0.02)
self.bias = nn.Parameter(torch.zeros(N))
""",
        """
h = torch.tensordot(x, self.w, dims=([2], [0]))
return h * 0.5 + self.bias
""",
        n_variants=1,
    ),
    _f(
        "obg_baddbmm_odd_alpha",
        "compute_gemm",
        "batched addmm with alpha over an odd 97 axis",
        """
B = 6
M = 448
K = 97
N = 192
""",
        "[torch.randn(B, M, K), torch.randn(B, K, N)]",
        """
self.alpha = 0.55
""",
        """
h = torch.baddbmm(x.new_zeros(B, M, N), x, w, alpha=self.alpha)
return torch.tanh(h) * 0.5
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_linear_tall_skinny_97",
        "compute_gemm",
        "tall-skinny linear with a 97-wide input and a ReLU",
        """
M = 8192
K = 97
N = 128
""",
        "[torch.randn(M, K)]",
        """
self.proj = nn.Linear(K, N, bias=False)
""",
        """
h = F.leaky_relu(self.proj(x), negative_slope=0.1)
return h - torch.mean(h, dim=0, keepdim=True)
""",
        n_variants=1,
    ),
    _f(
        "obg_broadcast_matmul_bias",
        "compute_gemm",
        "batched matmul against a shared weight, a broadcast bias and per-channel soft shrinkage",
        """
B = 6
M = 384
K = 193
N = 97
""",
        "[torch.randn(B, M, K), torch.randn(K, N)]",
        """
self.bias = nn.Parameter(torch.zeros(N))
self.scale = nn.Parameter(torch.ones(N))
""",
        """
activation = torch.matmul(x, w) + self.bias
return activation.sign() * F.relu(activation.abs() - self.scale.abs())
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_conv1x1_gelu_res",
        "compute_gemm",
        "1x1 conv -> GELU -> residual add",
        """
N = 4
C = 128
CO = 128
H = 48
W = 48
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, CO, 1, bias=True)
""",
        """
residual = x
return F.gelu(self.conv(x)) + residual
""",
        n_variants=1,
    ),
    _f(
        "obg_linear_bias_tanh_linear",
        "compute_gemm",
        "Linear -> bias -> Tanh -> Linear with an odd inner width",
        """
M = 2048
K = 193
N = 97
P = 321
""",
        "[torch.randn(M, K)]",
        """
self.a = nn.Linear(K, N, bias=False)
self.bias = nn.Parameter(torch.zeros(N))
self.b = nn.Linear(N, P, bias=False)
""",
        """
return self.b(torch.tanh(self.a(x) + self.bias))
""",
        n_variants=1,
    ),
    _f(
        "obg_matmul_stack_two_weights",
        "compute_gemm",
        "matmul with two stacked weights summed",
        """
M = 1152
K = 97
N = 257
""",
        "[torch.randn(M, K)]",
        """
self.w1 = nn.Parameter(torch.randn(K, N) * 0.02)
self.w2 = nn.Parameter(torch.randn(K, N) * 0.02)
""",
        """
return torch.matmul(x, self.w1) + torch.matmul(x, self.w2)
""",
        n_variants=1,
    ),
    _f(
        "obg_conv3x3_as_gemm_odd",
        "compute_gemm",
        "3x3 conv with an odd channel count and a bias",
        """
N = 4
C = 97
CO = 97
H = 40
W = 40
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, CO, 3, padding=1, bias=True)
""",
        """
return self.conv(x)
""",
        n_variants=1,
    ),
    _f(
        "obg_bmm_transpose_odd",
        "compute_gemm",
        "bmm against a transposed operand with an odd axis",
        """
B = 6
M = 224
K = 193
N = 97
""",
        "[torch.randn(B, M, K), torch.randn(B, N, K)]",
        """
self.scale = 1.25
""",
        """
return torch.bmm(x, w.transpose(1, 2)) * self.scale
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_einsum_three_operand",
        "compute_gemm",
        "einsum with three operands over odd axes, reduced to a per-batch standard deviation",
        """
B = 4
M = 256
K = 97
N = 193
P = 129
""",
        "[torch.randn(B, M, K), torch.randn(B, K, N), torch.randn(B, N, P)]",
        """
self.scale = 0.5
self.bias = nn.Parameter(torch.zeros(P))
""",
        """
h = torch.einsum("bmk,bkn,bnp->bmp", x, a, b)
h = h * self.scale + self.bias
return torch.std(h, dim=1, keepdim=True)
""",
        forward_params=("x", "a", "b"),
        n_variants=1,
    ),
    _f(
        "obg_linear_swiglu_odd",
        "compute_gemm",
        "SiLU-gated MLP with an odd inner width",
        """
M = 1024
K = 97
HID = 389
N = 193
""",
        "[torch.randn(M, K)]",
        """
self.g = nn.Linear(K, HID, bias=False)
self.u = nn.Linear(K, HID, bias=True)
self.d = nn.Linear(HID, N, bias=False)
""",
        """
return self.d(F.silu(self.g(x)) * self.u(x))
""",
        n_variants=1,
    ),
    _f(
        "obg_matmul_bias_gelu_bias",
        "compute_gemm",
        "matmul with two bias adds around a GELU",
        """
M = 2816
K = 97
N = 384
""",
        "[torch.randn(M, K), torch.randn(K, N)]",
        """
self.b1 = nn.Parameter(torch.zeros(N))
self.b2 = nn.Parameter(torch.zeros(N))
""",
        """
h = torch.matmul(x, w) + self.b1
return F.gelu(h) + self.b2
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_conv1x1_stride2_gemm",
        "compute_gemm",
        "1x1 stride-2 conv as a GEMM over a subsampled grid",
        """
N = 4
C = 97
CO = 389
H = 56
W = 56
""",
        "[torch.randn(N, C, H, W)]",
        """
self.conv = nn.Conv2d(C, CO, 1, stride=2, bias=True)
""",
        """
return F.gelu(self.conv(x))
""",
        n_variants=1,
    ),
    _f(
        "obg_matmul_scale_addmm",
        "compute_gemm",
        "matmul result fed into addmm with a scaled bias",
        """
M = 896
K = 97
N = 193
P = 257
""",
        "[torch.randn(M, K), torch.randn(K, N)]",
        """
self.w2 = nn.Parameter(torch.randn(N, P) * 0.02)
self.bias = nn.Parameter(torch.zeros(M, P))
""",
        """
h = torch.matmul(x, w)
return torch.addmm(self.bias, h, self.w2, alpha=0.6, beta=0.3)
""",
        forward_params=("x", "w"),
        n_variants=1,
    ),
    _f(
        "obg_linear_odd_tail_sum",
        "compute_gemm",
        "linear projection of an odd 1003 tail averaged over rows",
        """
M = 1201
K = 1003
N = 97
""",
        "[torch.randn(M, K)]",
        """
self.proj = nn.Linear(K, N, bias=True)
""",
        """
y = self.proj(x)
return torch.sum(y, dim=0, keepdim=True)
""",
        n_variants=1,
    ),
    _f(
        "obg_two_gemm_fused_gate",
        "compute_gemm",
        "two GEMMs combined by a sigmoid gate",
        """
M = 1280
K = 193
N = 320
""",
        "[torch.randn(M, K)]",
        """
self.a = nn.Linear(K, N, bias=False)
self.b = nn.Linear(K, N, bias=True)
""",
        """
return torch.sigmoid(self.a(x)) * self.b(x)
""",
        n_variants=1,
    ),
)


_MODULE_TEMPLATE = '''"""Generated op-graph problem, family {family_id} (split: {split})."""

import torch
import torch.nn as nn
import torch.nn.functional as F

{consts}


class Model(nn.Module):
    def __init__(self{init_sig}):
        super().__init__()
{init_body}

    def forward(self{forward_sig}):
{forward_body}


def get_inputs():
    return {inputs}


def get_init_inputs():
    return {init_inputs}
'''


def _indent(block: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line.strip() else "" for line in block.splitlines())


def _fill(template: str, env: dict[str, object]) -> str:
    out = template
    for key, value in env.items():
        out = out.replace(f"<<{key}>>", str(value))
    return out


def _slot_env(family: Family, variant_index: int, rng: random.Random) -> dict[str, object]:
    """Pick one value per shape slot for a variant, walking the option product in order.

    Enumerating the product (rather than drawing fresh randoms) keeps the variants of one family
    distinct for as long as it has combinations, which is what makes 600 problems from 60 families
    worth training on. ``rng`` only chooses the starting offset, so the mapping stays deterministic
    for a fixed seed while different families start at different points of their product.
    """
    names = sorted(family.values)
    if not names:
        return {}
    sizes = [len(family.values[name]) for name in names]
    total = 1
    for size in sizes:
        total *= size
    start = rng.randrange(total)
    # Decode a mixed-radix index: variant_index advances one step, start offsets the walk.
    index = (start + variant_index) % total
    env: dict[str, object] = {}
    for name, size in zip(names, sizes, strict=True):
        env[name] = family.values[name][index % size]
        index //= size
    return env


def _render_code(family: Family, env: dict[str, object], split: str) -> str:
    init_body = _fill(family.init, env) if family.init else "pass"
    forward_body = _fill(family.forward, env)
    consts = _fill(family.consts, env)
    inputs = _fill(family.inputs, env)
    init_sig = "".join(f", {name}" for name in family.init_params)
    forward_sig = "".join(f", {name}" for name in family.forward_params)
    init_inputs = "[" + ", ".join(family.init_params) + "]"
    return _MODULE_TEMPLATE.format(
        family_id=family.family_id,
        split=split,
        consts=consts,
        init_sig=init_sig,
        init_body=_indent(init_body, 8),
        forward_sig=forward_sig,
        forward_body=_indent(forward_body, 8),
        inputs=inputs,
        init_inputs=init_inputs,
    )


def _stable_int(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def _op_call_sequence(source: str) -> tuple[str, ...]:
    """Ordered, whitespace-free operator-call fingerprint of ``Model.forward``.

    Attribute chains are reduced to their final component (``torch.nn.functional.silu`` -> ``silu``)
    so formatting and import style cannot mask an identical graph.
    """
    tree = ast.parse(source)
    model = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"), None)
    if model is None:
        raise ValueError("no class Model in generated source")
    forward = next(
        (n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "forward"),
        None,
    )
    if forward is None:
        raise ValueError("no forward method in generated source")
    names: list[str] = []
    for node in ast.walk(forward):
        if isinstance(node, ast.Call):
            names.append((ast.unparse(node.func).split(".")[-1], len(node.args)))
    return tuple(f"{name}/{argc}" for name, argc in names)


def model_class_source(source: str, *, multiline: bool = False) -> str:
    """Canonical ``class Model`` source: comments, docstrings and whitespace normalized away.

    Unparsing removes comments and docstrings; the caller collapses whitespace. Nothing is dropped
    from the class itself, so the boilerplate a KernelBench task shares with another one still counts
    in the fingerprint. The firewall imports this, so generation-time disjointness and contamination
    fingerprinting compare exactly the same text.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return re.sub(r"\s+", " ", source).strip()
    model = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("Model", "ModelNew")),
        None,
    )
    if model is None:
        text = ast.unparse(tree)
        return text if multiline else re.sub(r"\s+", " ", text).strip()
    for node in ast.walk(model):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            first = body[0].value
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                body.pop(0)
    text = ast.unparse(model)
    return text if multiline else re.sub(r"\s+", " ", text).strip()


_PROMPT_HEADER = """You are an expert PyTorch and CUDA performance engineer. Write a custom kernel or a fusion that
replaces the forward pass of a reference model while keeping its outputs numerically equivalent.

The complete reference module is given below. It declares every constant, the `Model` class, the
`get_inputs()` factory and the `get_init_inputs()` factory. Nothing outside this listing is visible to
you, so read the shapes, dtypes and constructor arguments from it directly.

Bottleneck class: {bottleneck}
Graph summary: {summary}

```python
{code}
```

Requirements:
* Define `class ModelNew(nn.Module)` with the same `__init__` arguments and the same `forward`
  signature as `Model`.
* Keep every submodule name and every state-dict key unchanged, so the weights of `Model` load into
  `ModelNew` without renaming.
* `ModelNew` must accept exactly the tensors `get_inputs()` returns, with the shapes and dtypes above.
* Implement the operator chain yourself; do not call the `forward` method of `Model` or `ModelNew`.
* Return the same number of tensors, with the same shapes and values, as `Model`.
* Initialize it the way the reference does, with `get_init_inputs()` positional arguments.

Report the optimized `ModelNew` as one Python code block."""


def _build_prompt(family: Family, code: str) -> str:
    """The self-contained prompt: the full reference module, the task and the contract.

    `eval_kernels.py` exposes only ``prompt_source`` to the model, so the reference code has to be in
    here verbatim. A prompt that pointed at globals the model cannot see would be unsolvable.
    """
    return _PROMPT_HEADER.format(
        bottleneck=family.bottleneck_class.replace("_", "-"),
        summary=family.summary,
        code=code.rstrip(),
    )


def build_problem(family: Family, variant_index: int, split: str) -> dict:
    """Render one JSONL row. The code is filled, never executed here."""
    task_id = f"{split}-{family.family_id}-v{variant_index}"
    seed = _stable_int(task_id) % (2**31 - 1)
    # The shape walk starts from a per-family offset, so the variants of one family step through
    # distinct combinations while different families start at different points of their product.
    env = _slot_env(family, variant_index, random.Random(_stable_int(family.family_id)))
    code = _render_code(family, env, split)
    return {
        "task_id": task_id,
        "graph_family_id": family.family_id,
        "bottleneck_class": family.bottleneck_class,
        "split": split,
        "dtype": DTYPE,
        "seed": seed,
        "prompt_source": _build_prompt(family, code),
        "reference_code": code,
        "shape_slots": dict(sorted(env.items())),
    }


# --------------------------------------------------------------------------------------------------
# Registries per split
# --------------------------------------------------------------------------------------------------

_REGISTRIES: dict[str, tuple[Family, ...]] = {
    "train": TRAIN_FAMILIES,
    "dev": DEV_FAMILIES,
    "locked_ood": LOCKED_OOD_FAMILIES,
}


def problems_for(split: str) -> list[dict]:
    """Build every problem of one split, in registry order."""
    registry = _REGISTRIES[split]
    rows: list[dict] = []
    for family in registry:
        for variant in range(family.n_variants):
            rows.append(build_problem(family, variant, split))
    return rows


def families_for(split: str) -> tuple[Family, ...]:
    return _REGISTRIES[split]


def topology_signature(family: Family) -> tuple:
    """The identity a family is disjoint on: canonical ``class Model`` text plus call sequence.

    Slot values are deliberately excluded. Two families with the same ``Model`` body differ only in
    constant sizes, which makes them the same topology, so they must live in one split. This is the
    same text the contamination firewall fingerprints, so the two checks cannot disagree.
    """
    code = _render_code(family, _slot_env(family, 0, random.Random(0)), "train")
    return (model_class_source(code), _op_call_sequence(code))


def family_shingles(family: Family, split: str) -> frozenset[str]:
    """Fingerprint the complete model class using token shingles."""
    code = _render_code(family, _slot_env(family, 0, random.Random(0)), split)
    return shingles(model_class_source(code))


def shingles(stripped: str, n: int = JACCARD_NGRAM) -> frozenset[str]:
    """Return the unique contiguous token n-grams, retaining short nonempty sequences."""
    toks = _TOKEN_RE.findall(stripped)
    if len(toks) < n:
        return frozenset([" ".join(toks)]) if toks else frozenset()
    return frozenset(" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1))


def assert_registries_disjoint(max_jaccard: float | None = None) -> None:
    """Fail loudly when two splits share a family ID, a topology, or a near-identical ``Model``.

    The Jaccard bound is the same one the contamination firewall applies, so a registry that passes
    here cannot hand the firewall a cross-split near-duplicate.
    """
    threshold = FIREWALL_JACCARD_DROP if max_jaccard is None else max_jaccard
    seen_ids: dict[str, str] = {}
    op_splits: dict[tuple, str] = {}
    seen_sig: dict[tuple, tuple[str, str]] = {}
    seen_shingles: list[tuple[frozenset[str], str, str]] = []
    for split in SPLITS:
        for family in _REGISTRIES[split]:
            if family.family_id in seen_ids:
                raise ValueError(
                    f"family id {family.family_id!r} appears in {seen_ids[family.family_id]} and {split}"
                )
            seen_ids[family.family_id] = split
            if family.bottleneck_class not in BOTTLENECK_CLASSES:
                raise ValueError(f"{family.family_id}: unknown bottleneck class {family.bottleneck_class}")
            signature = topology_signature(family)
            ops = signature[1]
            if ops and op_splits.setdefault(ops, split) != split:
                raise ValueError(f"{family.family_id}: identical operator sequence across splits")
            prior = seen_sig.get(signature)
            if prior is not None:
                raise ValueError(
                    f"topology signature of {family.family_id} ({split}) duplicates "
                    f"{prior[0]} ({prior[1]})"
                )
            seen_sig[signature] = (family.family_id, split)
            variants = {
                shingles(model_class_source(build_problem(family, i, split)["reference_code"]))
                for i in range(family.n_variants)
            }
            for other, other_id, other_split in seen_shingles:
                if other_split == split:
                    continue
                for shingle in variants:
                    score = _jaccard(shingle, other)
                    if score >= threshold:
                        raise ValueError(
                            f"{family.family_id} ({split}) is a {score:.3f} near-duplicate of "
                            f"{other_id} ({other_split}); the cross-split bound is {threshold}"
                        )
            seen_shingles.extend((shingle, family.family_id, split) for shingle in variants)


# --------------------------------------------------------------------------------------------------
# Validation: AST, static signatures, and (when torch is importable) a CPU execution check
# --------------------------------------------------------------------------------------------------

_STATIC_REQUIRED = ("Model", "get_inputs", "get_init_inputs")


def validate_static(source: str) -> dict:
    """Parse the source and assert the KernelBench contract shape. Raises on any violation."""
    tree = ast.parse(source)
    names = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    missing = [name for name in _STATIC_REQUIRED if name not in names]
    if missing:
        raise ValueError(f"missing top-level definitions: {missing}")
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model")
    methods = {n.name for n in model.body if isinstance(n, ast.FunctionDef)}
    for method in ("__init__", "forward"):
        if method not in methods:
            raise ValueError(f"Model has no {method}")
    forward = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    if not any(isinstance(n, ast.Return) for n in ast.walk(forward)):
        raise ValueError("Model.forward has no return statement")
    init = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    if not any(isinstance(n, ast.Call) and ast.unparse(n.func).endswith("__init__") for n in ast.walk(init)):
        raise ValueError("Model.__init__ does not call super().__init__()")
    return {"classes": 1, "functions": len(names) - 1, "forward_statements": len(forward.body)}


def validate_execution(source: str) -> dict:
    """Instantiate the model on CPU and run one forward pass. Returns shape facts."""
    if torch is None:
        return {"torch_cpu_checked": False, "reason": "torch not importable on this host"}
    namespace: dict[str, object] = {"__name__": "generated_problem"}
    exec(compile(source, "<generated>", "exec"), namespace)  # noqa: S102 - trusted generated source
    model = namespace["Model"](*namespace["get_init_inputs"]())
    inputs = namespace["get_inputs"]()
    with torch.no_grad():
        out = model(*inputs)
    tensors = out if isinstance(out, (tuple, list)) else [out]
    shapes = [tuple(t.shape) for t in tensors if torch.is_tensor(t)]
    if not shapes:
        raise ValueError("forward returned no tensor")
    non_finite = sum(int(torch.isnan(t).any() or torch.isinf(t).any()) for t in tensors if torch.is_tensor(t))
    if non_finite:
        raise ValueError("forward produced NaN or Inf")
    # Backward is checked only when a differentiable path exists: a graph with no parameters and
    # no grad-requiring input is still valid, it just cannot be differentiated.
    differentiable = any(torch.is_tensor(t) and t.requires_grad for t in inputs) or any(
        p.requires_grad for p in model.parameters()
    )
    backward_checked = False
    drifted = False
    if differentiable:
        with torch.enable_grad():
            out2 = model(*inputs)
            leaf = out2[0] if isinstance(out2, (tuple, list)) else out2
            if leaf.requires_grad:
                leaf.float().sum().backward()
                backward_checked = True
                drifted = any(
                    p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                    for p in model.parameters()
                )
    if drifted:
        raise ValueError("backward produced NaN or Inf gradients")
    return {"torch_cpu_checked": True, "output_shapes": [list(s) for s in shapes], "backward_checked": backward_checked}


def validate_problem(row: dict) -> dict:
    """Full validation of one row: static always, execution when torch exists."""
    facts = validate_static(row["reference_code"])
    facts.update(validate_execution(row["reference_code"]))
    return facts


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------


def write_jsonl(rows: list[dict], path: Path) -> str:
    """Write rows as JSONL and return the SHA-256 of the file bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(row, sort_keys=True, ensure_ascii=True) for row in rows) + "\n"
    data = payload.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def generate(out_dir: Path, validate: bool = True) -> dict:
    """Generate every split, validate it, and write the JSONL files plus a manifest."""
    assert_registries_disjoint()
    report: dict = {"generator_version": GENERATOR_VERSION, "splits": {}, "errors": []}
    if torch is not None:
        torch.set_num_threads(min(8, torch.get_num_threads()))
    for split in SPLITS:
        rows = problems_for(split)
        if len({row["reference_code"] for row in rows}) != len(rows):
            raise ValueError(f"{split} contains duplicate rendered modules")
        if validate:
            for row in rows:
                try:
                    if torch is None:
                        raise RuntimeError("torch is required for CPU validation")
                    torch.manual_seed(row["seed"])
                    row["validation"] = validate_problem(row)
                except Exception as exc:  # noqa: BLE001 - report, do not abort the whole batch
                    report["errors"].append({"task_id": row["task_id"], "error": f"{type(exc).__name__}: {exc}"})
                    row["validation"] = {"torch_cpu_checked": False, "error": str(exc)}
        digest = write_jsonl(rows, out_dir / f"{split}.jsonl")
        report["splits"][split] = {
            "problems": len(rows),
            "families": len(_REGISTRIES[split]),
            "bottleneck_classes": {
                cls: sum(1 for f in _REGISTRIES[split] if f.bottleneck_class == cls)
                for cls in BOTTLENECK_CLASSES
            },
            "torch_cpu_checked": sum(1 for r in rows if r.get("validation", {}).get("torch_cpu_checked")),
            "sha256": digest,
        }
    report["family_ids"] = {split: [f.family_id for f in _REGISTRIES[split]] for split in SPLITS}
    report["ok"] = not report["errors"]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data_cache/op_graphs"))
    parser.add_argument("--no-validate", action="store_true", help="skip the CPU execution check")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    report = generate(args.out, validate=not args.no_validate)
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    for split in SPLITS:
        info = report["splits"][split]
        _log(
            f"{split}: {info['problems']} problems / {info['families']} families "
            f"(cpu checked: {info['torch_cpu_checked']}) sha256={info['sha256'][:16]}"
        )
    if report["errors"]:
        for err in report["errors"][:20]:
            _log(f"VALIDATION FAILED {err['task_id']}: {err['error']}")
        _log(f"{len(report['errors'])} problems failed validation")
        return 1
    _log("all problems validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
