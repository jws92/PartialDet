import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + optional SiLU activation, with eval-time Conv+BN fusion."""

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, groups=1, act='silu'):
        super().__init__()
        assert in_channels % groups == 0 and out_channels % groups == 0, (
            f"in_channels ({in_channels}) and out_channels ({out_channels}) must be divisible by groups ({groups})"
        )
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, groups=groups, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True) if act == 'silu' else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return self.act(x)

    @torch.no_grad()
    def fuse(self):
        if self.bn is None:
            return self
        self.conv = nn.utils.fuse_conv_bn_eval(self.conv, self.bn)
        self.bn = None
        return self


class LayerScale2d(nn.Module):
    """Per-channel residual scaling; `.gamma` is excluded from weight decay in the optimizer."""

    def __init__(self, channels, init_value=0.1):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), init_value))

    def forward(self, x):
        return x * self.gamma

    @torch.no_grad()
    def fuse_into(self, conv: nn.Conv2d):
        """Fold per-channel gamma into the preceding Conv2d's weights and bias."""
        gamma = self.gamma.reshape(-1).to(conv.weight)
        conv.weight.mul_(gamma.reshape(-1, 1, 1, 1))
        if conv.bias is not None:
            conv.bias.mul_(gamma)


class RMSNorm2d(nn.Module):
    """Channel-wise RMSNorm for 2D feature maps (B, C, H, W)."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        # Use fused F.rms_norm during training; avoid NHWC permutes during eval/ONNX export
        if self.training and not torch.onnx.is_in_onnx_export():
            return F.rms_norm(
                x.permute(0, 2, 3, 1), (x.shape[1],), self.weight.reshape(-1), self.eps,
            ).permute(0, 3, 1, 2)
        rms = torch.rsqrt((x * x).mean(dim=1, keepdim=True) + self.eps)
        return (x * rms) * self.weight


def dw_sep_conv(in_channels, out_channels=None, kernel_size=3, stride=1):
    """Depthwise-separable convolution block: kxk DWConv + 1x1 PWConv."""
    out_channels = in_channels if out_channels is None else out_channels
    return nn.Sequential(
        ConvBNAct(in_channels, in_channels, kernel_size, stride=stride, padding=kernel_size // 2, groups=in_channels),
        ConvBNAct(in_channels, out_channels, 1),
    )


@torch.no_grad()
def fuse_bn_into_following_conv1x1(bn: nn.BatchNorm2d, conv: nn.Conv2d):
    """Fold a preceding BatchNorm2d (y = scale * x + shift) into the following 1x1 Conv2d."""
    assert not (bn.training or conv.training), "Fusion is only valid in eval mode"
    assert bn.running_mean is not None and bn.running_var is not None

    scale = torch.rsqrt(bn.running_var + bn.eps)
    if bn.weight is not None:
        scale = scale * bn.weight
    shift = -bn.running_mean * scale
    if bn.bias is not None:
        shift = shift + bn.bias

    w = conv.weight
    delta_b = w.reshape(w.size(0), -1) @ shift.to(w)
    if conv.bias is None:
        conv.bias = nn.Parameter(delta_b, requires_grad=w.requires_grad)
    else:
        conv.bias.add_(delta_b.to(conv.bias))
    w.mul_(scale.reshape(1, -1, 1, 1).to(w))


@torch.no_grad()
def fuse_submodules(module: nn.Module):
    """Recursively invoke `.fuse()` on all child submodules that support it."""
    for m in module.modules():
        if m is not module and hasattr(m, 'fuse'):
            m.fuse()
    return module


def resolve_stage_kernels(ks_spec, depth):
    """Expand an int or sequence kernel-size spec to a per-block list of length `depth`."""
    if isinstance(ks_spec, int):
        return [ks_spec] * depth
    return [ks_spec[min(j, len(ks_spec) - 1)] for j in range(depth)]


def pool_to_size(feat, target_h, target_w, exact_stride):
    """Use fast fixed-stride avg_pool2d when shapes divide evenly, else adaptive_avg_pool2d."""
    if feat.shape[-2] == target_h * exact_stride and feat.shape[-1] == target_w * exact_stride:
        return F.avg_pool2d(feat, exact_stride, exact_stride)
    return F.adaptive_avg_pool2d(feat, (target_h, target_w))


def decode_reg(raw, dfl, scale):
    """Decode raw regression logits via DFL expectation (if enabled) or Softplus, then apply scale."""
    dist = dfl(raw) if dfl is not None else F.softplus(raw, beta=2.0)
    return dist * scale
