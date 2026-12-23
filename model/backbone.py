import torch
import torch.nn as nn

from model.utils import (
    ConvBNAct,
    fuse_bn_into_following_conv1x1,
    fuse_submodules,
    resolve_stage_kernels,
)


class PConvBlock(nn.Module):
    """FasterNet-style Partial Convolution block:
    applies dense 3x3 conv(s) to a channel subset (`partial_ratio`), leaves the rest untouched,
    then mixes all channels with a 1x1 inverted MLP + residual shortcut.
    """

    def __init__(self, channels, kernel_size=3, partial_ratio=0.25, exp_ratio=1.5, num_convs=1):
        super().__init__()
        self.c_p = max(1, int(channels * partial_ratio + 0.5))
        hidden = int(channels * exp_ratio + 0.5)
        pad = kernel_size // 2

        if num_convs > 1:
            self.pconv = nn.Sequential(
                *[ConvBNAct(self.c_p, self.c_p, kernel_size, 1, pad) for _ in range(num_convs - 1)],
                nn.Conv2d(self.c_p, self.c_p, kernel_size, 1, pad, bias=False),
            )
        else:
            self.pconv = nn.Conv2d(self.c_p, self.c_p, kernel_size, 1, pad, bias=False)
        self.pw1 = ConvBNAct(channels, hidden, 1)
        self.pw2 = ConvBNAct(hidden, channels, 1, act='none')

    def forward(self, x):
        if self.training or torch.onnx.is_in_onnx_export():
            y = torch.cat([self.pconv(x[:, :self.c_p]), x[:, self.c_p:]], dim=1)
            return x + self.pw2(self.pw1(y))

        # Eval zero-copy path: avoid full-tensor torch.cat by temporarily writing into the active slice
        x_p = x[:, :self.c_p].clone()
        x[:, :self.c_p] = self.pconv(x_p)
        out = self.pw2(self.pw1(x))
        x[:, :self.c_p] = x_p
        return out.add_(x)

    @torch.no_grad()
    def fuse(self):
        if isinstance(self.pconv, nn.Sequential):
            for m in self.pconv:
                if hasattr(m, 'fuse'):
                    m.fuse()
        self.pw1.fuse()
        self.pw2.fuse()
        return self


class PLKConvBlock(nn.Module):
    """Partial Large-Kernel Conv block (50% large depthwise conv + 50% identity) with SwiGLU FFN."""

    def __init__(self, in_channels, out_channels,
                 kernel_size=9, partial_ratio=0.5, exp_ratio=1.67):
        super().__init__()
        hidden = int(in_channels * exp_ratio + 0.5)
        self.c_l = max(1, int(in_channels * partial_ratio + 0.5))
        self.c_r = in_channels - self.c_l
        self.kernel_size = kernel_size

        self.plk_conv = nn.Conv2d(self.c_l, self.c_l, kernel_size, 1, kernel_size // 2, groups=self.c_l, bias=False)
        self._residual_plk = True

        self.norm = nn.BatchNorm2d(in_channels)
        self.conv1x1_1 = ConvBNAct(in_channels, hidden * 2, 1, act='none')
        self.act = nn.SiLU()
        self.conv1x1_2 = ConvBNAct(hidden, out_channels, 1, act='none')

    def _swiglu(self, x):
        x_val, x_gate = self.conv1x1_1(x).chunk(2, dim=1)
        return self.conv1x1_2(x_val * self.act(x_gate))

    def forward(self, x):
        if self.training or self.c_r == 0 or torch.onnx.is_in_onnx_export():
            shortcut = x
            x_l = x[:, :self.c_l]
            y_l = self.plk_conv(x_l)
            x_l = x_l + y_l if self._residual_plk else y_l
            y = torch.cat([x_l, x[:, self.c_l:]], dim=1) if self.c_r > 0 else x_l
            if self.norm is not None:
                y = self.norm(y)
            return shortcut + self._swiglu(y)

        # Eval zero-copy path: temporarily replace the active slice, restore before residual add
        x_l = x[:, :self.c_l].clone()
        y_l = self.plk_conv(x_l)
        x[:, :self.c_l] = x_l + y_l if self._residual_plk else y_l
        y = self.norm(x) if self.norm is not None else x
        out = self._swiglu(y)
        x[:, :self.c_l] = x_l
        return out.add_(x)

    @torch.no_grad()
    def fuse(self):
        # 1. Fold `x_l + plk_conv(x_l)` into the center weight of the depthwise kernel
        if self._residual_plk:
            center = self.kernel_size // 2
            self.plk_conv.weight[:, 0, center, center].add_(1.0)
            self._residual_plk = False

        # 2. Fuse conv1x1_1's own BN, then fold preceding `self.norm` into conv1x1_1
        self.conv1x1_1.fuse()
        if self.norm is not None:
            fuse_bn_into_following_conv1x1(self.norm, self.conv1x1_1.conv)
            self.norm = None

        self.conv1x1_2.fuse()
        return self


class OverlappedPatchify(nn.Module):
    """Inverted-bottleneck 2x downsampler: 1x1 expand -> 3x3 s=2 DWConv -> 1x1 linear ConvBN."""

    def __init__(self, in_channels, out_channels, exp_ratio=4.0):
        super().__init__()
        exp_channels = int(in_channels * exp_ratio + 0.5)
        self.pwconv1 = ConvBNAct(in_channels, exp_channels, 1)
        self.dwconv = ConvBNAct(exp_channels, exp_channels, 3, stride=2, padding=1, groups=exp_channels)
        self.pwconv2 = ConvBNAct(exp_channels, out_channels, 1, act='none')

    def forward(self, x):
        return self.pwconv2(self.dwconv(self.pwconv1(x)))

    @torch.no_grad()
    def fuse(self):
        self.pwconv1.fuse()
        self.dwconv.fuse()
        self.pwconv2.fuse()
        return self


class Stem(nn.Module):
    """3-stage stride-8 stem: 3x3 s=2 (3->16, SiLU) -> 3x3 s=2 (16->64, SiLU) -> OverlappedPatchify (64->out)."""

    def __init__(self, in_channels, out_channels, mid_channels=16, stem_channels=64, down_exp_ratio=2.0):
        super().__init__()
        self.conv1 = ConvBNAct(in_channels, mid_channels, kernel_size=3, stride=2, padding=1, act='silu')
        self.conv2 = ConvBNAct(mid_channels, stem_channels, kernel_size=3, stride=2, padding=1, act='silu')
        self.down = OverlappedPatchify(stem_channels, out_channels, exp_ratio=down_exp_ratio)

    def forward(self, x):
        return self.down(self.conv2(self.conv1(x)))

    @torch.no_grad()
    def fuse(self):
        self.conv1.fuse()
        self.conv2.fuse()
        self.down.fuse()
        return self


class PartialNet(nn.Module):
    """3-stage hierarchical backbone (strides 8, 16, 32 -> c3, c4, c5):
    - Stem (s=8): 3->16->64 (3x3 s=2) + OverlappedPatchify (64->dims[0])
    - Stage 0 (s=8):  PConvBlock (fast local texture extraction)
    - Stage 1 (s=16) & Stage 2 (s=32): PLKConvBlock (large-kernel context + SwiGLU)
    """

    def __init__(self, in_channels=3, dims=(128, 128, 256),
                 depths=(1, 2, 2),
                 kernel_sizes=(3, (5, 9), (7, 11)),
                 exp_ratios=(1.5, 1.67, 1.67),
                 down_exp_ratios=(2.0, 2.0, 4.0),
                 pconv_convs=2,
                 stem_channels=64,
                 pconv_ratio=0.25, partial_ratio=0.5, out_indices=(0, 1, 2)):
        super().__init__()
        self.out_indices = out_indices
        num_stages = len(dims)
        pconv_num = pconv_convs[0] if isinstance(pconv_convs, (tuple, list)) else int(pconv_convs)

        self.downsample_layers = nn.ModuleList([
            Stem(in_channels, dims[0], stem_channels=stem_channels, down_exp_ratio=down_exp_ratios[0]),
            *[
                OverlappedPatchify(dims[i], dims[i + 1], exp_ratio=down_exp_ratios[i + 1])
                for i in range(num_stages - 1)
            ],
        ])

        self.stages = nn.ModuleList()
        for i in range(num_stages):
            stage_ks = resolve_stage_kernels(kernel_sizes[i], depths[i])
            if i == 0:
                blocks = [
                    PConvBlock(
                        dims[i], stage_ks[j],
                        partial_ratio=pconv_ratio, exp_ratio=exp_ratios[i],
                        num_convs=pconv_num,
                    )
                    for j in range(depths[i])
                ]
            else:
                blocks = [
                    PLKConvBlock(
                        dims[i], dims[i], stage_ks[j],
                        partial_ratio=partial_ratio, exp_ratio=exp_ratios[i],
                    )
                    for j in range(depths[i])
                ]
            self.stages.append(nn.Sequential(*blocks))

    def forward(self, x):
        outs = []
        for i, (down, stage) in enumerate(zip(self.downsample_layers, self.stages)):
            x = stage(down(x))
            if i in self.out_indices:
                outs.append(x)
        return outs

    @torch.no_grad()
    def fuse(self):
        return fuse_submodules(self)
