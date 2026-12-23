import torch
import torch.nn as nn
import torch.nn.functional as F

from model.utils import ConvBNAct, LayerScale2d, RMSNorm2d, fuse_submodules, pool_to_size


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast: concatenates 0/1/2/3 sequential 5x5 max-pools."""

    def __init__(self, in_channels, out_channels, kernel_size=5, act='silu'):
        super().__init__()
        hidden = out_channels // 2
        self.cv1 = ConvBNAct(in_channels, hidden, 1)
        self.pool = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        self.cv2 = ConvBNAct(hidden * 4, out_channels, 1, act=act)

    def forward(self, x):
        y0 = self.cv1(x)
        y1 = self.pool(y0)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([y0, y1, y2, y3], dim=1))

    @torch.no_grad()
    def fuse(self):
        self.cv1.fuse()
        self.cv2.fuse()
        return self


class PEG2d(nn.Module):
    """Conditional Positional Encoding Generator: folds `x + dw(x)` into one DWConv on fuse."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.proj = nn.Conv2d(
            channels, channels, kernel_size, stride=1, padding=kernel_size // 2,
            groups=channels, bias=True,
        )
        self._residual = True

    def forward(self, x):
        return x + self.proj(x) if self._residual else self.proj(x)

    @torch.no_grad()
    def fuse(self):
        if self._residual:
            center = self.kernel_size // 2
            self.proj.weight[:, 0, center, center].add_(1.0)
            self._residual = False
        return self


class LinearAttention2d(nn.Module):
    """Gated Softplus(beta=4) linear attention (O(N * d^2)) with multi-scale (3x3 + 7x7) DWConv value branch."""

    def __init__(self, channels, num_heads=4, eps=1e-4, beta=4.0):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.eps = eps
        self.beta = beta
        self.half = channels // 2

        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=True)
        self.dwc_s = nn.Conv2d(self.half, self.half, 3, padding=1, groups=self.half)
        self.dwc_l = nn.Conv2d(channels - self.half, channels - self.half, 7, padding=3, groups=channels - self.half)
        self.global_gate = nn.Conv2d(channels, channels, 1, bias=True)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w

        q, k, v = self.qkv(x).reshape(b, 3, self.num_heads, self.head_dim, n).unbind(dim=1)
        v_2d = v.reshape(b, c, h, w)

        # 1. Global linear attention in FP32 with 1/sqrt(N) scaling for numerical stability
        with torch.amp.autocast('cuda', enabled=False):
            qf = F.softplus(q.float(), beta=self.beta)
            kf = F.softplus(k.float(), beta=self.beta) * (n ** -0.5)
            out = torch.matmul(torch.matmul(v.float(), kf.transpose(-2, -1)), qf)
            denom = (qf * kf.sum(dim=-1, keepdim=True)).sum(dim=-2, keepdim=True) + self.eps
            out = (out / denom).to(v_2d.dtype).reshape(b, c, h, w)

        # 2. Local multi-scale depthwise perceiver on V + gated global-local fusion
        local = torch.cat([self.dwc_s(v_2d[:, :self.half]), self.dwc_l(v_2d[:, self.half:])], dim=1)
        gate = torch.sigmoid(self.global_gate(x))
        return self.proj(gate * out + local)


class LinearAttentionBlock(nn.Module):
    """PEG -> RMSNorm + LinearAttention2d + LayerScale -> RMSNorm + SiLU FFN + LayerScale."""

    def __init__(self, channels, num_heads=4, ffn_ratio=1.5, ls_value=0.1):
        super().__init__()
        hidden = int(channels * ffn_ratio)
        self.peg = PEG2d(channels, kernel_size=3)
        self.norm1 = RMSNorm2d(channels)
        self.attn = LinearAttention2d(channels, num_heads=num_heads)
        self.ls1 = LayerScale2d(channels, ls_value)

        self.norm2 = RMSNorm2d(channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )
        self.ls2 = LayerScale2d(channels, ls_value)

    def forward(self, x):
        x = self.peg(x)
        attn_out = self.attn(self.norm1(x))
        x = x + (self.ls1(attn_out) if self.ls1 is not None else attn_out)
        ffn_out = self.ffn(self.norm2(x))
        x = x + (self.ls2(ffn_out) if self.ls2 is not None else ffn_out)
        return x

    @torch.no_grad()
    def fuse(self):
        self.peg.fuse()
        if self.ls1 is not None:
            self.ls1.fuse_into(self.attn.proj)
            self.ls1 = None
        if self.ls2 is not None:
            self.ls2.fuse_into(self.ffn[-1])
            self.ls2 = None
        return self


class LinearAttentionEncoder(nn.Module):
    """P5 (20x20) encoder: multi-scale (c3+c4+c5) mixing + residual SPPF + LinearAttentionBlock stack."""

    def __init__(self, in_channels=256, out_channels=256, c3_channels=128, c4_channels=128,
                 mix_channels=64, num_heads=4, num_layers=1, ffn_ratio=1.5, ls_value=0.1):
        super().__init__()
        self.mix_c3 = ConvBNAct(c3_channels, mix_channels, 1)
        self.mix_c4 = ConvBNAct(c4_channels, mix_channels, 1)
        self.mix_proj = ConvBNAct(mix_channels * 2 + in_channels, out_channels, 1)
        self.sppf = SPPF(out_channels, out_channels, kernel_size=5, act='none')
        self.sppf_ls = LayerScale2d(out_channels, ls_value)
        self.blocks = nn.Sequential(
            *[LinearAttentionBlock(out_channels, num_heads=num_heads, ffn_ratio=ffn_ratio, ls_value=ls_value)
              for _ in range(num_layers)]
        )

    def forward(self, c3, c4, c5):
        h5, w5 = c5.shape[-2:]
        m3 = pool_to_size(c3, h5, w5, exact_stride=4)
        m4 = pool_to_size(c4, h5, w5, exact_stride=2)
        x = self.mix_proj(torch.cat([self.mix_c3(m3), self.mix_c4(m4), c5], dim=1))
        sppf_out = self.sppf(x)
        x = x + (self.sppf_ls(sppf_out) if self.sppf_ls is not None else sppf_out)
        return self.blocks(x)

    @torch.no_grad()
    def fuse(self):
        fuse_submodules(self)
        if self.sppf_ls is not None:
            self.sppf_ls.fuse_into(self.sppf.cv2.conv)
            self.sppf_ls = None
        return self


class SPDDownsample(nn.Module):
    """Lossless Space-to-Depth (PixelUnshuffle x2) downsample + 1x1 projection + 3x3 DWConv."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pw = ConvBNAct(in_channels * 4, out_channels, 1)
        self.dw = ConvBNAct(out_channels, out_channels, 3, stride=1, padding=1, groups=out_channels)

    def forward(self, x):
        h, w = x.shape[-2:]
        if (h & 1) or (w & 1):
            x = F.pad(x, (0, w & 1, 0, h & 1))
        return self.dw(self.pw(F.pixel_unshuffle(x, 2)))

    @torch.no_grad()
    def fuse(self):
        self.pw.fuse()
        self.dw.fuse()
        return self


class InvertedBottleneck(nn.Module):
    """5x5 inverted bottleneck: 1x1 expand -> 5x5 DWConv -> 1x1 linear project + residual."""

    def __init__(self, channels=256, exp_ratio=2.0, kernel_size=5):
        super().__init__()
        hidden = int(channels * exp_ratio)
        self.expand = ConvBNAct(channels, hidden, 1)
        self.dw = ConvBNAct(hidden, hidden, kernel_size, padding=kernel_size // 2, groups=hidden)
        self.proj = ConvBNAct(hidden, channels, 1, act='none')

    def forward(self, x):
        return x + self.proj(self.dw(self.expand(x)))

    @torch.no_grad()
    def fuse(self):
        self.expand.fuse()
        self.dw.fuse()
        self.proj.fuse()
        return self


class FusionNeck(nn.Module):
    """Multi-scale fusion into stride-16 map: SPD(c3) + lat(c4) + Upsample(lat(e5)) -> 5x5 InvBN.
    Returns `(n3, n4, n5)` where `n3` (stride-16 SPD(c3)) and `n5` (stride-32 lat(e5))
    skip-connect directly to the head's Small/Large paths without 20->40->20 round-trip interpolation.
    """

    def __init__(self, c3_channels=128, c4_channels=128, e5_channels=256,
                 out_channels=256, mid_channels=128, exp_ratio=2.0, kernel_size=5):
        super().__init__()
        self.down3 = SPDDownsample(c3_channels, mid_channels)
        self.lat4 = ConvBNAct(c4_channels, mid_channels, 1)
        self.lat5 = ConvBNAct(e5_channels, mid_channels, 1)
        self.fuse_conv = ConvBNAct(mid_channels * 3, out_channels, 1)
        self.refine = InvertedBottleneck(out_channels, exp_ratio=exp_ratio, kernel_size=kernel_size)

    def forward(self, c3, c4, e5):
        h4, w4 = c4.shape[-2:]
        n3 = self.down3(c3)
        if n3.shape[-2:] != (h4, w4):
            n3 = F.interpolate(n3, size=(h4, w4), mode='bilinear', align_corners=False)
        n4_lat = self.lat4(c4)
        n5 = self.lat5(e5)
        n5_up = F.interpolate(n5, size=(h4, w4), mode='bilinear', align_corners=False)
        n4 = self.refine(self.fuse_conv(torch.cat([n3, n4_lat, n5_up], dim=1)))
        return n3, n4, n5

    @torch.no_grad()
    def fuse(self):
        return fuse_submodules(self)
