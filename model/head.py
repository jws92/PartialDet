import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.utils import ConvBNAct, decode_reg, dw_sep_conv, fuse_submodules


class DFL(nn.Module):
    """Distribution Focal Loss integral projection: (B, 4*reg_max, H, W) -> (B, 4, H, W)."""

    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max
        self.register_buffer(
            'proj',
            torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1),
            persistent=False,
        )

    def forward(self, x):
        b, _, h, w = x.shape
        # Softmax over `reg_max` bins per side (l, t, r, b), then compute expected value via 1x1 conv
        probs = x.view(b, 4, self.reg_max, h, w).transpose(1, 2).softmax(dim=1).reshape(b, self.reg_max, 4 * h, w)
        return F.conv2d(probs, self.proj.to(dtype=probs.dtype)).view(b, 4, h, w)


class MultiScaleHead(nn.Module):
    """Decoupled 2-slot detection head with stride-16 Small and stride-32 Large branches:
    - Input `n4` (40x40) -> 1x1 `scale_split` -> `s_feat` (128ch + `n3`), `l_feat` (AvgPool2d(2) -> 20x20 + `n5`)
    - Small (stride 16, 40x40): DW-Sep 3x3 x2 cls | Dense 3x3->3x3 (96ch) reg, DFL reg_max=16 (unit 8px)
    - Large (stride 32, 20x20): DW-Sep 3x3 x2 cls | Dense 3x3->5x5 (96ch) reg, DFL reg_max=24 (unit 16px)
    """

    def __init__(self, in_channels=256, branch_channels=128, reg_channels=96, num_classes=80,
                 num_convs=2, prior_prob=0.01, small_scale=None, large_scale=None, reg_max=(16, 24)):
        super().__init__()
        if isinstance(reg_max, (tuple, list)):
            small_rm, large_rm = int(reg_max[0]), int(reg_max[1])
        else:
            small_rm = large_rm = int(reg_max)

        self.reg_maxs = (small_rm, large_rm)
        self.reg_max = small_rm if small_rm == large_rm else self.reg_maxs
        self.small_scale = (0.5 if small_rm > 1 else 1.0) if small_scale is None else float(small_scale)
        self.large_scale = (
            (0.5 if large_rm >= 24 else 0.75) if large_rm > 1 else 1.5
        ) if large_scale is None else float(large_scale)

        branch_convs = max(num_convs, 1)
        self.scale_split = ConvBNAct(in_channels, branch_channels * 2, 1)
        self.large_down = nn.AvgPool2d(kernel_size=2, stride=2)

        # Classification towers (DW-Sep)
        self.small_cls_tower = nn.Sequential(
            *[dw_sep_conv(branch_channels, branch_channels, kernel_size=3) for _ in range(branch_convs)]
        )
        self.large_cls_tower = nn.Sequential(
            *[dw_sep_conv(branch_channels, branch_channels, kernel_size=3) for _ in range(branch_convs)]
        )

        # Regression towers (Dense)
        self.small_reg_tower = nn.Sequential(
            ConvBNAct(branch_channels, reg_channels, 3, padding=1),
            *[ConvBNAct(reg_channels, reg_channels, 3, padding=1) for _ in range(branch_convs - 1)],
        )
        if branch_convs == 1:
            self.large_reg_tower = nn.Sequential(
                ConvBNAct(branch_channels, reg_channels, 5, padding=2),
            )
        else:
            self.large_reg_tower = nn.Sequential(
                ConvBNAct(branch_channels, reg_channels, 3, padding=1),
                *[ConvBNAct(reg_channels, reg_channels, 5, padding=2) for _ in range(branch_convs - 1)],
            )

        # Prediction heads
        self.small_cls_pred = nn.Conv2d(branch_channels, num_classes, 1)
        self.large_cls_pred = nn.Conv2d(branch_channels, num_classes, 1)
        self.small_reg_pred = nn.Conv2d(reg_channels, 4 * small_rm, 1)
        self.large_reg_pred = nn.Conv2d(reg_channels, 4 * large_rm, 1)
        self.dfl_s = DFL(small_rm) if small_rm > 1 else None
        self.dfl_l = DFL(large_rm) if large_rm > 1 else None

        self.prior_prob = prior_prob
        self._init_bias()

    def _init_bias(self):
        bias_init = -math.log((1.0 - self.prior_prob) / self.prior_prob)
        nn.init.constant_(self.small_cls_pred.bias, bias_init)
        nn.init.constant_(self.large_cls_pred.bias, bias_init)
        small_rm, large_rm = self.reg_maxs
        nn.init.constant_(self.small_reg_pred.bias, 0.0 if small_rm > 1 else 1.0)
        nn.init.constant_(self.large_reg_pred.bias, 0.0 if large_rm > 1 else 1.0)

    def forward(self, n4, n5=None, n3=None, return_s_feat=False):
        s_feat, l_feat = self.scale_split(n4).chunk(2, dim=1)
        if n3 is not None:
            s_feat = s_feat + n3
        l_feat = self.large_down(l_feat)
        if n5 is not None:
            l_feat = l_feat + n5

        cls_s = self.small_cls_pred(self.small_cls_tower(s_feat))
        cls_l = self.large_cls_pred(self.large_cls_tower(l_feat))
        raw_s = self.small_reg_pred(self.small_reg_tower(s_feat))
        raw_l = self.large_reg_pred(self.large_reg_tower(l_feat))

        # Return raw DFL logits during training (for DFL loss); decode to distances at eval
        if self.training and (self.dfl_s is not None or self.dfl_l is not None):
            out = ([cls_s, cls_l], [raw_s, raw_l])
            return (*out, s_feat) if return_s_feat else out

        reg_s = decode_reg(raw_s, self.dfl_s, self.small_scale)
        reg_l = decode_reg(raw_l, self.dfl_l, self.large_scale)
        out = ([cls_s, cls_l], [reg_s, reg_l])
        return (*out, s_feat) if return_s_feat else out

    @torch.no_grad()
    def fuse(self):
        return fuse_submodules(self)


class AuxFPNHead(nn.Module):
    """Training-only Top-Down Aux-FPN + 3-scale decoupled head (strides 8, 16, 32).
    Removed on `fuse()` and skipped during `eval()` -> zero inference overhead.
    """

    def __init__(self, in_channels=(128, 128, 256), fpn_channels=96,
                 num_classes=80, prior_prob=0.01, reg_max=16):
        super().__init__()
        self.reg_max = reg_max
        c3_ch, c4_ch, e5_ch = in_channels
        self.lat3 = ConvBNAct(c3_ch, fpn_channels, 1)
        self.lat4 = ConvBNAct(c4_ch, fpn_channels, 1)
        self.lat5 = ConvBNAct(e5_ch, fpn_channels, 1)
        self.fuse4 = dw_sep_conv(fpn_channels, fpn_channels, 3, 1)
        self.fuse3 = dw_sep_conv(fpn_channels, fpn_channels, 3, 1)

        self.cls_towers = nn.ModuleList([dw_sep_conv(fpn_channels, fpn_channels, 3, 1) for _ in range(3)])
        self.reg_towers = nn.ModuleList([dw_sep_conv(fpn_channels, fpn_channels, 3, 1) for _ in range(3)])
        self.cls_preds = nn.ModuleList([nn.Conv2d(fpn_channels, num_classes, 1) for _ in range(3)])
        self.reg_preds = nn.ModuleList([nn.Conv2d(fpn_channels, 4 * reg_max, 1) for _ in range(3)])
        self.dfl = DFL(reg_max) if reg_max > 1 else None
        self.prior_prob = prior_prob
        self._init_bias()

    def _init_bias(self):
        bias_init = -math.log((1.0 - self.prior_prob) / self.prior_prob)
        reg_bias = 0.0 if self.reg_max > 1 else 1.0
        for cls_pred, reg_pred in zip(self.cls_preds, self.reg_preds):
            nn.init.constant_(cls_pred.bias, bias_init)
            nn.init.constant_(reg_pred.bias, reg_bias)

    def forward(self, c3, c4, e5):
        a5 = self.lat5(e5)
        a4 = self.fuse4(self.lat4(c4) + F.interpolate(a5, size=c4.shape[-2:], mode='bilinear', align_corners=False))
        a3 = self.fuse3(self.lat3(c3) + F.interpolate(a4, size=c3.shape[-2:], mode='bilinear', align_corners=False))
        feats = (a3, a4, a5)

        cls_out = [pred(tower(a)) for a, tower, pred in zip(feats, self.cls_towers, self.cls_preds)]
        raw_reg = [pred(tower(a)) for a, tower, pred in zip(feats, self.reg_towers, self.reg_preds)]
        if self.dfl is not None:
            reg_out = raw_reg if self.training else [self.dfl(r) for r in raw_reg]
        else:
            reg_out = [F.softplus(r, beta=2.0) for r in raw_reg]
        return cls_out, reg_out


class SpatialTileP3Head(nn.Module):
    """Spatial Tile MoE P3 head (stride 8) with static Top-K routing for TensorRT.

    Scores `tile_size x tile_size` tiles from `s_feat` (40x40), crops Top-K `c3` tiles with `halo`
    context via `grid_sample(nearest)`, and runs a fused 2-conv decoupled head + MatMul DFL.
    """

    def __init__(self, c3_channels=128, s_feat_channels=128, p3_channels=64,
                 num_classes=80, prior_prob=0.01, reg_max=16, p3_scale=0.5,
                 tile_size=8, halo=2, top_k=16, img_size=640):
        super().__init__()
        assert halo in (0, 1, 2) and tile_size % 2 == 0 and reg_max > 1
        self.num_classes = num_classes
        self.p3_channels = p3_channels
        self.reg_max = reg_max
        self.tile_size = tile_size
        self.halo = halo
        self.top_k = top_k
        self.prior_prob = prior_prob

        # 1-kernel tile router on s_feat (40x40 -> 10x10) + 1x1 lateral proj for 2D s_feat tile residual
        n4_tile = tile_size // 2
        self.router = ConvBNAct(s_feat_channels, 1, n4_tile, stride=n4_tile, act='none')
        self.lat4 = ConvBNAct(s_feat_channels, p3_channels, 1, act='none')

        # Valid-conv padding matched to halo (halo=2: 12->10->8, zero boundary artifact)
        self.stem = ConvBNAct(c3_channels, p3_channels, 3, padding=0 if halo >= 1 else 1, act='none')
        self.branch_conv = ConvBNAct(p3_channels, p3_channels * 2, 3, padding=0 if halo == 2 else 1)
        self.cls_pred = nn.Conv2d(p3_channels, num_classes, 1)
        self.reg_pred = nn.Conv2d(p3_channels, 4 * reg_max, 1)

        self.register_buffer('dfl_proj', torch.arange(reg_max, dtype=torch.float32) * p3_scale, persistent=False)
        self._init_bias()

        self._cached_hw = None
        self._build_tile_tables(img_size // 8, img_size // 8, device=torch.device('cpu'))

    def _init_bias(self):
        bias_init = -math.log((1.0 - self.prior_prob) / self.prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_init)
        nn.init.constant_(self.reg_pred.bias, 0.0)
        if self.router.bn is not None:
            with torch.no_grad():
                self.router.bn.bias.fill_(bias_init)
                self.router.bn.weight.fill_(0.1)

    def _build_tile_tables(self, h3: int, w3: int, device: torch.device):
        ts, patch = self.tile_size, self.tile_size + 2 * self.halo
        stem_out = patch - (2 if self.halo >= 1 else 0)
        stem_halo = self.halo - (1 if self.halo >= 1 else 0)
        gh, gw = h3 // ts, w3 // ts
        n_tiles = gh * gw

        gy, gx = torch.meshgrid(
            torch.arange(gh, device=device, dtype=torch.float32) * ts,
            torch.arange(gw, device=device, dtype=torch.float32) * ts,
            indexing='ij',
        )
        gy, gx = gy.reshape(n_tiles, 1), gx.reshape(n_tiles, 1)

        # Anchor centers per tile in stride-8 pixel coords: (n_tiles, ts*ts, 2)
        oy, ox = torch.meshgrid(
            torch.arange(ts, device=device, dtype=torch.float32) + 0.5,
            torch.arange(ts, device=device, dtype=torch.float32) + 0.5,
            indexing='ij',
        )
        anchors = torch.stack([(gx + ox.reshape(1, -1)) * 8.0, (gy + oy.reshape(1, -1)) * 8.0], dim=-1)
        self.register_buffer('tile_anchors', anchors, persistent=False)

        # Normalized grid_sample coords for c3 patches: (n_tiles, patch, patch, 2)
        py, px = torch.meshgrid(
            torch.arange(patch, device=device, dtype=torch.float32) - self.halo + 0.5,
            torch.arange(patch, device=device, dtype=torch.float32) - self.halo + 0.5,
            indexing='ij',
        )
        c3_x = (gx + px.reshape(1, -1)) * (2.0 / w3) - 1.0
        c3_y = (gy + py.reshape(1, -1)) * (2.0 / h3) - 1.0
        self.register_buffer('tile_grid', torch.stack([c3_x, c3_y], dim=-1).reshape(n_tiles, patch, patch, 2), persistent=False)

        # Normalized grid_sample coords for 2D s_feat residual aligned to stem(c3_tiles): (n_tiles, stem_out, stem_out, 2)
        sy, sx = torch.meshgrid(
            torch.arange(stem_out, device=device, dtype=torch.float32) - stem_halo + 0.5,
            torch.arange(stem_out, device=device, dtype=torch.float32) - stem_halo + 0.5,
            indexing='ij',
        )
        s_x = (gx + sx.reshape(1, -1)) * (2.0 / w3) - 1.0
        s_y = (gy + sy.reshape(1, -1)) * (2.0 / h3) - 1.0
        self.register_buffer('s_grid', torch.stack([s_x, s_y], dim=-1).reshape(n_tiles, stem_out, stem_out, 2), persistent=False)
        self._cached_hw = (h3, w3)

    def forward(self, c3: torch.Tensor, s_feat: torch.Tensor):
        b, c3_ch, h3, w3 = c3.shape
        if self._cached_hw != (h3, w3):
            self._build_tile_tables(h3, w3, device=c3.device)

        k = min(self.top_k, (h3 // self.tile_size) * (w3 // self.tile_size))
        ts, patch = self.tile_size, self.tile_size + 2 * self.halo
        stem_out = patch - (2 if self.halo >= 1 else 0)
        gh, gw = h3 // ts, w3 // ts

        # 1. Single-kernel tile router -> Top-K selection
        tile_logits = self.router(s_feat).flatten(1)
        _, topk_idx = torch.topk(tile_logits, k=k, dim=1, sorted=False)

        # 2. Crop Top-K c3 tiles (nearest) + spatially aligned 2D s_feat residual (bilinear crop+upsample)
        c3_grid = self.tile_grid[topk_idx].to(c3.dtype).reshape(b, k * patch, patch, 2)
        c3_tiles = F.grid_sample(c3, c3_grid, mode='nearest', align_corners=False)
        c3_tiles = c3_tiles.reshape(b, c3_ch, k, patch, patch).permute(0, 2, 1, 3, 4).reshape(b * k, c3_ch, patch, patch)

        s_ch = s_feat.size(1)
        s_grid = self.s_grid[topk_idx].to(s_feat.dtype).reshape(b, k * stem_out, stem_out, 2)
        s_tiles = F.grid_sample(s_feat, s_grid, mode='bilinear', align_corners=False)
        s_tiles = s_tiles.reshape(b, s_ch, k, stem_out, stem_out).permute(0, 2, 1, 3, 4).reshape(b * k, s_ch, stem_out, stem_out)

        # 3. Shared 3x3 stem + 2D s_feat residual + fused decoupled branch conv
        f3 = F.silu(self.stem(c3_tiles) + self.lat4(s_tiles), inplace=True)
        cls_feat, reg_feat = self.branch_conv(f3).chunk(2, dim=1)
        cls_tiles, raw_tiles = self.cls_pred(cls_feat), self.reg_pred(reg_feat)

        n = k * ts * ts
        anchors = self.tile_anchors[topk_idx].reshape(b, n, 2)
        if self.training:
            return cls_tiles, raw_tiles, anchors, tile_logits, (gh, gw, ts)

        # 4. Zero-reformat MatMul DFL -> (B, K*ts*ts, ...)
        cls_flat = cls_tiles.permute(0, 2, 3, 1).reshape(b, n, self.num_classes)
        raw_flat = raw_tiles.permute(0, 2, 3, 1).reshape(b, n, 4, self.reg_max)
        reg_flat = torch.matmul(raw_flat.softmax(dim=-1), self.dfl_proj.to(raw_flat.dtype))
        return cls_flat, reg_flat, anchors

    @torch.no_grad()
    def fuse(self):
        return fuse_submodules(self)
