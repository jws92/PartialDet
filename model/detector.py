import torch
import torch.nn as nn

from model.backbone import PLKConvBlock, PartialNet
from model.head import AuxFPNHead, MultiScaleHead, SpatialTileP3Head
from model.neck import FusionNeck, LinearAttentionEncoder
from model.utils import RMSNorm2d


class PartialDet(nn.Module):
    """Lightweight object detector:
    PartialNet (c3, c4, c5) -> LinearAttentionEncoder (e5) -> FusionNeck (n3, n4, n5) -> MultiScaleHead (s16, s32).
    Optionally attaches a training-only AuxFPNHead (s8, s16, s32) that is dropped on `fuse()`.
    """

    def __init__(self, num_classes=80, in_channels=3,
                 dims=(128, 128, 256), depths=(1, 2, 2),
                 kernel_sizes=(3, (5, 9), (7, 11)),
                 exp_ratios=(1.5, 1.67, 1.67),
                 down_exp_ratios=(2.0, 2.0, 4.0),
                 pconv_convs=2,
                 stem_channels=64,
                 out_indices=(0, 1, 2),
                 pconv_ratio=0.25, partial_ratio=0.5, ls_value=0.1,
                 neck_channels=256, num_heads=4, enc_layers=1, ffn_ratio=1.5,
                 head_convs=2, reg_channels=96,
                 use_aux_head=False, aux_fpn_channels=96, reg_max=(16, 24), prior_prob=0.01,
                 p3_mode='none', p3_channels=64,
                 p3_tile_size=8, p3_halo=2, p3_top_k=16, p3_reg_max=16, p3_img_size=640):
        super().__init__()
        assert p3_mode in ('none', 'topk'), f"Unknown p3_mode: {p3_mode}"
        self.p3_mode = p3_mode
        self.strides = (16, 32) if p3_mode == 'none' else (8, 16, 32)
        self.aux_strides = (8, 16, 32)
        self.reg_max = reg_max
        c3_ch, c4_ch, c5_ch = (dims[i] for i in out_indices)

        self.backbone = PartialNet(
            in_channels=in_channels, dims=dims, depths=depths,
            kernel_sizes=kernel_sizes, exp_ratios=exp_ratios,
            down_exp_ratios=down_exp_ratios, pconv_convs=pconv_convs,
            stem_channels=stem_channels,
            pconv_ratio=pconv_ratio, partial_ratio=partial_ratio,
            out_indices=out_indices,
        )
        self.encoder = LinearAttentionEncoder(
            in_channels=c5_ch,
            out_channels=neck_channels,
            c3_channels=c3_ch,
            c4_channels=c4_ch,
            num_heads=num_heads,
            num_layers=enc_layers,
            ffn_ratio=ffn_ratio,
            ls_value=ls_value,
        )
        self.neck = FusionNeck(
            c3_channels=c3_ch,
            c4_channels=c4_ch,
            e5_channels=neck_channels,
            out_channels=neck_channels,
        )
        self.head = MultiScaleHead(
            in_channels=neck_channels,
            reg_channels=reg_channels,
            num_classes=num_classes,
            num_convs=head_convs,
            prior_prob=prior_prob,
            reg_max=reg_max,
        )
        self.p3_head = (
            SpatialTileP3Head(
                c3_channels=c3_ch,
                s_feat_channels=128,
                p3_channels=p3_channels,
                num_classes=num_classes,
                prior_prob=prior_prob,
                reg_max=p3_reg_max,
                tile_size=p3_tile_size,
                halo=p3_halo,
                top_k=p3_top_k,
                img_size=p3_img_size,
            )
            if p3_mode == 'topk' else None
        )
        if self.p3_head is not None:
            self.reg_maxs = (p3_reg_max, *self.head.reg_maxs)
            self.reg_scales = (0.5, self.head.small_scale, self.head.large_scale)
        else:
            self.reg_maxs = self.head.reg_maxs
            self.reg_scales = (self.head.small_scale, self.head.large_scale)

        aux_reg_max = int(reg_max[0]) if isinstance(reg_max, (tuple, list)) else int(reg_max)
        self.aux_head = (
            AuxFPNHead(
                in_channels=(c3_ch, c4_ch, neck_channels),
                fpn_channels=aux_fpn_channels,
                num_classes=num_classes,
                prior_prob=prior_prob,
                reg_max=aux_reg_max,
            )
            if use_aux_head else None
        )
        self._init_weights()

    def _init_weights(self):
        # 1. Default Conv / Norm initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, RMSNorm2d):
                nn.init.ones_(m.weight)

        # 2. Transformer-style truncated normal for encoder blocks + conservative global gate bias
        for block in self.encoder.blocks:
            for m in block.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            nn.init.constant_(block.attn.global_gate.bias, -1.0)

        # 3. Damp initial residual scale in PLKConvBlock (zero-cost LayerScale equivalent for FP16 stability)
        for m in self.backbone.modules():
            if isinstance(m, PLKConvBlock):
                nn.init.constant_(m.conv1x1_2.bn.weight, 0.1)

        # 4. Detection prediction heads
        head_preds = (
            self.head.small_cls_pred, self.head.large_cls_pred,
            self.head.small_reg_pred, self.head.large_reg_pred,
        )
        for pred in head_preds:
            nn.init.normal_(pred.weight, std=0.01)
        self.head._init_bias()

        if self.p3_head is not None:
            for pred in (self.p3_head.cls_pred, self.p3_head.reg_pred):
                nn.init.normal_(pred.weight, std=0.01)
            self.p3_head._init_bias()

        if self.aux_head is not None:
            for pred in (*self.aux_head.cls_preds, *self.aux_head.reg_preds):
                nn.init.normal_(pred.weight, std=0.01)
            self.aux_head._init_bias()

    def forward(self, x, return_aux=False):
        c3, c4, c5 = self.backbone(x)
        e5 = self.encoder(c3, c4, c5)
        n3, n4, n5 = self.neck(c3, c4, e5)

        if self.p3_head is not None:
            cls_out, reg_out, s_feat = self.head(n4, n5, n3, return_s_feat=True)
            out = (cls_out, reg_out, self.p3_head(c3, s_feat))
        else:
            out = self.head(n4, n5, n3)

        if return_aux and self.aux_head is not None:
            return out, self.aux_head(c3, c4, e5)
        return out

    @torch.no_grad()
    def fuse(self):
        self.backbone.fuse()
        self.encoder.fuse()
        self.neck.fuse()
        self.head.fuse()
        if self.p3_head is not None:
            self.p3_head.fuse()
        self.aux_head = None
        return self
