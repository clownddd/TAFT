import os
import argparse
import random
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image


# Residual CLIP Adapter
class ClipAdapter(nn.Module):
    def __init__(self, c_in, bottleneck=768):
        super(ClipAdapter, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(c_in, bottleneck, bias=False),
            nn.LeakyReLU(inplace=False)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(bottleneck, c_in, bias=False),
            nn.LeakyReLU(inplace=False)
        )

    def forward(self, x):
        x = self.fc1(x)
        y = self.fc2(x)
        return x, y


class TextProcessor(nn.Module):
    def __init__(self, c_in, bottleneck=768):
        super(TextProcessor, self).__init__()
        dropout_rate = 0.5
        self.fc = nn.Sequential(
            nn.Linear(c_in, 768, bias=False),
            nn.LeakyReLU(inplace=False),
            nn.Dropout(dropout_rate)  # 添加Dropout层
        )

    def forward(self, x):
        x = x + self.fc(x)
        return x


class CLIP_Inplanted2(nn.Module):
    def __init__(self, clip_model, features):
        super().__init__()
        self.clipmodel = clip_model
        self.image_encoder = clip_model.visual
        self.features = features
        self.seg_adapters = nn.ModuleList([ClipAdapter(1024, bottleneck=768) for i in range(len(features))])
        self.det_adapters = nn.ModuleList([ClipAdapter(1024, bottleneck=768) for i in range(len(features))])
        self.normal_text_adapters = nn.ModuleList([TextProcessor(768, 768) for i in range(len(features))])
        self.abnormal_text_adapters = nn.ModuleList([TextProcessor(768, 768) for i in range(len(features))])

    def eval(self):
        self.normal_text_adapters.eval()
        self.abnormal_text_adapters.eval()

    def train(self):
        self.normal_text_adapters.train()
        self.abnormal_text_adapters.train()

    def forward(self, x, normal_feature=None, abnormal_feature=None, useProcessor=False):
        # x = [1, 3, 240, 240]
        x = self.image_encoder.conv1(x)
        # x = [1, 1024, 17, 17]
        x = x.reshape(x.shape[0], x.shape[1], -1)
        # x = [1, 1024, 289]
        x = x.permute(0, 2, 1)
        # x = [1, 289, 1024]

        # self.image_encoder.class_embedding.to(x.dtype) = [1024]
        # torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device) = [1,1,1024]

        x = torch.cat(
            [self.image_encoder.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype,
                                                                          device=x.device),
             x], dim=1)
        # x = [1,290,1024]
        x = x + self.image_encoder.positional_embedding.to(x.dtype)

        x = self.image_encoder.patch_dropout(x)
        x = self.image_encoder.ln_pre(x)

        x = x.permute(1, 0, 2)

        attn_out = []
        seg_patch_tokens = []
        det_patch_tokens = []

        for i in range(24):
            if i + 1 == 12:
                x, attn = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
                attn_out.append(attn)
            else:
                x, attn_map = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
            if (i + 1) in self.features:
                seg_adapt_med, seg_adapt_out = self.seg_adapters[self.features.index(i + 1)](x)
                det_adapt_med, det_adapt_out = self.det_adapters[self.features.index(i + 1)](x)

                x = 0.8 * x + 0.1 * seg_adapt_out + 0.1 * det_adapt_out

                seg_patch_tokens.append(seg_adapt_med)
                det_patch_tokens.append(det_adapt_med)

        B, C, L = attn_out[0].shape
        H = int(math.sqrt(L - 1))
        out_attn = torch.zeros([H, H]).to('cuda')

        for i in range(len(attn)):
            out_attn = out_attn + attn_out[i][0, 0, 1:].view(H, H)
        x = x.permute(1, 0, 2)

        seg_patch_tokens = [seg_patch_tokens[t].permute(1, 0, 2) for t in range(len(seg_patch_tokens))]
        det_patch_tokens = [det_patch_tokens[t].permute(1, 0, 2) for t in range(len(det_patch_tokens))]

        pooled, tokens = self.image_encoder._global_pool(x)
        pooled = self.image_encoder.ln_post(pooled)

        if self.image_encoder.proj is not None:
            pooled = pooled @ self.image_encoder.proj
        text_features = []
        if normal_feature is not None:
            if useProcessor:
                nfs = []

                for i in range(4):
                    x = self.normal_text_adapters[i](normal_feature)
                    nfs.append(x)
                afs = []
                for i in range(4):
                    x = self.abnormal_text_adapters[i](abnormal_feature)
                    afs.append(x)
            else:
                nfs = [normal_feature for i in range(4)]
                afs = [abnormal_feature for i in range(4)]

            for i in range(len(nfs)):
                nfs[i] /= nfs[i].norm(dim=-1, keepdim=True)
                nfs[i] = nfs[i].mean(dim=0)
                nfs[i] /= nfs[i].norm()

            for i in range(len(afs)):
                afs[i] /= afs[i].norm(dim=-1, keepdim=True)
                afs[i] = afs[i].mean(dim=0)
                afs[i] /= afs[i].norm()

            for i in range(len(afs)):
                af = afs[i]
                nf = nfs[i]
                text_feature = torch.stack([nf, af], dim=1)
                text_features.append(text_feature)
        return pooled, seg_patch_tokens, det_patch_tokens, text_features
