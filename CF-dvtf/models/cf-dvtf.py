import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class Patch_Embedding(nn.Module):
    def __init__(self, seq_len, patch_num, patch_len, d_model, d_ff, variate_num):
        super(Patch_Embedding, self).__init__()
        self.pad_num = patch_num * patch_len - seq_len
        self.patch_len = patch_len
        self.linear = nn.Sequential(
            nn.LayerNorm([variate_num, patch_num, patch_len]),
            nn.Linear(patch_len, d_ff),
            nn.LayerNorm([variate_num, patch_num, d_ff]),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.LayerNorm([variate_num, patch_num, d_model]),
            nn.ReLU())

    def forward(self, x):
        x = nn.functional.pad(x, (0, self.pad_num))
        x = x.unfold(2, self.patch_len, self.patch_len)
        x = self.linear(x)
        return x


class De_Patch_Embedding(nn.Module):
    def __init__(self, pred_len, patch_num, d_model, d_ff, variate_num):
        super(De_Patch_Embedding, self).__init__()
        self.linear = nn.Sequential(
            nn.Flatten(2),
            nn.Linear(patch_num * d_model, d_ff),
            nn.LayerNorm([variate_num, d_ff]),
            nn.ReLU(),
            nn.Linear(d_ff, pred_len))

    def forward(self, x):
        x = self.linear(x)
        return x



class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.ms = configs.features == 'MS'
        self.EPS = 1e-5
        patch_len = configs.patch_len
        patch_num = math.ceil(configs.seq_len / patch_len)
        variate_num = 1 if self.ms else configs.dec_in

        # embedding
        self.lam = nn.Parameter(torch.ones([1]) * configs.lam)
        self.gam = nn.Parameter(torch.ones([1]) * configs.gam)

        # 多尺度相关性嵌入（按尺度从粗到细排序）
        self.downsample_factors = [8,4,2,1]  # 21, 42, 84, 168（从粗到细）
        
        # 获取卷积核大小，默认为1
        correlation_kernel_size = getattr(configs, 'correlation_kernel_size', 1)
        self.correlation_embeddings = nn.ModuleList([
            nn.Sequential(
                nn.AvgPool1d(kernel_size=factor, stride=factor),
                nn.Conv1d(configs.dec_in, variate_num, kernel_size=kernel_sizes[i], padding='same'),
            ) for i, factor in enumerate(self.downsample_factors)
        ])

        self.freq_keep_ratio = float(getattr(configs, 'freq_keep_ratio', 0.1))
        self.use_two_input_fusion = bool(getattr(configs, 'use_two_input_fusion', False))
        self.fusion_in_multiplier = 2 if self.use_two_input_fusion else 3
        class FusionBlock(nn.Module):
            def __init__(self, in_c, out_c):
                super().__init__()
                hidden = max(out_c * 4, out_c)
                self.mlp = nn.Sequential(
                    nn.Linear(in_c, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, out_c),
                    nn.Tanh()
                )
                self.gate_proj = nn.Linear(in_c, out_c)

            def forward(self, combined, current):
                cand = self.mlp(combined)
                gate = torch.sigmoid(self.gate_proj(combined))
                fused = gate * cand + (1 - gate) * current.permute(0, 2, 1)
                return fused.permute(0, 2, 1)

        self.fusion_blocks = nn.ModuleList([
            FusionBlock(variate_num * self.fusion_in_multiplier, variate_num)
            for _ in range(len(self.downsample_factors) - 1)
        ])

        self.value_embedding = Patch_Embedding(configs.seq_len, patch_num, patch_len, configs.d_model, configs.d_ff,
                                               variate_num)
        self.pos_embedding = nn.Parameter(torch.randn(1, variate_num, patch_num, configs.d_model))

        # head
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = De_Patch_Embedding(
                configs.pred_len, patch_num, configs.d_model, configs.d_ff, variate_num)

    def forecast(self, x_enc):
        x_enc = x_enc.permute(0, 2, 1)
        # normalization
        x_obj = x_enc[:, [-1], :] if self.ms else x_enc
        mean = torch.mean(x_obj, dim=-1, keepdim=True)
        std = torch.std(x_obj, dim=-1, keepdim=True)
        x_enc = (x_enc - torch.mean(x_enc, dim=-1, keepdim=True)) / (torch.std(x_enc, dim=-1, keepdim=True) + self.EPS)

        # 多尺度处理：从粗尺度到细尺度的渐进融合
        x_obj = x_enc[:, [-1], :] if self.ms else x_enc

        # 获取所有尺度的特征
        scale_features = []
        for corr_embed in self.correlation_embeddings:
            corr_out = corr_embed(x_enc)
            scale_features.append(corr_out)

        # 从最粗尺度开始，逐步融合到细尺度
        fused_feature = scale_features[0]  # 最粗尺度（21）

        for i in range(1, len(self.downsample_factors)):
            # 上采样粗尺度特征到当前尺度
            current_target_length = scale_features[i].size(-1)
            upsampled_coarse = F.interpolate(
                fused_feature,
                size=current_target_length,
                mode='linear',
                align_corners=True
            )

            freq_low = self._fft_low(scale_features[i], keep_ratio=self.freq_keep_ratio)
            if self.fusion_in_multiplier == 3:
                combined = torch.cat([
                    upsampled_coarse.permute(0, 2, 1),
                    scale_features[i].permute(0, 2, 1),
                    freq_low.permute(0, 2, 1)
                ], dim=-1)
            else:
                combined = torch.cat([
                    upsampled_coarse.permute(0, 2, 1),
                    freq_low.permute(0, 2, 1)
                ], dim=-1)

            fused = self.fusion_blocks[i - 1](combined, scale_features[i])

            # 更新融合特征（残差连接）
            fused_feature = fused + scale_features[i]

        # 最终上采样到原始长度
        final_correlation = F.interpolate(
            fused_feature,
            size=x_enc.size(-1),
            mode='linear',
            align_corners=True
        )

        # 融合相关性信息
        x_obj = self.lam * x_obj + (1 - self.lam) * final_correlation
        x_obj = self.gam * self.value_embedding(x_obj) + (1 - self.gam) * self.pos_embedding
        # head
        y_out = self.head(x_obj)
        # de-normalization
        y_out = y_out * std + mean
        y_out = y_out.permute(0, 2, 1)
        return y_out

    def _fft_low(self, x, keep_ratio=0.1):
        X = torch.fft.rfft(x, dim=-1)
        nf = X.size(-1)
        k = max(1, int(nf * keep_ratio))
        X_low = X.clone()
        X_low[..., k:] = 0
        x_low = torch.fft.irfft(X_low, n=x.size(-1), dim=-1)
        return x_low

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc)
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
        return dec_out