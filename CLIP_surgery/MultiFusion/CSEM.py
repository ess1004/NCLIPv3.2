# 交叉尺度增强模块（Cross-Scale Enhancement Module, CSEM）

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleAttention(nn.Module):
    def __init__(self, dim, num_scales):
        super(ScaleAttention, self).__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different scales
        """
        # Concatenate features along the scale dimension
        concat_features = torch.stack(features, dim=1)  # [batchsize, num_scales, h*w, dim]

        # Global average pooling
        gap = torch.mean(concat_features, dim=2)  # [batchsize, num_scales, dim]

        # Scale attention weights
        scale_attn = torch.squeeze(self.fc(gap), dim=-1)  # [batchsize, num_scales]
        scale_attn = torch.sigmoid(scale_attn)  # [batchsize, num_scales]
        scale_attn = scale_attn.unsqueeze(-1).unsqueeze(-1)  # [batchsize, num_scales, 1, 1]

        # Apply scale attention
        weighted_features = concat_features * scale_attn  # [batchsize, num_scales, h*w, dim]

        # Sum over scales
        fused_feature = torch.sum(weighted_features, dim=1)  # [batchsize, h*w, dim]

        return fused_feature


class CSEM(nn.Module):
    def __init__(self, dim, num_scales=4):
        super(CSEM, self).__init__()
        self.scale_attention = ScaleAttention(dim, num_scales)
        self.conv = nn.Conv1d(dim, dim, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different scales
        """
        # Apply scale attention and fuse features
        fused_feature = self.scale_attention(features)  # [batchsize, h*w, dim]

        # Apply 1x1 convolution and activation
        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, dim, h*w]
        fused_feature = self.conv(fused_feature)  # [batchsize, dim, h*w]
        fused_feature = self.relu(fused_feature)
        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, h*w, dim]

        return fused_feature


if __name__ == '__main__':
    patch_features = []
    # 循环创建指定数量的张量并添加到列表中
    for _ in range(4):
        # 创建一个形状为 [8, 1370, 768] 的随机张量
        tensor = torch.randn(8, 1370, 768)
        # tensor = torch.randn(8, 1370, 768)
        # 将张量添加到列表中
        patch_features.append(tensor)

    # print(patch_features[0].shape[2])
    fusionmodel = CSEM(patch_features[0].shape[2])
    print(fusionmodel(patch_features).shape)  # torch.Size([8, 1370, 768])