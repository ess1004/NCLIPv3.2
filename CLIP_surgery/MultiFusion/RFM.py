# 基于残差连接的多层特征融合模块（Residual Fusion Module, RFM）

import torch
import torch.nn as nn


class ResidualFusionModule(nn.Module):
    def __init__(self, dim, num_layers=4):
        super(ResidualFusionModule, self).__init__()
        self.num_layers = num_layers
        self.dim = dim

        # 定义逐层的1×1卷积，用于特征对齐
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=1) for _ in range(num_layers)
        ])

        # 定义用于增强的3×3卷积
        self.enhance_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=3, padding=1) for _ in range(num_layers)
        ])

        self.relu = nn.ReLU()

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different layers
        输出: 融合后的特征，尺寸为 [batchsize, h*w, dim]
        """
        # 初始化融合特征
        fused_feature = features[0].permute(0, 2, 1)  # 初始使用第一层特征，转为 [batchsize, dim, h*w]

        for i in range(self.num_layers):
            # 当前层特征
            layer_feature = features[i].permute(0, 2, 1)  # 转换为 [batchsize, dim, h*w]

            # 特征对齐
            layer_feature = self.conv_layers[i](layer_feature)  # [batchsize, dim, h*w]

            # 残差连接
            fused_feature = self.relu(fused_feature + layer_feature)  # 逐层相加

            # 增强处理
            fused_feature = self.enhance_layers[i](fused_feature)  # [batchsize, dim, h*w]
            fused_feature = self.relu(fused_feature)

        # 转换回 [batchsize, h*w, dim]
        fused_feature = fused_feature.permute(0, 2, 1)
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
    fusionmodel = ResidualFusionModule(patch_features[0].shape[2])
    print(fusionmodel(patch_features).shape)  # torch.Size([8, 1370, 768])