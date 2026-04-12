# 全局-局部上下文融合模块（Global-Local Context Fusion, GLCF）

import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalLocalContextFusion(nn.Module):
    def __init__(self, dim, num_layers=4, num_heads=8):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.num_heads = num_heads

        # 定义多头自注意力层用于全局上下文建模
        self.global_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])

        # 定义卷积层用于局部上下文建模
        self.local_conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=3, padding=1) for _ in range(num_layers)
        ])

        # 定义融合后的卷积层
        self.fusion_conv = nn.Conv1d(dim, dim, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different layers
        """
        fused_feature = features[0]  # 初始化为第一个特征

        for i in range(self.num_layers):
            feature = features[i]  # 当前层特征 [batchsize, h*w, dim]

            # 全局上下文建模
            # 将 feature 从 [batchsize, h*w, dim] 转换为 [h*w, batchsize, dim] 以适配 MultiheadAttention 的输入格式
            feature = feature.permute(1, 0, 2)  # [h*w, batchsize, dim]
            global_context, _ = self.global_attn_layers[i](feature, feature, feature)  # [batchsize, h*w, dim]
            global_context = global_context.permute(1, 0, 2)  # 将输出转回 [batchsize, h*w, dim]
            feature = feature.permute(1, 0, 2)  # 转回 [batchsize, h*w, dim]

            # 局部上下文建模
            local_context = feature.permute(0, 2, 1)  # [batchsize, dim, h*w]
            local_context = self.local_conv_layers[i](local_context)  # [batchsize, dim, h*w]
            local_context = local_context.permute(0, 2, 1)  # [batchsize, h*w, dim]

            # 特征融合
            combined_context = global_context + local_context  # [batchsize, h*w, dim]
            combined_context = self.relu(combined_context)

            # 更新融合特征
            fused_feature = fused_feature + combined_context  # 残差连接

        # 最终融合
        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, dim, h*w]
        fused_feature = self.fusion_conv(fused_feature)  # [batchsize, dim, h*w]
        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, h*w, dim]
        fused_feature = self.relu(fused_feature)

        return fused_feature


class GlobalLocalContextFusion_Reverse(nn.Module):
    def __init__(self, dim, num_layers=4, num_heads=8):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.num_heads = num_heads

        # 定义多头自注意力层用于全局上下文建模
        self.global_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])

        # 定义卷积层用于局部上下文建模
        self.local_conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=3, padding=1) for _ in range(num_layers)
        ])

        # 定义融合后的卷积层
        self.fusion_conv = nn.Conv1d(dim, dim, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different layers
        """
        fused_feature = features[-1]  # 初始化为第四个特征

        for i in range(self.num_layers):
            feature = features[-i - 1]  # 当前层特征 [batchsize, h*w, dim]

            # 全局上下文建模
            # 将 feature 从 [batchsize, h*w, dim] 转换为 [h*w, batchsize, dim] 以适配 MultiheadAttention 的输入格式
            feature = feature.permute(1, 0, 2)  # [h*w, batchsize, dim]
            global_context, _ = self.global_attn_layers[i](feature, feature, feature)  # [batchsize, h*w, dim]
            global_context = global_context.permute(1, 0, 2)  # 将输出转回 [batchsize, h*w, dim]
            feature = feature.permute(1, 0, 2)  # 转回 [batchsize, h*w, dim]

            # 局部上下文建模
            local_context = feature.permute(0, 2, 1)  # [batchsize, dim, h*w]
            local_context = self.local_conv_layers[i](local_context)  # [batchsize, dim, h*w]
            local_context = local_context.permute(0, 2, 1)  # [batchsize, h*w, dim]

            # 特征融合
            combined_context = global_context + local_context  # [batchsize, h*w, dim]
            combined_context = self.relu(combined_context)

            # 更新融合特征
            fused_feature = fused_feature + combined_context  # 残差连接

        # 最终融合
        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, dim, h*w]
        fused_feature = self.fusion_conv(fused_feature)  # [batchsize, dim, h*w]
        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, h*w, dim]
        fused_feature = self.relu(fused_feature)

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
    fusionmodel = GlobalLocalContextFusion_Reverse(patch_features[0].shape[2])
    print(fusionmodel(patch_features).shape)  # torch.Size([8, 1370, 768])