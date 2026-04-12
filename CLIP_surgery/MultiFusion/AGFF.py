# 注意力引导的特征融合模块（Attention-Guided Feature Fusion, AGFF）
# 注意该模块的输出为[batchsize, h*w, dim]
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction_ratio=16):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim // reduction_ratio, bias=False)
        self.fc2 = nn.Linear(dim // reduction_ratio, dim, bias=False)

    def forward(self, x):
        # x: [batchsize, h*w, dim]
        avg_pool = torch.mean(x, dim=1)  # [batchsize, dim]
        max_pool, _ = torch.max(x, dim=1)  # [batchsize, dim]

        # MLP for channel attention
        avg_out = self.fc2(F.relu(self.fc1(avg_pool)))  # [batchsize, dim]
        max_out = self.fc2(F.relu(self.fc1(max_pool)))  # [batchsize, dim]

        # Channel attention weights
        channel_attn = torch.sigmoid(avg_out + max_out).unsqueeze(1)  # [batchsize, 1, dim]
        return x * channel_attn  # [batchsize, h*w, dim]

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        # x: [batchsize, h*w, dim]
        x = x.permute(0, 2, 1).view(x.size(0), x.size(2), int(x.size(1) ** 0.5),
                                    int(x.size(1) ** 0.5))  # [batchsize, dim, h, w]

        # AvgPool and MaxPool on spatial dimensions
        avg_pool = torch.mean(x, dim=1, keepdim=True)  # [batchsize, 1, h, w]
        max_pool, _ = torch.max(x, dim=1, keepdim=True)  # [batchsize, 1, h, w]
        concat = torch.cat([avg_pool, max_pool], dim=1)  # [batchsize, 2, h, w]

        # Spatial attention weights
        spatial_attn = torch.sigmoid(self.conv(concat))  # [batchsize, 1, h, w]
        return x * spatial_attn  # [batchsize, dim, h, w]


class AGFF(nn.Module):
    def __init__(self, dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim

        # Attention modules for each layer
        self.channel_attn = nn.ModuleList([ChannelAttention(dim) for _ in range(num_layers)])
        self.spatial_attn = nn.ModuleList([SpatialAttention() for _ in range(num_layers)])

        # Conv layers to combine features
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=1, padding=0) for _ in range(num_layers)
        ])

        self.relu = nn.ReLU()

    def forward(self, features):
        """
        输入: features 列表，包含ViT中间层的特征，每个特征的尺寸为 [batchsize, h*w, dim]
        输出: 融合后的特征，尺寸为 [batchsize, h*w, dim]
        """
        fused_feature = features[0].permute(0, 2, 1)[:, :, 1:]  # 初始使用第一层特征，转为 [batchsize, dim, h*w]

        for i in range(self.num_layers):
            layer_feature = features[i][:, 1:, :]  # [batchsize, h*w, dim]

            # Apply channel and spatial attention
            layer_feature = self.channel_attn[i](layer_feature)  # [batchsize, h*w, dim]
            layer_feature = layer_feature
            layer_feature = self.spatial_attn[i](layer_feature)  # [batchsize, dim, h, w]
            layer_feature = layer_feature.view(layer_feature.size(0), layer_feature.size(1), -1)  # [batchsize, dim, h*w]

            # 1x1 Conv to align dimensions and fuse
            layer_feature = self.conv_layers[i](layer_feature)  # [batchsize, dim, h*w]
            fused_feature = self.relu(fused_feature + layer_feature)  # Residual connection

        # Convert back to [batchsize, h*w, dim]
        fused_feature = fused_feature.permute(0, 2, 1)
        return fused_feature

class AGFF_Reverse(nn.Module):
    def __init__(self, dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim

        # Attention modules for each layer
        self.channel_attn = nn.ModuleList([ChannelAttention(dim) for _ in range(num_layers)])
        self.spatial_attn = nn.ModuleList([SpatialAttention() for _ in range(num_layers)])

        # Conv layers to combine features
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=1, padding=0) for _ in range(num_layers)
        ])

        self.relu = nn.ReLU()

    def forward(self, features):
        """
        输入: features 列表，包含ViT中间层的特征，每个特征的尺寸为 [batchsize, h*w, dim]
        输出: 融合后的特征，尺寸为 [batchsize, h*w, dim]
        """
        fused_feature = features[-1].permute(0, 2, 1)[:, :, 1:]  # 初始使用第一层特征，转为 [batchsize, dim, h*w]

        for i in range(self.num_layers):
            layer_feature = features[-i-1][:, 1:, :]  # [batchsize, h*w, dim]

            # Apply channel and spatial attention
            layer_feature = self.channel_attn[i](layer_feature)  # [batchsize, h*w, dim]
            layer_feature = layer_feature
            layer_feature = self.spatial_attn[i](layer_feature)  # [batchsize, dim, h, w]
            layer_feature = layer_feature.view(layer_feature.size(0), layer_feature.size(1), -1)  # [batchsize, dim, h*w]

            # 1x1 Conv to align dimensions and fuse
            layer_feature = self.conv_layers[i](layer_feature)  # [batchsize, dim, h*w]
            fused_feature = self.relu(fused_feature + layer_feature)  # Residual connection

        # Convert back to [batchsize, h*w, dim]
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
    fusionmodel = AGFF_Reverse(patch_features[0].shape[2])
    print(fusionmodel(patch_features).shape)  # torch.Size([8, 1370, 768])