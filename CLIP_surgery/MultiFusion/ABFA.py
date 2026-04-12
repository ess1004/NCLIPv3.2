# Attention-Based Feature Aggregation (ABFA)
# 内存需求太大，可能会爆显存
import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.multihead_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads)

    def forward(self, x):
        B, N, C = x.shape
        # 将输入张量的形状从 (B, N, C) 转换为 (N, B, C)，以适应 MultiheadAttention 的输入要求
        x = x.permute(1, 0, 2)

        # 计算自注意力
        attn_output, _ = self.multihead_attn(query=x, key=x, value=x)

        # 将输出张量的形状从 (N, B, C) 转换回 (B, N, C)
        attn_output = attn_output.permute(1, 0, 2)

        return attn_output

class ABFA(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.self_attention = SelfAttention(dim, num_heads)

    def forward(self, features):
        # 假设 features 是一个列表，包含四个特征图
        # 每个特征图的尺寸为 [batch_size, h*w, dim]

        # 将所有特征图拼接在一起
        concatenated_features = torch.cat(features, dim=1)

        # 应用自注意力机制
        attended_features = self.self_attention(concatenated_features)

        # 计算每个特征图的权重
        weights = F.softmax(attended_features, dim=1)

        # 对特征图进行加权融合
        fused_features = sum([w * f for w, f in zip(weights.chunk(len(features), dim=1), features)])

        return fused_features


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
    fusionmodel = ABFA(patch_features[0].shape[2])
    print(fusionmodel(patch_features).shape)  # torch.Size([8, 1370, 768])