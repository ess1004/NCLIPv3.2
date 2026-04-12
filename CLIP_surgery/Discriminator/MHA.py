import torch
import torch.nn as nn
import torch.nn.functional as F

from CLIP_surgery import compute_similarity, get_similarity_map_without_Norm


class CrossAttention(nn.Module):
    def __init__(self, dims, num_heads=8):
        super(CrossAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim=dims, num_heads=num_heads, batch_first=True)
        self.layer_norm1 = nn.LayerNorm(dims)  # 第一层归一化
        self.layer_norm2 = nn.LayerNorm(dims)  # 第二层归一化
        self.fc = nn.Linear(dims, dims)  # 可选的后置全连接层（可移除）

    def forward(self, image_features, text_features):
        # 1. Cross-Attention: Image (Query), Text (Key & Value)
        attn_output, _ = self.multihead_attn(query=image_features, key=text_features, value=text_features)

        # 2. Add & Norm (Residual Connection and LayerNorm)
        residual1 = image_features  # 残差连接
        attn_output = self.layer_norm1(attn_output + residual1)

        # 3. Feed-Forward Network (Optional, including Residual Connection)
        residual2 = attn_output
        ffn_output = self.fc(attn_output)  # 线性变换
        output = self.layer_norm2(ffn_output + residual2)

        return output

class MultiHeadAttention_X_Text(nn.Module):
    def __init__(self, dims=768, k=10, num_heads=8):
        super().__init__()
        self.k = k
        self.MHA = CrossAttention(dims=dims, num_heads=num_heads)

    def forward(self, patch_features, text_features, text_ori_features, image_size):
        """
        计算图像级异常得分
        参数：
        - image_features: 图像特征，维度为 (batch_size, num_patches + 1, dims)
        - text_ori_features: 文本特征，维度为 (1, num_texts, dims)
        - cross_attention_module: 交叉注意力模块，用于将图像特征和文本特征结合
        """
        b, n_i, c = patch_features.shape  # batch_size, num_images, feature_dim
        _, n_t, _  = text_ori_features.shape  # num_texts

        # 扩展 text_features 的批次大小以匹配 image_features
        text_ori_features = text_ori_features.expand(b, n_t, c)  # [1, 39, 768]
        # 使用交叉注意力模块计算每个patch的特征
        patch_features = self.MHA(patch_features, text_ori_features)  # 维度为 (batch_size, num_patches + 1, dims)

        # 判断第二维度是否可以直接开方或减一之后可以开方
        if is_perfect_square(n_i):
            pass
        elif is_perfect_square(n_i - 1):
            n_i -= 1  # 调整第二维度
            patch_features = patch_features[:, 1:, :]  # 调整图像特征
        else:
            raise ValueError()

        # [8, 1369, 2]
        similarity, _ = compute_similarity(patch_features, text_features[0])

        # 对每个图像的patch分数排序，取前十个最大的patch分数
        patch_anomaly_scores = (similarity[..., 1] + 1 - similarity[..., 0]) / 2.0
        topk_values, _ = torch.topk(patch_anomaly_scores, k=self.k, dim=-1)  # 维度为 (batch_size, 10)

        # 计算前十个patch分数的平均值，作为图像级异常得分
        image_anomaly_scores = torch.mean(topk_values, dim=-1)  # 维度为 (batch_size,)

        similarity_map = get_similarity_map_without_Norm(similarity, image_size)
        anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0

        return image_anomaly_scores, patch_anomaly_scores, similarity_map, anomaly_map

class MultiHeadAttention_MLP(nn.Module):
    def __init__(self, dims=768, k=10, num_heads=8):
        super().__init__()
        self.intermediate_dims = dims // 2
        # 消融实验
        # self.intermediate_dims = dims * 2
        self.k = k
        self.layer_norm = nn.LayerNorm(dims)  # 添加LayerNorm
        self.mlp = nn.Sequential(
            nn.Linear(dims, self.intermediate_dims),  # 映射到中间维度
            nn.ReLU(),
            nn.Linear(self.intermediate_dims, 1)  # 最终映射到1
        )
        self.MHA = CrossAttention(dims=dims, num_heads=num_heads)

    def forward(self, patch_features, text_features, text_ori_features, image_size):
        """
        根据patch特征和文本特征计算图像级别的异常得分
        :param patch_features: 图像patch特征，形状为(batch_size, num_patches, dim)
        :param text_features: 合并后的文本特征，形状为(batch_size, dim)
        :param text_ori_features:形状为(batch_size, n, dim)
        :return: 图像级异常得分，形状为(batch_size,)
        """
        b, n_i, c = patch_features.shape  # batch_size, num_images, feature_dim
        _, n_t, _  = text_ori_features.shape  # num_texts

        # 扩展 text_features 的批次大小以匹配 image_features
        text_ori_features = text_ori_features.expand(b, n_t, c)  # [1, 39, 768]->[8, 39, 768]
        # 使用交叉注意力模块计算每个patch的特征
        patch_features = self.MHA(patch_features, text_ori_features)  # 维度为 (batch_size, num_patches + 1, dims)

        # 判断第二维度是否可以直接开方或减一之后可以开方
        if is_perfect_square(n_i):
            pass
        elif is_perfect_square(n_i - 1):
            n_i -= 1  # 调整第二维度
            patch_features = patch_features[:, 1:, :]  # 调整图像特征
        else:
            raise ValueError()

        # 计算每个patch的特征经过LayerNorm和MLP后的输出
        # patch_features = self.layer_norm(patch_features)  # LayerNorm处理(这里可省略)
        patch_anomaly_scores = self.mlp(patch_features).squeeze(-1)  # (batch_size, num_patches)

        # 使用Sigmoid激活函数确保patch_anomaly_scores在0-1范围内
        patch_anomaly_scores = torch.sigmoid(patch_anomaly_scores)  # 将范围变成[0, 1]

        # 计算每张图像中前k个最大patch相似度的平均值，作为图像级别异常得分

        # ablation 使用前5%
        # num_patches = patch_anomaly_scores.size(1)
        # top_k = max(1, int(num_patches * 0.01))  # 至少选取1个patch
        # # top_k = 1
        # self.k = top_k

        top_k_scores, _ = torch.topk(patch_anomaly_scores, k=self.k, dim=-1, largest=True)
        image_anomaly_scores = top_k_scores.mean(dim=-1)  # (batch_size,)

        similarity = torch.stack((1 - patch_anomaly_scores, patch_anomaly_scores), dim=-1)
        similarity_map = get_similarity_map_without_Norm(similarity, image_size)
        anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0

        # [8]; [8, 1369]; [8, 518, 518, 2]; [8, 518, 518]
        return image_anomaly_scores, patch_anomaly_scores, similarity_map, anomaly_map

import math
# 检查是否为完全平方数
def is_perfect_square(n):
    sqrt_n = math.sqrt(n)
    return sqrt_n.is_integer()


if __name__ == '__main__':
    # 示例用法
    batch_size = 8
    num_patches = 1369
    dims = 768
    # 随机生成图像特征和文本特征
    image_features = torch.rand(batch_size, num_patches + 1, dims)
    text_ori_features = torch.rand(1, 39, dims)
    text_features = torch.rand(1, 2, dims)
    image_size = 518
    # 创建异常得分计算器
    anomaly_scorer1 = MultiHeadAttention_X_Text(dims=dims)
    anomaly_scorer2 = MultiHeadAttention_MLP(dims=dims)

    # 计算图像级异常得分
    anomaly_scores1, patch_scores1 ,similarity1, anomaly_map1 = anomaly_scorer1(patch_features=image_features, text_features=text_features,
                                                   text_ori_features=text_ori_features, image_size=image_size)
    anomaly_scores2, patch_scores2 ,similarity2, anomaly_map2 = anomaly_scorer2(patch_features=image_features, text_features=text_features,
                                                   text_ori_features=text_ori_features, image_size=image_size)
    print(anomaly_scores1, patch_scores1.size(), similarity1.size(), anomaly_map1.size())  # 输出每个图像的异常得分
    print(anomaly_scores2, patch_scores2.size(), similarity2.size(), anomaly_map2.size())  # 输出每个图像的异常得分
