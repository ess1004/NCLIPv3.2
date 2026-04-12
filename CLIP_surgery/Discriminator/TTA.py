import torch
import torch.nn as nn
import torch.nn.functional as F

from CLIP_surgery import compute_similarity, get_similarity_map_without_Norm
from CLIP_surgery.Discriminator.MHA import is_perfect_square


class PatchFeatureAdjuster(nn.Module):
    def __init__(self, dims=768, n_text=39):
        super().__init__()
        self.weight_layer = nn.Linear(dims, n_text)  # 可学习的权重映射到output_dims
        self.tanh = nn.Tanh()  # tanh激活函数

    def forward(self, patch_features, text_ori_features):
        """
        调整patch特征
        :param patch_features: 图像patch特征，形状为(batch_size, num_patches, dims)
        :param text_features: 文本特征，形状为(n, dims)
        :return: 调整后的patch特征，形状为(batch_size, num_patches, dims)
        """
        # 1. 使用patch特征与可学习权重相乘并通过tanh激活
        adjusted_features = self.tanh(self.weight_layer(patch_features))  # (batch_size, num_patches, n)

        # 2. 与文本特征相乘
        # text_features  # (batch_size, n, dims)
        adjusted_features = torch.matmul(adjusted_features, text_ori_features)  # 结果形状为 [8, 1370, 768] # (batch_size, num_patches, dims)

        # 3. 与原始patch特征做残差连接
        output_features = patch_features + adjusted_features  # (batch_size, num_patches, dims)

        return output_features  # (batch_size, num_patches, dims)


class TestTimeAdapter_X_Text(nn.Module):
    def __init__(self, dims=768, k=10, n_text=39):
        super().__init__()
        self.k = k
        self.TTA = PatchFeatureAdjuster(dims=dims, n_text=n_text)

    def forward(self, patch_features, text_features, text_ori_features, image_size):
        """
        计算图像级异常得分

        参数：
        - image_features: 图像特征，维度为 (batch_size, num_patches + 1, dims)
        - text_features: 文本特征，维度为 (batch_size, num_text_tokens, dims)
        - cross_attention_module: 交叉注意力模块，用于将图像特征和文本特征结合

        返回：
        - anomaly_scores: 图像级异常得分，维度为 (batch_size,)
        :param image_size: 518
        """
        b, n_i, c = patch_features.shape  # batch_size, num_images, feature_dim
        _, n_t, _  = text_ori_features.shape  # num_texts

        # 扩展 text_features 的批次大小以匹配 image_features
        text_ori_features = text_ori_features.expand(b, n_t, c)  # [1, 39, 768]->[8, 39, 768]
        # 使用TTA计算每个patch的特征
        patch_features = self.TTA(patch_features, text_ori_features)  # 维度为 (batch_size, num_patches + 1, dims)

        # 去除CLS Token，只保留patch特征
        # 判断第二维度是否可以直接开方或减一之后可以开方
        if is_perfect_square(n_i):
            pass
        elif is_perfect_square(n_i - 1):
            n_i -= 1  # 调整第二维度
            patch_features = patch_features[:, 1:, :]  # 调整图像特征
        else:
            raise ValueError()
        # 此时patch_features维度为 (batch_size, num_patches, dims)

        # 计算每个patch与文本特征的余弦相似度，作为异常分数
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


class TestTimeAdapter_MLP(nn.Module):
    def __init__(self, dims=768, k=10, n_text=39):
        super().__init__()
        self.k = k
        self.TTA = PatchFeatureAdjuster(dims=dims, n_text=n_text)
        self.intermediate_dims = dims // 2
        self.k = k
        self.layer_norm = nn.LayerNorm(dims)  # 添加LayerNorm
        self.mlp = nn.Sequential(
            nn.Linear(dims, self.intermediate_dims),  # 映射到中间维度
            nn.ReLU(),
            nn.Linear(self.intermediate_dims, 1)  # 最终映射到1
        )

    def forward(self, patch_features, text_features, text_ori_features, image_size):
        """
        计算图像级异常得分
        """
        b, n_i, c = patch_features.shape  # batch_size, num_images, feature_dim
        _, n_t, _ = text_ori_features.shape  # num_texts
        # 扩展 text_features 的批次大小以匹配 image_features
        text_ori_features = text_ori_features.expand(b, n_t, c)  # [1, 39, 768]->[8, 39, 768]

        # 使用TTA计算每个patch的特征
        patch_features = self.TTA(patch_features, text_ori_features)  # 维度为 (batch_size, num_patches + 1, dims)

        # 去除CLS Token，只保留patch特征
        # 判断第二维度是否可以直接开方或减一之后可以开方
        if is_perfect_square(n_i):
            pass
        elif is_perfect_square(n_i - 1):
            n_i -= 1  # 调整第二维度
            patch_features = patch_features[:, 1:, :]  # 调整图像特征
        else:
            raise ValueError()
        # 此时patch_features维度为 (batch_size, num_patches, dims)

        # 计算每个patch的特征经过LayerNorm和MLP后的输出
        patch_features = self.layer_norm(patch_features)  # LayerNorm处理
        patch_anomaly_scores = self.mlp(patch_features).squeeze(-1)  # (batch_size, num_patches)

        # 使用Sigmoid激活函数确保patch_anomaly_scores在0-1范围内
        patch_anomaly_scores = torch.sigmoid(patch_anomaly_scores)  # 将范围变成[0, 1]

        # 计算每张图像中前k个最大patch相似度的平均值，作为图像级别异常得分
        top_k_scores, _ = torch.topk(patch_anomaly_scores, k=self.k, dim=-1, largest=True)
        image_anomaly_scores = top_k_scores.mean(dim=-1)  # (batch_size,)

        similarity = torch.stack((1 - patch_anomaly_scores, patch_anomaly_scores), dim=-1)
        similarity_map = get_similarity_map_without_Norm(similarity, image_size)
        anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0

        return image_anomaly_scores, patch_anomaly_scores, similarity_map, anomaly_map


if __name__ == '__main__':
    # 示例用法
    batch_size = 8
    num_patches = 1369
    dims = 768

    # 随机生成图像特征和文本特征
    image_features = torch.rand(batch_size, num_patches + 1, dims)
    text_ori_features = torch.rand(1, 39, dims)
    text_features = torch.rand(1, 2, dims)

    # 创建异常得分计算器
    anomaly_scorer1 = TestTimeAdapter_MLP(dims=dims)
    anomaly_scorer2 = TestTimeAdapter_X_Text(dims=dims)
    image_size = 518
    # 计算图像级异常得分
    anomaly_scores1, patch_scores1 ,similarity_map1, anomaly_map1 = anomaly_scorer1(patch_features=image_features, text_features=text_features,
                                                   text_ori_features=text_ori_features, image_size=image_size)
    anomaly_scores2, patch_scores2 ,similarity_map2, anomaly_map2 = anomaly_scorer2(patch_features=image_features, text_features=text_features,
                                                   text_ori_features=text_ori_features, image_size=image_size)

    print(anomaly_scores1, patch_scores1.size(), similarity_map1.size(), anomaly_map1.size())  # 输出每个图像的异常得分
    print(anomaly_scores2, patch_scores2.size(), similarity_map2.size(), anomaly_map2.size())  # 输出每个图像的异常得分


