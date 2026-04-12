import torch
import torch.nn as nn
import torch.nn.functional as F

from CLIP_surgery import compute_similarity, get_similarity_map_without_Norm
from CLIP_surgery.Discriminator.MHA import is_perfect_square


class ori_discriminator(nn.Module):
    def __init__(self, dims=768, k=10, num_heads=8):
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, patch_features, text_features,
                image_features, image_size):
        # patch_feature[8, 1370/1369, 768]
        b, n_i, c = patch_features.shape  # batch_size, num_images, feature_dim
        patch_features = patch_features / patch_features.norm(dim=-1, keepdim=True)
        similarity, _ = compute_similarity(patch_features, text_features[0])

        # 扩展到mask尺寸
        # 判断第二维度是否可以直接开方或减一之后可以开方
        if is_perfect_square(n_i):
            similarity_map = get_similarity_map_without_Norm(similarity, image_size)
        elif is_perfect_square(n_i - 1):
            similarity_map = get_similarity_map_without_Norm(similarity[:, 1:, :], image_size)
        else:
            raise ValueError()
        # similarity_map
        # similarity_map = get_similarity_map_without_Norm(similarity, args.image_size)

        # 图像Image级部分计算异常概率预测
        text_probs = image_features.unsqueeze(1) @ text_features.permute(0, 2, 1)  # 乘法后的结果是[batch_size, 1, 2]，表示图像与每个文本特征的相似度。
        text_probs = (text_probs[:, 0, ...] / 0.07).softmax(-1)
        image_anomaly_scores = text_probs[:, 1]  # 图像级异常预测概率

        # 异常mask
        anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0

        return image_anomaly_scores, similarity[..., 1], similarity_map, anomaly_map

if __name__ == '__main__':
    # 示例用法
    batch_size = 8
    num_patches = 1369
    dims = 768

    # 随机生成图像特征和文本特征
    patch_features = torch.rand(batch_size, num_patches + 1, dims)
    image_features = torch.rand(batch_size, dims)
    text_ori_features = torch.rand(1, 39, dims)
    text_features = torch.rand(1, 2, dims)

    # 创建异常得分计算器
    anomaly_scorer1 = ori_discriminator(dims=dims)
    image_size = 518
    # 计算图像级异常得分
    anomaly_scores1, patch_scores1 ,similarity1, anomaly_map1 = anomaly_scorer1(patch_features=patch_features, text_features=text_features,
                                                   image_features=image_features, image_size=image_size)

    print(anomaly_scores1, patch_scores1.size(), similarity1.size(), anomaly_map1.size())  # 输出每个图像的异常得分

