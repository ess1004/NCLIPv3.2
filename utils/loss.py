import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp

from torch.distributions.constraints import positive


class FocalLoss(nn.Module):
    """
    copy from: https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
    This is a implementation of Focal Loss with smooth label cross entropy supported which is proposed in
    'Focal Loss for Dense Object Detection. (https://arxiv.org/abs/1708.02002)'
        Focal_Loss= -1*alpha*(1-pt)*log(pt)
    :param alpha: (tensor) 3D or 4D the scalar factor for this criterion
    :param gamma: (float,double) gamma > 0 reduces the relative loss for well-classified examples (p>0.5) putting more
                    focus on hard misclassified example
    :param smooth: (float,double) smooth value when cross entropy
    :param balance_index: (int) balance class index, should be specific when alpha is float
    :param size_average: (bool, optional) By default, the losses are averaged over each loss element in the batch.
    """

    def __init__(self, apply_nonlin=None, alpha=None, gamma=2, balance_index=0, smooth=1e-5, size_average=True):
        super(FocalLoss, self).__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average

        if self.smooth is not None:
            if self.smooth < 0 or self.smooth > 1.0:
                raise ValueError('smooth value should be in [0,1]')

    def forward(self, logit, target):
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)
        num_class = logit.shape[1]

        if logit.dim() > 2:
            # N,C,d1,d2 -> N,C,m (m=d1*d2*...)
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))
        target = torch.squeeze(target, 1)
        target = target.view(-1, 1)
        alpha = self.alpha

        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_class
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
        elif isinstance(alpha, float):
            alpha = torch.ones(num_class, 1)
            alpha = alpha * (1 - self.alpha)
            alpha[self.balance_index] = self.alpha

        else:
            raise TypeError('Not support alpha type')

        if alpha.device != logit.device:
            alpha = alpha.to(logit.device)

        idx = target.cpu().long()

        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if one_hot_key.device != logit.device:
            one_hot_key = one_hot_key.to(logit.device)

        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth)
        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        gamma = self.gamma

        alpha = alpha[idx]
        alpha = torch.squeeze(alpha)
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt

        if self.size_average:
            loss = loss.mean()
        return loss


class BinaryDiceLoss(nn.Module):
    def __init__(self):
        super(BinaryDiceLoss, self).__init__()

    def forward(self, input, targets):
        # 获取每个批次的大小 N
        N = targets.size()[0]
        # 平滑变量
        smooth = 1
        # 将宽高 reshape 到同一纬度
        input_flat = input.view(N, -1)
        targets_flat = targets.view(N, -1)

        intersection = input_flat * targets_flat
        N_dice_eff = (2 * intersection.sum(1) + smooth) / (input_flat.sum(1) + targets_flat.sum(1) + smooth)
        # 计算一个批次中平均每张图的损失
        loss = 1 - N_dice_eff.sum() / N
        return loss
    
def smooth(arr, lamda1):
    new_array = arr
    arr2 = torch.zeros_like(arr)
    arr2[:, :-1, :] = arr[:, 1:, :]
    arr2[:, -1, :] = arr[:, -1, :]

    new_array2 = torch.zeros_like(new_array)
    new_array2[:, :, :-1] = new_array[:, :, 1:]
    new_array2[:, :, -1] = new_array[:, :, -1]
    loss = (torch.sum((arr2 - arr) ** 2) + torch.sum((new_array2 - new_array) ** 2)) / 2
    return lamda1 * loss

def sparsity(arr, target, lamda2):
    if target == 0:
        loss = torch.mean(torch.norm(arr, dim=0))
    else:
        loss = torch.mean(torch.norm(1-arr, dim=0))
    return lamda2 * loss


# loss_trip(image_features, normal_text_features_ahchor, abnormal_text_features_ahchor)
class TripletLoss(nn.Module):
    def __init__(self, margin=1.0, mode="cos_similarity"):
        super().__init__()
        self.margin = margin
        self.mode = mode

    def forward(self, anchor, normal_text_feature, abnormal_text_feature, label):
        # normal_text_feature, abnormal_text_feature
        text_features = torch.cat([normal_text_feature, abnormal_text_feature], dim=0)

        # text_features [2, 768]
        positive = text_features[label]
        negative = text_features[1 - label]

        # anchor [batch size, dim] , positive [batch size, dim]
        if self.mode == "distance":
            pos_distance = torch.sum((anchor - positive).pow(2), dim=1)
            neg_distance = torch.sum((anchor - negative).pow(2), dim=1)

            loss = torch.relu(pos_distance - neg_distance + self.margin)

        elif self.mode == "cos_similarity":
            anchor = F.normalize(anchor, p=2, dim=1)
            positive = F.normalize(positive, p=2, dim=1)
            negative = F.normalize(negative, p=2, dim=1)
            # 余弦相似度
            pos_similarity = torch.sum(anchor * positive, dim=1)
            neg_similarity = torch.sum(anchor * negative, dim=1)
            # 损失函数
            loss = torch.relu(neg_similarity - pos_similarity + self.margin/2) * 10
        else:
            raise ValueError("mode should be 'cos_similarity' or 'distance'")
        # print(loss)
        return torch.mean(loss)





class FusionLoss(nn.Module):
    def __init__(self, lambda1=3.0, lambda2=1.0, lambda3=1e-3):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3

    def feature_retention_loss(self, F_orig, F_fused):
        """
        计算特征保留损失 (Feature Retention Loss)
        使用均方误差 (MSE) 计算原始特征与融合特征之间的差异
        """
        return F.mse_loss(F_fused, F_orig)

    def entropy_loss(self, F_fused):
        """
        计算信息熵损失 (Information Entropy Loss)
        使用概率分布计算熵
        """
        prob = F.softmax(F_fused, dim=-1)  # 对融合特征最后一维进行归一化
        entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=-1)  # 加上小常数以避免log(0)
        return entropy.mean()

    def forward(self, patch_features, fusion_features):
        """
        计算每个中间层特征和融合后特征的总损失。

        :param patch_features: 中间层特征列表
        :param fusion_features: 融合后的特征
        :return: 综合损失值
        """
        # total_loss = 0
        # for F_orig in patch_features:
        #     L_retention = self.feature_retention_loss(F_orig, fusion_features)
        #     L_entropy = self.entropy_loss(fusion_features)
        #
        #     print("L_retention", self.lambda1 * L_retention, "L_entropy", self.lambda2 * L_entropy)
        #     total_loss += self.lambda1 * L_retention + self.lambda2 * L_entropy
        #
        # return total_loss * self.lambda3


        """
        Rethinking Cross-Attention for Infrared and Visible lmage Fusion
        """
        loss = 0
        for patch_feature in patch_features:
            loss += self.lambda1 * F.l1_loss(fusion_features, patch_feature)
        return loss * self.lambda3


class FusionLoss_Deepseek(nn.Module):
    def __init__(self, lambda1=3.0, lambda2=1.0, lambda3=5e-2, alpha=0.5):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.alpha = alpha  # L1与L2的平衡系数

    def forward(self, patch_features, fusion_features):
        """
        输入:
            patch_features: List[Tensor], 4个中间层特征, 每个形状 [B, N, D] = [8, 1370, 768]
            fusion_features: Tensor, 融合特征, 形状 [B, N, D] = [8, 1370, 768]
        输出:
            loss: Tensor, 标量损失值
        """

        # 获取 fusion_features 的 N 维度大小
        fusion_n = fusion_features.size(1)
        # 获取 patch_features 中第一个特征张量的 N 维度大小（假设所有 patch_features 中张量 N 维度相同）
        patch_n = patch_features[0].size(1)
        # 如果需要，裁剪 fusion_features
        if patch_n < fusion_n:
            fusion_features = fusion_features[:, fusion_n-patch_n:, :]
        # 如果需要，裁剪 patch_features 中的每个特征张量
        elif patch_n > fusion_n:
            cropped_patch_features = []
            for feat in patch_features:
                cropped_feat = feat[:, patch_n-fusion_n:, :]
                cropped_patch_features.append(cropped_feat)

            patch_features = cropped_patch_features

        # 1. 特征一致性损失
        consistency_loss = 0.0
        for feat in patch_features:
            # 计算余弦相似度 [B, N]
            cos_sim = F.cosine_similarity(fusion_features, feat, dim=-1)
            # 平均所有样本和位置的损失
            consistency_loss += (1 - cos_sim.mean())
        consistency_loss /= len(patch_features)  # 除以层数4

        # 2. 对比稀疏损失
        l1_loss = torch.mean(torch.abs(fusion_features))          # L1正则化
        l2_loss = torch.mean(torch.pow(fusion_features, 2))       # L2正则化
        sparsity_loss = l1_loss + self.alpha * l2_loss

        # 3. 总损失
        # print("L_retention", 0. 咋去微软推哦怕自行车v不那么，。、ASSFGHJ][POIUYTREWQ  `1234567890-asdfghjkl？。，吗v从去微软推哦怕【=-098765·1234567890-  去微软推哦怕【】、
        # ‘；立刻脚后跟范德萨在XCVBNM，.zx/self.lambda1 * consistency_loss, "L_entropy", self.lambda2 * sparsity_loss)
        total_loss = self.lambda1 * consistency_loss + self.lambda2 * sparsity_loss
        return total_loss * self.lambda3

if __name__ == '__main__':
    import torch
    import torch.nn.functional as F

    # 生成随机的中间层特征和融合后的特征
    patch_features = []
    for _ in range(4):
        tensor = torch.randn(8, 1369, 768)  # 每个张量的形状是 [8, 1370, 768]
        patch_features.append(tensor)

    fusion_features = torch.randn(8, 1370, 768)  # 融合后的特征
    # fusion_loss = FusionLoss(lambda1=3.0, lambda2=1.0)
    # 计算损失
    # loss = fusion_loss(patch_features, fusion_features)

    # 打印损失
    # print(f"Total Fusion Loss: {loss.item()}")

    # 初始化损失函数
    criterion = FusionLoss_Deepseek(lambda1=3.0, lambda2=1.0, lambda3=5e-3, alpha=0.5)

    # 计算损失
    loss = criterion(patch_features, fusion_features)
    print(f"FusionLoss_Deepseek: {loss.item():.4f}")
