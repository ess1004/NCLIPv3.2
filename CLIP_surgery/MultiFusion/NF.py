import torch
import torch.nn as nn

# 占位模块
class NoFusion(nn.Module):
    def __init__(self, dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.dummy_param = nn.Parameter(torch.zeros(1))  # 一个形状为 (1,) 的参数

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different layers
        """
        # 返回最后一个特征的值，以保证维度一致
        return features[-1]

# 占位模块
class NoFusion1(nn.Module):
    def __init__(self, dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.dummy_param = nn.Parameter(torch.zeros(1))  # 一个形状为 (1,) 的参数

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different layers
        """
        # 返回最后一个特征的值，以保证维度一致
        return features[0]

class FusionAvg(nn.Module):
    def __init__(self, dim, num_layers=4, drop_cls_token: bool = False):
        """
        Args:
            drop_cls_token: 如果为 True，则在返回前去除 cls token。
        """
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.dummy_param = nn.Parameter(torch.zeros(1))  # 一个形状为 (1,) 的参数
        self.drop_cls_token = drop_cls_token

    def forward(self, features):
        # 假设各层特征的 token 数量相同，否则可以做截断或其他处理
        # 如果 token 数量不一致，可以选择对齐（例如都去除 cls token后比较）
        x = torch.stack(features, dim=0)  # shape: [num_layers, batch, num_tokens, dim]
        x = x.mean(dim=0)  # 对层进行平均，得到 [batch, num_tokens, dim]
        if self.drop_cls_token and x.size(1) > 1:
            x = x[:, 1:, :]
        return x

class FusionMax(nn.Module):
    def __init__(self, dim, num_layers=4, drop_cls_token: bool = False):
        """
        Args:
            drop_cls_token: 如果为 True，则在返回前去除 cls token。
        """
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim
        self.dummy_param = nn.Parameter(torch.zeros(1))  # 一个形状为 (1,) 的参数
        self.drop_cls_token = drop_cls_token

    def forward(self, features):
        # 同样假设各层特征的 token 数量一致
        x = torch.stack(features, dim=0)  # shape: [num_layers, batch, num_tokens, dim]
        # 取各层对应位置的最大值，注意 torch.max 返回 (values, indices)
        x = x.max(dim=0)[0]  # 得到 [batch, num_tokens, dim]
        if self.drop_cls_token and x.size(1) > 1:
            x = x[:, 1:, :]
        return x


if __name__ == '__main__':
    patch_features = []
    # 创建指定数量的张量并添加到列表中
    for _ in range(4):
        tensor = torch.randn(8, 1370, 768)
        patch_features.append(tensor)

    # 实例化占位模块
    NF = NoFusion(patch_features[0].shape[2])
    print(NF(patch_features).shape)  # 应输出 torch.Size([8, 1370, 768])


    # 使用平均融合
    fusion_avg = FusionAvg(drop_cls_token=False)
    patch_feature_avg = fusion_avg(patch_features)  # 输出 shape: [8, 1369, 768]，去掉了 cls token
    print(patch_feature_avg.shape)  # 应输出 torch.Size([8, 1370, 768])
    # 使用最大值融合
    fusion_max = FusionMax(drop_cls_token=False)
    patch_feature_max = fusion_max(patch_features)  # 输出 shape: [8, 1369, 768]
    print(patch_feature_max.shape)  # 应输出 torch.Size([8, 1370, 768])