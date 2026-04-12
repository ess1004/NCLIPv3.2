import torch
import torch.nn as nn

# CFNet
class CascadeFusionNetwork(nn.Module):
    def __init__(self, dim, num_layers=4):
        super(CascadeFusionNetwork, self).__init__()
        self.num_layers = num_layers
        self.dim = dim

        # 创建每层的卷积层，保持输入和输出的维度不变
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=1, padding=0) for _ in range(num_layers - 1)
        ])

        # ReLU激活函数，增强特征的非线性表达能力
        self.relu = nn.ReLU()

    def forward(self, features):
        """
        输入: features 列表，包含ViT中间层的特征，每个特征的尺寸为 [batchsize, h*w, dim]
        输出: 融合后的特征，尺寸为 [batchsize, h*w, dim]
        """
        # 将每层特征从 [batchsize, h*w, dim] 转换为 [batchsize, dim, h*w]，方便卷积操作
        fused_feature = features[-1].permute(0, 2, 1)  # 初始使用第一层特征

        # 级联融合每一层特征
        for i in range(self.num_layers - 1):  # 从最深层慢慢叠加浅层特征
            layer_feature = features[self.num_layers - 1 - i].permute(0, 2, 1)  # 转换为 [batchsize, dim, h*w]

            # 使用 1x1 卷积融合当前层特征，并进行残差连接
            layer_feature = self.conv_layers[i](layer_feature)
            fused_feature = self.relu(fused_feature + layer_feature)  # 融合并激活

        # 将最终特征转换回 [batchsize, h*w, dim] 以匹配输出要求
        fused_feature = fused_feature.permute(0, 2, 1)

        return fused_feature

# CFNet_R
class CascadeFusionNetwork_Reverse(nn.Module):
    def __init__(self, dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim

        # 创建每层的卷积层，保持输入和输出的维度不变
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=1, padding=0) for _ in range(num_layers - 1)
        ])

        # ReLU激活函数，增强特征的非线性表达能力
        self.relu = nn.ReLU()

    def forward(self, features):
        """
        输入: features 列表，包含ViT中间层的特征，每个特征的尺寸为 [batchsize, h*w, dim]
        输出: 融合后的特征，尺寸为 [batchsize, h*w, dim]
        """
        # 将每层特征从 [batchsize, h*w, dim] 转换为 [batchsize, dim, h*w]，方便卷积操作
        fused_feature = features[0].permute(0, 2, 1)  # 初始使用第一层特征

        # 级联融合每一层特征
        for i in range(self.num_layers - 1):  # 从最浅层慢慢叠加深层特征
            layer_feature = features[i + 1].permute(0, 2, 1)  # 转换为 [batchsize, dim, h*w]

            # 使用 1x1 卷积融合当前层特征，并进行残差连接
            layer_feature = self.conv_layers[i](layer_feature)
            fused_feature = self.relu(fused_feature + layer_feature)  # 融合并激活

        # 将最终特征转换回 [batchsize, h*w, dim] 以匹配输出要求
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
    fusionmodel = CascadeFusionNetwork_Reverse(patch_features[0].shape[2])
    print(fusionmodel(patch_features).shape)  # torch.Size([8, 1370, 768])