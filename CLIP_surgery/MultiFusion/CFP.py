import torch
import torch.nn as nn

# 中心化特征金字塔（Centralized Feature Pyramid，CFP）
# CFP通过引入显式视觉中心（Explicit Visual Center，EVC）机制，捕获全局长距离依赖关系，
# 并结合全局中心化调节（Global Centralized Regulation，GCR），在自上而下的方式中调节特征金字塔，从而提升模型对异常区域的检测能力。
class EVCBlock(nn.Module):
    def __init__(self, dim):
        super(EVCBlock, self).__init__()
        self.global_mlp = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, dim)
        )
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x):
        # x: [batchsize, h*w, dim]
        global_feature = torch.mean(x, dim=1)  # [batchsize, dim]
        global_feature = self.global_mlp(global_feature)  # [batchsize, dim]
        global_feature = global_feature.unsqueeze(1).expand_as(x)  # [batchsize, h*w, dim]

        local_feature = x.permute(0, 2, 1)  # [batchsize, dim, h*w]
        local_feature = self.local_conv(local_feature)  # [batchsize, dim, h*w]
        local_feature = local_feature.permute(0, 2, 1)  # [batchsize, h*w, dim]

        evc_feature = global_feature + local_feature  # [batchsize, h*w, dim]
        return evc_feature

class CFPNet(nn.Module):
    def __init__(self, dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim

        self.evc_blocks = nn.ModuleList([EVCBlock(dim) for _ in range(num_layers)])
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=1) for _ in range(num_layers)
        ])
        self.relu = nn.ReLU()

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different layers
        """
        evc_features = [self.evc_blocks[i](features[i]) for i in range(self.num_layers)]

        fused_feature = evc_features[-1].permute(0, 2, 1)  # [batchsize, dim, h*w]
        for i in range(self.num_layers - 1, -1, -1):
            layer_feature = evc_features[i].permute(0, 2, 1)  # [batchsize, dim, h*w]
            layer_feature = self.conv_layers[i](layer_feature)  # [batchsize, dim, h*w]
            fused_feature = self.relu(fused_feature + layer_feature)  # [batchsize, dim, h*w]

        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, h*w, dim]
        return fused_feature

class CFPNet_Reverse(nn.Module):
    def __init__(self, dim, num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.dim = dim

        self.evc_blocks = nn.ModuleList([EVCBlock(dim) for _ in range(num_layers)])
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(dim, dim, kernel_size=1) for _ in range(num_layers)
        ])
        self.relu = nn.ReLU()

    def forward(self, features):
        """
        features: list of [batchsize, h*w, dim] from different layers
        """
        evc_features = [self.evc_blocks[i](features[i]) for i in range(self.num_layers)]

        fused_feature = evc_features[0].permute(0, 2, 1)  # [batchsize, dim, h*w]
        for i in range(self.num_layers):
            layer_feature = evc_features[i].permute(0, 2, 1)  # [batchsize, dim, h*w]
            layer_feature = self.conv_layers[i](layer_feature)  # [batchsize, dim, h*w]
            fused_feature = self.relu(fused_feature + layer_feature)  # [batchsize, dim, h*w]

        fused_feature = fused_feature.permute(0, 2, 1)  # [batchsize, h*w, dim]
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
    fusionmodel = CFPNet(patch_features[0].shape[2])
    print(fusionmodel(patch_features).shape)  # torch.Size([8, 1370, 768])