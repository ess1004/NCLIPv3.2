import torch
import torch.nn as nn
import torch.nn.functional as F

class ResAdapter(nn.Module):
    def __init__(self, input_dim, reduction=2, dropout=0.1):
        super().__init__()
        self.hidden_dim = input_dim // reduction

        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(self.hidden_dim, input_dim)

    def forward(self, x, is_training):
        residual = x
        x = self.fc1(x)
        x = self.relu(x)
        if is_training:
            x = self.dropout(x)
        x = self.fc2(x)
        x += residual
        x = self.relu(x)

        return x

class TextAdapter(nn.Module):
    # text_embeddings [462, 640, 2]即(N_prompts, embedding_dim, N_states)
    def __init__(self, text_embeddings, label=None, beta=5.5):
        super().__init__()
        text_embeddings = torch.cat((text_embeddings[...,0],text_embeddings[...,1]),dim=0)
        self.ad = torch.nn.Linear(text_embeddings.shape[1], text_embeddings.shape[0])
        self.text_embeddings = text_embeddings
        #self.weights = nn.Parameter(text_embeddings)
        #self.label = F.one_hot(label.to(torch.int64)).float()
        self.noise_level = 1
        self.mask_ratio = 0.25
        self.beta = beta

    #def init_parameter(self,):
        #self.ad.weight.data = self.text_embeddings
        #self.weights.data = self.text_embeddings

    def adapter(self,img):
        img = img / img.norm(dim=-1, keepdim=True)   # [2, 225, 640]
        # self.ad: in:640, out:924
        affinity = self.ad(img)
        affinity = torch.tanh(affinity)
        output = F.linear(affinity, self.text_embeddings.t())
        return output

    # def mask_aug(self, true_feats):
    #     N, H, W, C = true_feats.shape
    #
    #     ids_noise = torch.rand(N, H*W, device=true_feats.device)
    #     ids_shuffle = torch.argsort(ids_noise, dim=1)
    #     ids_restore = torch.argsort(ids_shuffle, dim=1)
    #     len_mask = int(H*W * self.mask_ratio)
    #
    #     noise = torch.normal(0, 0.05 * 1.1**2, true_feats.shape).to(true_feats.device)
    #     fake_feats = [true_feats]
    #     noise_masks = []
    #     for i in range(int(1/self.mask_ratio)):
    #         mask = torch.zeros([N, H*W], device=true_feats.device)
    #         if i != int(1/self.mask_ratio):
    #             mask[:, i*len_mask:(i+1)*len_mask] = 1
    #         else:
    #             mask[:, i*len_mask:] = 1
    #         noise_mask = torch.gather(mask, dim=1, index=ids_restore)
    #         noise_masks.append(noise_mask)
    #         fake_feat = true_feats + noise*noise_mask.view(N,H,W,1)
    #         fake_feats.append(fake_feat)
    #     return torch.stack(fake_feats,dim=0).view(-1, H, W, C), torch.stack(noise_masks,dim=0).view(-1,H,W,1)
    #
    # def aug(self, true_feat):
    #     N, H, W, C = true_feat.shape
    #     feat_list = [true_feat]
    #     for n in range(self.noise_level):
    #         noise = torch.normal(0, 0.05 * 1.1 ** (n+1), true_feat.shape).to(true_feat.device)
    #         fake_feat = true_feat + noise
    #         feat_list.append(fake_feat)
    #     return torch.stack(feat_list,dim=0).view(-1, H, W, C)
    #     '''N, L, C = true_feat.shape
    #     feat_list = [true_feat]
    #     for n in range(self.noise_level):
    #         noise = torch.normal(0, 0.05 * 1.1 ** (n+1), true_feat.shape).to(true_feat.device)
    #         fake_feat = true_feat + noise
    #         feat_list.append(fake_feat)
    #     return torch.stack(feat_list,dim=0).view(-1, L, C)'''

    def forward(self, x, is_test=False, scale=0.1):
        if not is_test:
            x = self.aug(x)
        if len(x.shape)==4:
            N, H, W, C = x.shape
            x = 0.5*x.view(N, H*W, C)+0.5*self.adapter(x.view(N, H*W, C))
            x = x.view(N, H, W, C)
        else:
            x = 0.5 * x + 0.5 * self.adapter(x)
        return x


class IdentityAdapter(nn.Module):
    def __init__(self, input_dim, *args, **kwargs):
        super().__init__()
        # 与 ResAdapter 相同的输入参数，但不会使用这些参数
        self.input_dim = input_dim
        # # 添加一个虚拟参数，使得该模块在训练中可以被更新
        self.dummy_param = nn.Parameter(torch.zeros(1))  # 一个形状为 (1,) 的参数

    def forward(self, x, is_training):
        # 直接返回输入，不做任何操作
        return x


class SimpleResBlock(nn.Module):
    def __init__(self, input_dim, *args, **kwargs):
        super().__init__()
        self.fc = nn.Linear(input_dim, input_dim)
        self.norm = nn.LayerNorm(input_dim)
        self.activation = nn.ReLU()

    def forward(self, x, is_training):
        residual = x
        out = self.fc(x)
        out = self.norm(out)
        out = self.activation(out)
        out = out + residual
        return out


class SimpleResBlockV2(nn.Module):
    def __init__(self, input_dim, *args, **kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(input_dim)
        self.fc = nn.Linear(input_dim, input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        self.activation = nn.GELU()

    def forward(self, x, is_training):
        residual = x
        out = self.norm1(x)
        out = self.fc(out)
        out = self.norm2(out)
        out = self.activation(out)
        out = out + residual
        return out


class SimpleResBlockV3(nn.Module):
    def __init__(self, input_dim, expansion=2, *args, **kwargs):
        super().__init__()
        hidden_dim = input_dim * expansion
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, input_dim)
        self.norm = nn.LayerNorm(input_dim)
        self.activation = nn.GELU()

    def forward(self, x, is_training):
        residual = x
        out = self.fc1(x)
        out = self.activation(out)
        out = self.fc2(out)
        out = self.norm(out)
        out = out + residual
        return out


def get_adapter(adapter_name, input_dim, reduction=2, dropout=0.1):
    if adapter_name == "RA":
        return ResAdapter(input_dim, reduction, dropout)
    elif adapter_name == "NA":
        return IdentityAdapter(input_dim)
    elif adapter_name == "SRB":
        return SimpleResBlock(input_dim)
    elif adapter_name == "SRBv2":
        return SimpleResBlockV2(input_dim)
    elif adapter_name == "SRBv3":
        return SimpleResBlockV3(input_dim)
    else:
        raise ValueError(f"Adapter {adapter_name} not recognized. "
                        f"Available options: 'RA', 'NA', 'SRB', 'SRBv2', 'SRBv3'")
