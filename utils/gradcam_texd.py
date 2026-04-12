import math
import os
import cv2
import torch.nn.functional as F
import numpy as np
import torch

class TokenGradCAM:
    """
    针对 TExD（MultiHeadAttention_MLP）中 Transformer token 特征的 Grad-CAM。
    在 discriminator.mlp 的第一个 Linear 层输入处注册钩子以捕获激活。
    """
    def __init__(self, texd_module, target_linear=None):
        """
        texd_module: 你的 MultiHeadAttention_MLP 实例
        target_linear: 通常为 texd_module.mlp[0]
        """
        self.model = texd_module
        self.target = target_linear if target_linear is not None else texd_module.mlp[0]
        self._acts = None
        self._hook_handle = None

    def _on_forward_hook(self, module, inputs, output):
        # inputs[0]: (B, N, C) 进入 Linear 的 token 特征
        x = inputs[0]
        self._acts = x
        # 确保 autograd 保留梯度
        self._acts.retain_grad()

    def register(self):
        self._hook_handle = self.target.register_forward_hook(self._on_forward_hook)

    def remove(self):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self._acts = None

    @torch.no_grad()
    def _to_hw(self, n_tokens: int):
        s = int(math.sqrt(n_tokens))
        if s * s != n_tokens:
            raise AssertionError(f"Token 数量 {n_tokens} 不是完全平方数。")
        return s, s

    def __call__(self, patch_features, text_features, text_ori_features, image_size,
                 sample_idx=0, use_sum=False, retain_graph=False):
        """
        返回：
          cam_up: (H, W) 浮点型，范围 [0,1]，已上采样至 (image_size, image_size)
          cam_tokens: (h, w) 浮点型，范围 [0,1]，上采样前的 token 网格
          score: 用于反向传播的标量（图像级异常分数）
        """
        was_training = self.model.training
        self.model.eval()
        self.register()

        # 1) 前向通过 TExD（执行 MHA→MLP；钩子捕获 mlp[0] 的输入）
        image_scores, patch_scores, _, _ = self.model(
            patch_features=patch_features,
            text_features=text_features,
            text_ori_features=text_ori_features,
            image_size=image_size
        )

        # 2) 选择目标标量；图像级分数聚焦于 top tokens
        score = image_scores[sample_idx]
        # 若希望覆盖更广的 tokens，可改用：
        # score = patch_scores[sample_idx].mean()

        # 3) 反向传播以获取钩子激活的梯度
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=retain_graph)

        A = self._acts[sample_idx]           # (N, C)
        dA = self._acts.grad[sample_idx]     # (N, C)

        # Grad-CAM 权重：对通道维度做全局平均
        weights = dA.mean(dim=0)             # (C,)
        cam = (A * weights).sum(dim=-1)      # (N,)
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)

        h, w = self._to_hw(cam.shape[0])
        cam_hw = cam.view(1, 1, h, w)
        cam_up = F.interpolate(
            cam_hw, size=(image_size, image_size), mode='bilinear', align_corners=False
        ).squeeze(0).squeeze(0)

        if was_training:
            self.model.train()
        self.remove()
        return cam_up, cam.view(h, w), score.detach()

def save_gradcam_overlay_bgr(
    vis_bgr,                 # uint8 (H,W,3) BGR
    cam_up,                  # torch.Tensor/np.ndarray，形状 (H,W)/(1,H,W)/(H,W,1)，值域任意
    out_path,                # 保存路径
    alpha=1,               # 最高叠加强度（对高激活处）
    thresh=None,             # 可选阈值(0~1): 低于阈值处完全不着色；None 表示不强制阈值
    gamma=1.0,               # cam^gamma，>1 会更强调热点
    blur_ksize=111,            # 可选高斯平滑核(奇数)，0 表示不平滑
):
    # 1) 规范输入
    assert isinstance(vis_bgr, np.ndarray) and vis_bgr.ndim == 3 and vis_bgr.shape[2] == 3, \
        "vis_bgr must be uint8 numpy array of shape (H,W,3) in BGR"
    img_h, img_w = vis_bgr.shape[:2]
    src = vis_bgr.astype(np.float32)

    # cam -> numpy float32, 压到(H,W)
    if isinstance(cam_up, torch.Tensor):
        cam = cam_up.detach().cpu().float().numpy()
    else:
        cam = np.asarray(cam_up, dtype=np.float32)
    if cam.ndim == 3:
        if cam.shape[0] == 1: cam = cam[0]
        elif cam.shape[-1] == 1: cam = cam[..., 0]
    assert cam.ndim == 2, "cam_up must be 2D map (H,W) or broadcastable to it"

    # 2) ReLU + 按图 min-max 归一化到[0,1]
    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
    cam = np.maximum(cam, 0.0)
    cmin, cmax = float(cam.min()), float(cam.max())
    if cmax > cmin:
        cam = (cam - cmin) / (cmax - cmin)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    # 3) 可选 gamma/平滑
    if gamma != 1.0:
        cam = np.power(np.clip(cam, 0.0, 1.0), gamma)
    if blur_ksize and blur_ksize > 1 and blur_ksize % 2 == 1:
        cam = cv2.GaussianBlur(cam, (blur_ksize, blur_ksize), 0)

    # 4) 尺寸对齐
    if cam.shape[0] != img_h or cam.shape[1] != img_w:
        cam = cv2.resize(cam, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    # 5) 生成伪彩热图（BGR）
    cam_u8 = (np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8)
    cam_color = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET).astype(np.float32)

    # 6) 按像素叠加（非激活区域不着色）
    #    - 无阈值：alpha_map = alpha * cam（激活越小叠加越弱，接近0时不着色）
    #    - 有阈值：alpha_map = alpha * max((cam - thresh)/(1 - thresh), 0)
    if thresh is None:
        alpha_map = (alpha * cam)[..., None]  # (H,W,1)
    else:
        t = float(thresh)
        denom = max(1e-6, 1.0 - t)
        gate = np.clip((cam - t) / denom, 0.0, 1.0)
        alpha_map = (alpha * gate)[..., None]  # (H,W,1)

    overlay = src * (1.0 - alpha_map) + cam_color * alpha_map
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # 7) 保存
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, overlay)


def save_gradcam_overlay_masked_bgr(
    vis_bgr,                 # uint8 (H,W,3)，cv2.imread 读入的 BGR
    cam_up,                  # torch.Tensor (H,W) in [0,1]
    out_path,                # 保存路径
    alpha_high=0.6,          # 最高叠加强度
    thresh=0.30,             # 阈值 τ，低于 τ 的区域不着色
    soft=True,               # True: 软门控（平滑过渡），False: 硬门控（阈上全着色）
    gamma=1.0,               # cam^gamma，>1 提高“亮点”对比度
    blur_ksize=15,            # 对 cam 做高斯平滑，奇数（如 7/9），0 表示不平滑
    use_percentile=True,    # True 则使用分位阈值
    percentile=99          # 分位数（0~100），如 80 表示 top 20% 才着色
):
    H, W, _ = vis_bgr.shape
    cam = cam_up.detach().cpu().float().clamp(0, 1).numpy()

    # 可选：分位阈值
    if use_percentile:
        thresh = np.percentile(cam, percentile)

    # gamma 增强 + 可选平滑
    if gamma != 1.0:
        cam = np.power(cam, gamma)
    if blur_ksize and blur_ksize > 1 and blur_ksize % 2 == 1:
        cam = cv2.GaussianBlur(cam, (blur_ksize, blur_ksize), 0)

    # 生成彩色热力图（BGR）
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET).astype(np.float32)
    src  = vis_bgr.astype(np.float32)

    if soft:
        # 软门控：alpha = alpha_high * ((cam - τ)/(1-τ))_+
        denom = max(1e-6, 1.0 - float(thresh))
        alpha = (cam - thresh) / denom
        alpha = np.clip(alpha, 0.0, 1.0) * float(alpha_high)   # (H,W)
        alpha = alpha[..., None]                               # (H,W,1)
        out = src * (1.0 - alpha) + heat * alpha
    else:
        # 硬门控：阈上叠加，阈下保持原图
        mask = (cam >= float(thresh)).astype(np.float32)[..., None]
        blended = src * (1.0 - float(alpha_high)) + heat * float(alpha_high)
        out = blended * mask + src * (1.0 - mask)

    out = np.clip(out, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, out)