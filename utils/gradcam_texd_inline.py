import math
import torch
import torch.nn.functional as F

class InlineTokenGradCAM:
    """
    在调用 discriminator(...) 之前注册 forward hook；
    用第一次前向得到的 image_score 做一次 backward，然后生成 CAM。
    """
    def __init__(self, texd_module, target_linear=None):
        self.model = texd_module
        self.target = target_linear if target_linear is not None else texd_module.mlp[0]
        self._acts = None
        self._hook = None

    def _on_forward_hook(self, module, inputs, output):
        x = inputs[0]          # (B, N, C)
        self._acts = x
        self._acts.retain_grad()

    def register(self):
        self._hook = self.target.register_forward_hook(self._on_forward_hook)

    def remove(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    @torch.no_grad()
    def _to_hw(self, n_tokens: int):
        s = int(math.sqrt(n_tokens))
        assert s * s == n_tokens, f"{n_tokens} is not square."
        return s, s

    def build_cam(self, score, sample_idx=0, retain_graph=True):
        # 用第一次前向产生的 score 做反传
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=retain_graph)

        A = self._acts[sample_idx]       # (N, C)
        dA = self._acts.grad[sample_idx] # (N, C)

        weights = dA.mean(dim=0)
        cam = (A * weights).sum(dim=-1)  # (N,)
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)
        return cam
