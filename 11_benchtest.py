# -*- coding: utf-8 -*-
import argparse
import time
import random
import numpy as np
import torch
import torch.nn.functional as F

import CLIP_surgery as NCLIP
from CLIP_surgery.Discriminator import load_discriminator
from CLIP_surgery.Prompt_Learner import PromptLearner_PAD
from CLIP_surgery.Adaper import get_adapter
from CLIP_surgery.MultiFusion import load_multifusion

from dataset.dataset import Dataset
from utils.other_utils import get_transform


def setup_seed(seed: int = 111):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def process_text_features(prompt_learner_PAD, model):
    # 基于你现有 forward_process_pipline 里给出的实现（复制过来，无需改动工程）
    (NPs, MAPs, LAPs,
     tokenized_normal_prompts,
     tokenized_abnormal_prompts_handle,
     tokenized_abnormal_prompts_learned,
     compound_prompts_text) = prompt_learner_PAD()

    num_NPs = NPs.shape[0]
    num_MAPs = MAPs.shape[0]
    prompts = torch.cat([NPs, MAPs, LAPs], dim=0)
    tokenized_prompts = torch.cat((tokenized_normal_prompts,
                                   tokenized_abnormal_prompts_handle,
                                   tokenized_abnormal_prompts_learned), dim=0)

    out_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()

    normal_text_features = out_features[:num_NPs]
    MAPs_text_features = out_features[num_NPs:num_NPs + num_MAPs]
    LAPs_text_features = out_features[num_NPs + num_MAPs:]
    abnormal_text_features = torch.cat([MAPs_text_features, LAPs_text_features], dim=0)

    normal_anchor = normal_text_features.mean(dim=0).unsqueeze(0)
    normal_anchor = normal_anchor / normal_anchor.norm(dim=-1, keepdim=True)
    abnormal_anchor = abnormal_text_features.mean(dim=0).unsqueeze(0)
    abnormal_anchor = abnormal_anchor / abnormal_anchor.norm(dim=-1, keepdim=True)

    text_features = torch.cat([normal_anchor, abnormal_anchor], dim=0)
    text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)

    mean_ad_handle = torch.mean(F.normalize(MAPs_text_features, dim=-1), dim=0)
    mean_ad_learned = torch.mean(F.normalize(LAPs_text_features, dim=-1), dim=0)
    loss_match_abnormal = (mean_ad_handle - mean_ad_learned).norm(dim=0) ** 2.0

    text_ori_features = torch.cat((normal_text_features, abnormal_text_features), dim=0).unsqueeze(0)
    return text_features, loss_match_abnormal, text_ori_features


@torch.inference_mode()
def inference_step(
    image,  # tensor on GPU [1,3,H,W]
    model,
    adapter,
    fusion,
    discriminator,
    text_features_bundle,  # (text_features, _, text_ori_features)
    args,
    workload="image",  # "image" or "pixel"
):
    text_features, _, text_ori_features = text_features_bundle

    # ViT 前向（含可选 DPAM 细节，与原 test 一致）
    image_features, patch_features = model.encode_image(
        image, features_list=args.features_list, VVatten_layers=args.VVatten_layers
    )

    # Adapter + 归一化
    image_features = adapter(image_features, is_training=False)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    # 图像级分数（最小工作量）
    if args.discriminator_name is not None:
        # MultiFusion + 归一化
        pf = fusion(patch_features)
        pf = pf / pf.norm(dim=-1, keepdim=True)

        if args.discriminator_name != "ori":
            (image_anomaly_scores, patch_anomaly_scores,
             similarity_map, anomaly_map) = discriminator(
                patch_features=pf,
                text_features=text_features,
                text_ori_features=text_ori_features,
                image_size=args.image_size
            )
        else:
            (image_anomaly_scores, patch_anomaly_scores,
             similarity_map, anomaly_map) = discriminator(
                patch_features=pf,
                text_features=text_features,
                image_features=image_features,
                image_size=args.image_size
            )
        # 返回（或消费）图像级分数，确保计算图被实际执行
        _ = image_anomaly_scores.sum().item()
    else:
        # 无判别器：直接图像-文本相似度
        text_probs = image_features.unsqueeze(1) @ text_features.permute(0, 2, 1)
        text_probs = (text_probs[:, 0, ...] / 0.07).softmax(-1)
        text_score = text_probs[:, 1]
        _ = text_score.sum().item()

    if workload == "pixel":
        # 复用 compute_similarity + get_similarity_map_without_Norm（与原流程一致，不做高斯滤波）
        if args.discriminator_name is not None:
            pf = fusion(patch_features)
            pf = pf / pf.norm(dim=-1, keepdim=True)
            similarity, _ = NCLIP.compute_similarity(pf, text_features[0])
            if "AGFF" in (args.multifusion_name or ""):
                sim_map = NCLIP.get_similarity_map_without_Norm(similarity, args.image_size)
            else:
                sim_map = NCLIP.get_similarity_map_without_Norm(similarity[:, 1:, :], args.image_size)
            _ = sim_map.sum().item()
        else:
            if args.multifusion_name is not None:
                pf = fusion(patch_features)
                pf = pf / pf.norm(dim=-1, keepdim=True)
                similarity, _ = NCLIP.compute_similarity(pf, text_features[0])
                if "AGFF" in (args.multifusion_name or ""):
                    sim_map = NCLIP.get_similarity_map_without_Norm(similarity, args.image_size)
                else:
                    sim_map = NCLIP.get_similarity_map_without_Norm(similarity[:, 1:, :], args.image_size)
                _ = sim_map.sum().item()
            else:
                # 退化情形：直接 similarity（与原流程保持一致的最小计算）
                pf = patch_features[-1] / patch_features[-1].norm(dim=-1, keepdim=True)
                similarity, _ = NCLIP.compute_similarity(pf, text_features[0])
                sim_map = NCLIP.get_similarity_map_without_Norm(similarity[:, 1:, :], args.image_size)
                _ = sim_map.sum().item()


def build_all(args, device):
    # NCLIP 参数对齐 test.py
    nclip_params = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx
    }

    model, _ = NCLIP.load(
        "ViT-L/14@336px", device=device, download_root=args.pretrain_clip_root, design_details=nclip_params
    )
    model.eval()

    preprocess, target_transform = get_transform(args)
    test_data = Dataset(
        root=args.test_data_path, transform=preprocess, target_transform=target_transform,
        dataset_name=args.test_data_name
    )

    prompt_learner_PAD = PromptLearner_PAD(
        n_ctx=args.pad_n_ctx, n_pro=args.pad_n_pro,
        n_ctx_ab=args.pad_n_ctx_ab, n_pro_ab=args.pad_n_pro_ab,
        classname=["object"], clip_model=model.to("cpu"),
        design_details=nclip_params
    )
    adapter = get_adapter(args.adapter_name, model.visual.output_dim)
    fusion = load_multifusion(args.multifusion_name, dim=model.visual.output_dim, num_layers=len(args.features_list))
    discriminator = load_discriminator(class_name=args.discriminator_name, dims=model.visual.output_dim, k=10)

    # 加载权重
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    prompt_learner_PAD.load_state_dict(ckpt["prompt_learner"])
    adapter.load_state_dict(ckpt["adapter"])
    fusion.load_state_dict(ckpt["fusion"])
    discriminator.load_state_dict(ckpt["discriminator"])

    # 上 GPU
    model.to(device)
    prompt_learner_PAD.to(device)
    adapter.to(device)
    fusion.to(device)
    discriminator.to(device)

    # 文本特征（只算一次，计时外）
    text_bundle = process_text_features(prompt_learner_PAD, model)

    return model, test_data, prompt_learner_PAD, adapter, fusion, discriminator, text_bundle


def make_loaders(dataset, args):
    from torch.utils.data import DataLoader, Subset

    def make_subset_loader(n):
        n = min(n, len(dataset))
        idx = list(range(n))
        return DataLoader(
            Subset(dataset, idx),
            batch_size=1, shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(args.pin_memory and torch.cuda.is_available()),
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=(args.prefetch_factor if args.num_workers > 0 else None),
            drop_last=False,
        ), n

    warm_loader, warm_n = make_subset_loader(args.warmup_iters)
    meas_loader, meas_n = make_subset_loader(args.measure_iters)
    return warm_loader, meas_loader, warm_n, meas_n


def measure_end2end(run_once, warm_loader, meas_loader, args):
    # 端到端：墙钟时间 + cuda 同步
    # 结果：每张图毫秒，重复取最小值（最有利）
    timings = []
    for _ in range(max(1, args.speed_runs)):
        run_once(warm_loader)  # 预热

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        run_once(meas_loader)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_img_ms = dt_ms / float(len(meas_loader.dataset))
        timings.append(per_img_ms)

    return float(np.min(timings)), float(np.mean(timings))


def measure_forward(run_once_gpu, warm_imgs, meas_imgs, args):
    # 纯前向：CUDA Event（不含 DataLoader/CPU 预处理）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    timings = []
    for _ in range(max(1, args.speed_runs)):
        run_once_gpu(warm_imgs)  # 预热
        if device == "cuda":
            torch.cuda.synchronize()
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            run_once_gpu(meas_imgs)
            ender.record()
            torch.cuda.synchronize()
            total_ms = starter.elapsed_time(ender)
        else:
            t0 = time.perf_counter()
            run_once_gpu(meas_imgs)
            total_ms = (time.perf_counter() - t0) * 1000.0
        per_img_ms = total_ms / float(len(meas_imgs))
        timings.append(per_img_ms)
    return float(np.min(timings)), float(np.mean(timings))


# ==============================================================
# 新增: FLOPs 计算核心模块 (使用 fvcore, 完美兼容未注册模块)
# ==============================================================
def measure_flops_and_params(model, adapter, fusion, discriminator, text_bundle, args, device):
    """计算完整的 FLOPs 和参数量"""
    try:
        from fvcore.nn import FlopCountAnalysis, flop_count_table
    except ImportError:
        print("\n[Warning] 无法计算 FLOPs。请先安装 fvcore 库: pip install fvcore")
        return

    # 包装前向逻辑，确保图能被底层 Trace
    class InferenceWrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.adapter = adapter
            self.fusion = fusion
            self.discriminator = discriminator
            # 剥离梯度，防止 JIT tracer 报错
            self.text_features = text_bundle[0].detach()
            self.text_ori_features = text_bundle[2].detach()
            
        def forward(self, image):
            image_features, patch_features = self.model.encode_image(
                image, features_list=args.features_list, VVatten_layers=args.VVatten_layers
            )
            image_features = self.adapter(image_features, is_training=False)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            if args.discriminator_name is not None:
                pf = self.fusion(patch_features)
                pf = pf / pf.norm(dim=-1, keepdim=True)
                if args.discriminator_name != "ori":
                    disc_out = self.discriminator(
                        patch_features=pf, text_features=self.text_features,
                        text_ori_features=self.text_ori_features, image_size=args.image_size
                    )
                else:
                    disc_out = self.discriminator(
                        patch_features=pf, text_features=self.text_features,
                        image_features=image_features, image_size=args.image_size
                    )
                # ---> 关键修改：强制返回 discriminator 的输出，阻止 JIT 优化掉这条计算分支 <---
                return image_features, disc_out
            
            return image_features

    wrapper = InferenceWrapper().to(device)
    wrapper.eval()
    
    # 构造伪造输入数据
    dummy_input = torch.randn(1, 3, args.image_size, args.image_size).to(device)
    
    print("\n" + "="*50)
    print("开始测算 FLOPs 和参数量 (强制追踪全部分支) ...")
    
    import logging
    logger = logging.getLogger("fvcore")
    logger.setLevel(logging.CRITICAL)

    with torch.no_grad():
        flops_analyzer = FlopCountAnalysis(wrapper, dummy_input)
        
        # 解决动态注册模块引发的 KeyError
        class SafeDict(dict):
            def __missing__(self, key):
                return f"Dynamic_Unregistered_Module_{id(key)}"
                
        flops_analyzer._aliases = SafeDict(flops_analyzer._aliases)
        
        macs = flops_analyzer.total()
        
        # 打印详细的层级算力账单
        print("\n=== FLOPs 详细分布表 ===")
        print(flop_count_table(flops_analyzer, max_depth=3))
        print("=======================\n")
        
    params = sum(p.numel() for p in wrapper.parameters() if p.requires_grad or True)
    flops = macs * 2.0
    
    def format_num(num):
        if num >= 1e12: return f"{num / 1e12:.3f} T"
        if num >= 1e9:  return f"{num / 1e9:.3f} G"
        if num >= 1e6:  return f"{num / 1e6:.3f} M"
        if num >= 1e3:  return f"{num / 1e3:.3f} K"
        return f"{num:.3f}"
    
    print(f"-> Params (参数量)  : {format_num(params)}")
    print(f"-> MACs (乘加操作)  : {format_num(macs)}")
    print(f"-> FLOPs (浮点运算): {format_num(flops)}")
    print("="*50 + "\n")

def main():
    parser = argparse.ArgumentParser("NCLIP Speed Benchmark", add_help=True)

    # 路径和数据
    parser.add_argument("--pretrain_clip_root", type=str, default="E:/DeepLearning/Pretrains/cache/CLIP")
    parser.add_argument("--test_data_name", type=str, default="mydata")
    parser.add_argument("--test_data_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)

    # 组件
    parser.add_argument("--adapter_name", type=str, default="RA")
    parser.add_argument("--multifusion_name", type=str, default="RFM")
    parser.add_argument("--discriminator_name", type=str, default="MHAM")

    # 模型与特征
    parser.add_argument("--image_size", type=int, default=336)  # 建议 336
    parser.add_argument("--VVatten_layers", type=int, default=20)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--pad_n_pro", type=int, default=3)
    parser.add_argument("--pad_n_ctx", type=int, default=4)
    parser.add_argument("--pad_n_pro_ab", type=int, default=4)
    parser.add_argument("--pad_n_ctx_ab", type=int, default=1)

    # 计时与加速
    parser.add_argument("--benchmark_speed", type=bool, default=True)
    parser.add_argument("--benchmark_flops", type=bool, default=True)  # 新增: 默认开启 FLOPs 测算
    parser.add_argument("--warmup_iters", type=int, default=20)
    parser.add_argument("--measure_iters", type=int, default=100)
    parser.add_argument("--speed_runs", type=int, default=3)
    parser.add_argument("--timing_scope", type=str, default="end2end",
                        choices=["end2end", "forward", "forward_cached"])
    parser.add_argument("--workload", type=str, default="image", choices=["image", "pixel"])
    parser.add_argument("--amp", type=bool, default=True)
    parser.add_argument("--enable_tf32", type=bool, default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=bool, default=True)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=111)

    args = parser.parse_args()

    setup_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        if args.enable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # 构建所有组件（不修改原仓库）
    model, dataset, prompt_learner_PAD, adapter, fusion, discriminator, text_bundle = build_all(args, device)
    
    # -----------------------------------------------------
    # 新增逻辑：计算 FLOPs
    # 放在网络刚刚构建完毕、测速开始之前执行最佳
    # -----------------------------------------------------
    if args.benchmark_flops:
        measure_flops_and_params(model, adapter, fusion, discriminator, text_bundle, args, device)

    # DataLoader 子集（warmup + measure）
    from torch.utils.data import DataLoader
    warm_loader, meas_loader, warm_n, meas_n = make_loaders(dataset, args)
    if warm_n == 0 or meas_n == 0:
        print("样本不足，无法测速（需要 >0 的 warmup 和 measure 数量）。")
        return

    # 统一 AMP 上下文
    amp_ctx = (torch.autocast(device_type='cuda', dtype=torch.float16)
               if (device == 'cuda' and args.amp) else torch.autocast(enabled=False, device_type='cpu'))

    # 封装一次“跑若干样本”
    def run_once_end2end(loader: DataLoader):
        with amp_ctx:
            for batch in loader:
                img = batch['img'].to(device, non_blocking=True)
                inference_step(img, model, adapter, fusion, discriminator, text_bundle, args, workload=args.workload)

    # forward：构造 CPU/GPU 样本列表
    def collect_imgs(loader: DataLoader, to_gpu=False):
        imgs = []
        with torch.no_grad():
            for batch in loader:
                t = batch['img']
                if to_gpu:
                    t = t.to(device, non_blocking=True)
                imgs.append(t)
        if to_gpu and device == "cuda":
            torch.cuda.synchronize()
        return imgs

    # forward 路径的执行闭包
    def run_once_forward_cpu(imgs_cpu):
        with amp_ctx:
            for t in imgs_cpu:
                img = t.to(device, non_blocking=True)
                inference_step(img, model, adapter, fusion, discriminator, text_bundle, args, workload=args.workload)

    def run_once_forward_gpu(imgs_gpu):
        with amp_ctx:
            for img in imgs_gpu:
                inference_step(img, model, adapter, fusion, discriminator, text_bundle, args, workload=args.workload)

    # 测速
    if args.timing_scope == "end2end":
        best, mean = measure_end2end(run_once_end2end, warm_loader, meas_loader, args)
    elif args.timing_scope == "forward":
        warm_cpu = collect_imgs(warm_loader, to_gpu=False)
        meas_cpu = collect_imgs(meas_loader, to_gpu=False)
        best, mean = measure_forward(run_once_forward_cpu, warm_cpu, meas_cpu, args)
    else:  # forward_cached
        warm_gpu = collect_imgs(warm_loader, to_gpu=True)
        meas_gpu = collect_imgs(meas_loader, to_gpu=True)
        best, mean = measure_forward(run_once_forward_gpu, warm_gpu, meas_gpu, args)

    fps_best = 1000.0 / best
    fps_mean = 1000.0 / mean
    print(f"[Speed:{args.timing_scope}|{args.workload}] warmup={args.warmup_iters} measure={args.measure_iters} "
          f"runs={args.speed_runs} amp={args.amp} tf32={args.enable_tf32} "
          f"workers={args.num_workers} pin={args.pin_memory}")
    print(f"Best: {best:.3f} ms/img ({fps_best:.2f} img/s)")
    print(f"Mean: {mean:.3f} ms/img ({fps_mean:.2f} img/s)")


if __name__ == "__main__":
    main()
