import time
import torch
import numpy as np
from sklearn.metrics import auc, roc_auc_score, average_precision_score, f1_score, precision_recall_curve, pairwise
from skimage import measure

def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    # ref: https://github.com/gudovskiy/cflow-ad/blob/master/train.py
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()

    # 避免 max_th 与 min_th 相等的情况
    if min_th == max_th:
        print("Warning: min_th equals max_th, skipping calculation.")
        return 0.0  # 返回默认值或者其他合适的值

    delta = (max_th - min_th) / max_step
    if delta <= 0:
        print("Warning: delta is non-positive, skipping calculation.")
        return 0.0

    delta = (max_th - min_th) / max_step
    pros, fprs, ths = [], [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th], binary_amaps[amaps > th] = 0, 1
        pro = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                pro.append(tp_pixels / region.area)
        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()
        pros.append(np.array(pro).mean())
        fprs.append(fpr)
        ths.append(th)
    pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
    idxes = fprs < expect_fpr

    if idxes.sum() == 0:  # 避免空数组的情况
        print("Warning: No valid thresholds under the expected FPR.")
        return 0.0

    fprs = fprs[idxes]
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    pro_auc = auc(fprs, pros[idxes])
    return pro_auc


def image_level_metrics(results, obj, metric, use_gpu=False):
    epsilon = 1e-7
    gt = results[obj]['gt_sp']
    pr = results[obj]['pr_sp']
    gt = np.array(gt)
    pr = np.array(pr)
    performance = None
    if metric == 'image-auroc':
        performance = roc_auc_score(gt, pr)
    elif metric == 'image-ap':
        performance = average_precision_score(gt, pr)
    elif metric == 'image-f1max':
        precisions, recalls, _ = precision_recall_curve(gt.ravel(), pr.ravel())
        f1_scores = (2 * precisions * recalls) / (precisions + recalls + epsilon)
        performance = np.max(f1_scores[np.isfinite(f1_scores)])
    return performance
    # table.append(str(np.round(performance * 100, decimals=1)))


def pixel_level_metrics(results, obj, metric, use_gpu=False):
    epsilon = 1e-7
    gt = results[obj]['imgs_masks']
    pr = results[obj]['anomaly_maps']
    gt = np.array(gt)
    pr = np.array(pr)
    performance = None

    start_time = time.time()  # 记录开始时间

    if metric == 'pixel-auroc':
        if use_gpu and torch.cuda.is_available():
            performance = pixel_auroc_gpu(gt.ravel(), pr.ravel())
            # performance = roc_auc_score(gt.ravel(), pr.ravel())
        else:
            performance = roc_auc_score(gt.ravel(), pr.ravel())
    # if metric == 'pixel-auroc':
    #     performance = roc_auc_score(gt.ravel(), pr.ravel())
    elif metric == 'pixel-f1max':
        if use_gpu and torch.cuda.is_available():
            performance = pixel_f1max_gpu(gt.ravel(), pr.ravel())
            # precisions, recalls, _ = precision_recall_curve(gt.ravel(), pr.ravel())
            # f1_scores = (2 * precisions * recalls) / (precisions + recalls + epsilon)
            # performance = np.max(f1_scores[np.isfinite(f1_scores)])
        else:
            precisions, recalls, _ = precision_recall_curve(gt.ravel(), pr.ravel())
            f1_scores = (2 * precisions * recalls) / (precisions + recalls + epsilon)
            performance = np.max(f1_scores[np.isfinite(f1_scores)])
    elif metric == 'pixel-ap':
        if use_gpu and torch.cuda.is_available():
            performance = pixel_ap_gpu(gt.ravel(), pr.ravel())
            # performance = average_precision_score(gt.ravel(), pr.ravel())
        else:
            performance = average_precision_score(gt.ravel(), pr.ravel())
    elif metric == 'pixel-pro':
        if len(gt.shape) == 4:
            gt = gt.squeeze(1)
        if len(pr.shape) == 4:
            pr = pr.squeeze(1)
        performance = cal_pro_score(gt, pr)

    # elif metric == 'pixel-auroc-gpu':
    #     performance = pixel_auroc_gpu(gt.ravel(), pr.ravel())
    # elif metric == 'pixel-f1max-gpu':
    #     performance = pixel_f1max_gpu(gt.ravel(), pr.ravel())
    # elif metric == 'pixel-ap-gpu':
    #     performance = pixel_ap_gpu(gt.ravel(), pr.ravel())

    end_time = time.time()  # 记录结束时间
    elapsed_time = end_time - start_time  # 计算经过的时间
    return performance, elapsed_time


def pixel_auroc_gpu(gt, pr):
    # 将数据转换为 PyTorch 张量
    gt = torch.tensor(gt, dtype=torch.float32).cuda()
    pr = torch.tensor(pr, dtype=torch.float32).cuda()

    # 使用 torch.sort 获取排序后的预测概率及其对应的索引
    sorted_pr, indices = torch.sort(pr, descending=True)
    sorted_gt = gt[indices]

    # 计算 TP 和 FP
    tps = torch.cumsum(sorted_gt, dim=0)
    fps = torch.cumsum(1 - sorted_gt, dim=0)

    # 计算 TPR 和 FPR
    tpr = tps / tps[-1]
    fpr = fps / fps[-1]

    # 使用矩形法近似计算 AUC
    auc = torch.trapz(tpr, fpr)

    return auc.item()

def pixel_f1max_gpu(gt, pr, epsilon=1e-7):
    # 将数据转换为 PyTorch 张量
    gt = torch.tensor(gt, dtype=torch.float32).cuda()
    pr = torch.tensor(pr, dtype=torch.float32).cuda()

    # 使用 torch.sort 对 pr 进行排序
    sorted_pr, thresholds = torch.sort(pr, descending=True)
    sorted_gt = gt[thresholds]

    # 累积求和计算 TP 和 FP
    tps = torch.cumsum(sorted_gt, dim=0)
    fps = torch.cumsum(1 - sorted_gt, dim=0)

    # 计算 Precision 和 Recall
    precisions = tps / (tps + fps + epsilon)
    recalls = tps / (torch.sum(gt) + epsilon)

    # 计算 F1 分数
    f1_scores = (2 * precisions * recalls) / (precisions + recalls + epsilon)
    f1max = torch.max(f1_scores[torch.isfinite(f1_scores)])

    return f1max.item()

def pixel_ap_gpu(gt, pr):
    # 将数据转换为 PyTorch 张量
    gt = torch.tensor(gt, dtype=torch.float32).cuda()
    pr = torch.tensor(pr, dtype=torch.float32).cuda()

    # 使用 torch.sort 对 pr 进行排序
    sorted_pr, indices = torch.sort(pr, descending=True)
    sorted_gt = gt[indices]

    # 累积求和计算 TP 和 FP
    tps = torch.cumsum(sorted_gt, dim=0)
    fps = torch.cumsum(1 - sorted_gt, dim=0)

    # 计算 Precision 和 Recall
    precisions = tps / (tps + fps + 1e-7)
    recalls = tps / torch.sum(gt)

    # 使用矩形法近似计算 AP
    ap = torch.trapz(precisions, recalls)

    return ap.item()
