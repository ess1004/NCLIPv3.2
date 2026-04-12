# import argparse
import cv2
# import random
import torch
import numpy as np
from tabulate import tabulate
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

import torch.nn.functional as F
import CLIP_surgery as NCLIP
# from CLIP_surgery.Prompt_Learner import PromptLearner_PAD
# from dataset.dataset import Dataset
# from utils.other_utils import get_transform
from utils import visualization
from utils.metrics import image_level_metrics, pixel_level_metrics
from utils.loss import FocalLoss, BinaryDiceLoss, TripletLoss
from utils.process_utils import forward_process_pipline


def evaluation(model,
               prompt_learner_PAD,
               adapter,
               fusion,
               discriminator,
               test_data,
               device,
               logger,
               args,
               # need_obj_level_result: bool,
               need_visualization: bool,
               save_fig_dir=None,
               ):
    model.eval()
    prompt_learner_PAD.eval()
    adapter.eval()
    fusion.eval()
    discriminator.eval()
    model.to(device)
    prompt_learner_PAD.to(device)
    adapter.to(device)
    fusion.to(device)
    discriminator.to(device)


    # loss_list = []
    # image_loss_list = []
    # # losses
    # loss_focal = FocalLoss()
    # loss_dice = BinaryDiceLoss()
    # loss_trip = TripletLoss(margin=0.0)
    # loss_record = {
    #     'Focal': [],
    #     'Dice': [],
    #     'EMA': [],
    #     'Align': [],
    #     'Image': [],
    # }

    # 由于未解决的bug，此处batch size只能使用1
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    obj_list = test_data.obj_list
    results = {}
    metrics = {}
    for obj in obj_list:
        results[obj] = {}
        results[obj]['gt_sp'] = []
        results[obj]['pr_sp'] = []
        results[obj]['imgs_masks'] = []
        results[obj]['anomaly_maps'] = []
        metrics[obj] = {}
        metrics[obj]['pixel-auroc'] = 0
        metrics[obj]['pixel-pro'] = 0
        metrics[obj]['image-auroc'] = 0
        metrics[obj]['image-ap'] = 0

    output = forward_process_pipline(model, prompt_learner_PAD, adapter, fusion, discriminator,
                      device=device, mode="evaluation", dataloader=test_dataloader, logger=logger,
                      test_data=test_data, args=args, results=results, need_visualization=need_visualization)

    # 遍历完所有样本之后
    """results:{
    'obj1':{'anomaly_maps':[...],  像素级异常mask预测
            'gt_sp':[...],         图像级ground truth
            'imgs_masks':[...],    ground truth 异常mask
            'pr_sp':[...]}         图像级预测值
    'obj2':{......},
    'obj3':{.....},
    ....
    }
    """
    if need_visualization:
        results, fig = output
        print('saving fig.....')
        visualization.plot_sample_cv2(
            fig['names'],
            fig['imgs'],
            {'NCLIP': fig['anomaly_maps']},
            fig['imgs_masks'],
            save_fig_dir
        )
    else:
        results = output

    table_ls = []

    image_auroc_list = []
    image_ap_list = []
    image_f1max_list = []
    pixel_auroc_list = []
    pixel_pro_list = []
    pixel_f1max_list = []
    pixel_ap_list = []
    # 将所有可能的指标和对应的列表存储在一个字典中
    metric_to_list = {
        'image-auroc': image_auroc_list,
        'image-ap': image_ap_list,
        'image-f1max': image_f1max_list,
        'pixel-auroc': pixel_auroc_list,
        'pixel-ap': pixel_ap_list,
        'pixel-f1max': pixel_f1max_list,
        'pixel-pro': pixel_pro_list,
    }
    # 定义指标类型及其函数映射
    metric_funcs_dic = {
        'image': image_level_metrics,
        'pixel': pixel_level_metrics
    }
    # 定义需要计算的指标
    metrics = [
        {'name': 'auroc', 'level': 'image'},
        {'name': 'ap', 'level': 'image'},
        {'name': 'f1max', 'level': 'image'},
        {'name': 'auroc', 'level': 'pixel'},
        {'name': 'ap', 'level': 'pixel'},
        {'name': 'f1max', 'level': 'pixel'},
        {'name': 'pro', 'level': 'pixel'}
    ]
    for obj in obj_list:
        # print(f'obj:{obj}')
        table = []
        table.append(obj)
        results[obj]['imgs_masks'] = torch.cat(results[obj]['imgs_masks'])
        results[obj]['anomaly_maps'] = torch.cat(results[obj]['anomaly_maps']).detach().cpu().numpy()

        # # 计算评价指标
        # 遍历所有指标并计算相应值
        for metric in metrics:
            metric_full_name = f'{metric["level"]}-{metric["name"]}'
            if metric_full_name in args.metrics:
                level = metric['level']
                metric_func = metric_funcs_dic[level]
                if args.test_data_name == "DAGM_KaggleUpload":
                    result = metric_func(results, obj, metric_full_name, use_gpu=False)
                else:
                    result = metric_func(results, obj, metric_full_name, use_gpu=True)


                # 检查是否有执行时间，像素级别的指标会返回执行时间
                if isinstance(result, tuple):
                    value, elapsed_time = result
                    # print(
                    #     f'{metric_full_name}:{np.round(value * 100, decimals=2)}, elapsed time:{elapsed_time}')
                else:
                    value = result
                    # print(
                    #     f'{metric_full_name}:{np.round(value * 100, decimals=2)}')

                table.append(str(np.round(value * 100, decimals=3)))
                metric_to_list[metric_full_name].append(value)

        if not hasattr(args, 'train_data_name'):
            table_ls.append(table)  # 如果不是训练状态则保存obj级的结果


    # 检查是否是第一个evaluate的epoch并初始化
    if hasattr(args, 'train_data_name'):  # 若是训练状态，则保存最好的一个epoch
        if not hasattr(args, 'best_epochs'):  # 如果不存在或者值为“假”，则执行 if 语句中的代码
            # 动态初始化 best_epochs 和 best_metrics
            args.best_epochs = {metric: None for metric in args.metrics}
            args.best_epochs['mean'] = None
        if not hasattr(args, 'best_metrics'):
            args.best_metrics = {metric: -float('inf') for metric in args.metrics}
            args.best_metrics['mean'] = -float('inf')

    # 处理logger输出
    # 计算平均值并添加到表格
    if set(args.metrics).intersection(  # 只有当args.metrics包含至少一个指定的指标名称时，才会计算平均值并添加到表格中
            ['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max', 'pixel-pro']):
        if hasattr(args, 'train_data_name'):
            mean_row = [f'Epoch{args.Ep_count}']
        else:
            mean_row = ['mean']

        # 动态添加指标到 mean_row

        for metric in args.metrics:
            # if metric in metric_to_list:
            mean_metric = np.round(np.mean(metric_to_list[metric]) * 100, decimals=2)
            mean_row.append(str(mean_metric))

            if hasattr(args, 'train_data_name'):
                # 更新每个指标的最佳值
                if metric in args.best_metrics and mean_metric > args.best_metrics[metric]:
                    args.best_metrics[metric] = mean_metric
                    args.best_epochs[metric] = args.Ep_count

        # 添加当前行到表格
        table_ls.append(mean_row)


        if hasattr(args, 'train_data_name'):  # 若是训练状态，则保存最好的一个 epoch
            # 计算当前epoch指标的平均值
            metric_mean_current_epoch = np.mean([float(value) for value in mean_row[1:]])
            if metric_mean_current_epoch > args.best_metrics['mean']:
                args.best_metrics['mean'] = metric_mean_current_epoch
                args.best_epochs['mean'] = args.Ep_count
                logger.info(
                    f"-------New best epoch: {args.best_epochs['mean']} with metric mean: {args.best_metrics['mean']:.4f}-------")

        if hasattr(args, 'train_data_name'):
            metric_results = tabulate(table_ls, headers=['Epochs'] + args.metrics,
                               tablefmt="pipe")
        else:
            metric_results = tabulate(table_ls, headers=['objects'] + args.metrics,
                               tablefmt="pipe")

        logger.info("\n%s", metric_results)


    else:
        logger.info("args.metrics has no metric name")