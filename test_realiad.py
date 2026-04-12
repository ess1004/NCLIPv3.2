import argparse
import random
import torch
import numpy as np
import json
import os
import gc
import cv2
from copy import deepcopy

import CLIP_surgery as NCLIP
from CLIP_surgery.Discriminator import load_discriminator
from CLIP_surgery.Prompt_Learner import PromptLearner_PAD
from CLIP_surgery.Adaper import ResAdapter
from CLIP_surgery.MultiFusion import load_multifusion

from dataset.dataset import Dataset, load_dataset
from dataset.realiad_config import get_dataset_config
from utils.other_utils import get_transform, str2bool, PillowReader
from utils.tester import evaluation
from utils.logger import get_logger


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RealIADWrapper:
    """
    包装ExplicitDataset，将'filename'字段映射为'img_path'，
    以兼容process_utils.py中的可视化代码
    
    关键：将相对路径转换为绝对路径
    """
    def __init__(self, dataset):
        self.dataset = dataset
        self.obj_list = dataset.obj_list
        self.class_name_map_class_id = dataset.class_name_map_class_id
        # 获取image_reader的image_dir，用于将相对路径转换为绝对路径
        self.image_dir = dataset.image_reader.image_dir
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        item = self.dataset[index]
        if 'filename' in item and 'img_path' not in item:
            # 将相对路径转换为绝对路径
            # filename可能是相对路径，需要与image_dir拼接
            filename = item['filename']
            if not os.path.isabs(filename):
                # 如果是相对路径，拼接image_dir
                item['img_path'] = os.path.join(self.image_dir, filename)
            else:
                # 如果已经是绝对路径，直接使用
                item['img_path'] = filename
        return item


def test_single_category(args, category, logger):
    """
    测试单个类别
    
    Args:
        args: 参数
        category: 类别名称
        logger: 日志记录器
    
    Returns:
        该类别的指标结果
    """
    logger.info(f"{'='*60}")
    logger.info(f"Testing category: {category}")
    logger.info(f"{'='*60}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 初始化变量，确保在finally块中可以访问
    model = None
    prompt_learner_PAD = None
    adapter = None
    fusion = None
    discriminator = None
    results = None
    fig = None
    
    try:
        NCLIP_parameters = {
            "Prompt_length": args.n_ctx, 
            "learnabel_text_embedding_depth": args.depth,
            "learnabel_text_embedding_length": args.t_n_ctx
        }
        
        model, _ = NCLIP.load("ViT-L/14@336px", device=device,
                                        download_root=args.pretrain_clip_root,
                                        design_details=NCLIP_parameters)
        model.eval()
        
        preprocess, target_transform = get_transform(args)
        
        # 创建只包含当前类别的数据集配置
        dataset_config = get_dataset_config(args.test_data_path)
        category_json = f"{args.test_data_path}/realiad_jsons_sv/{category}.json"
        
        if not os.path.exists(category_json):
            logger.warning(f"Category JSON file not found: {category_json}, skipping...")
            return None
        
        # 修改配置，只包含当前类别
        single_category_config = deepcopy(dataset_config)
        single_category_config["test"]["meta_file"] = [category_json]
        
        # 加载数据集
        from dataset.dataset import ExplicitDataset
        image_reader = PillowReader(**single_category_config["image_reader"]["kwargs"])
        test_data = ExplicitDataset(
            image_reader=image_reader,
            cfg=single_category_config,
            img_preprocess=preprocess,
            mask_preprocess=target_transform,
            mode='test',
        )
        
        # 设置obj_list为当前类别
        test_data.obj_list = [category]
        test_data.class_name_map_class_id = {category: 0}
        
        # 使用包装器将'filename'映射为'img_path'，以兼容可视化代码
        test_data = RealIADWrapper(test_data)
        
        prompt_learner_PAD = PromptLearner_PAD(
            n_ctx=args.pad_n_ctx,
            n_pro=args.pad_n_pro,
            n_ctx_ab=args.pad_n_ctx_ab,
            n_pro_ab=args.pad_n_pro_ab,
            classname=["object"],
            clip_model=model.to("cpu"),
            design_details=NCLIP_parameters
        )
        
        adapter = ResAdapter(model.visual.output_dim)
        fusion = load_multifusion(args.multifusion_name, dim=model.visual.output_dim, num_layers=len(args.features_list))
        discriminator = load_discriminator(class_name=args.discriminator_name, dims=model.visual.output_dim, k=10)
        
        checkpoint = torch.load(args.checkpoint_path, map_location=torch.device(device))
        prompt_learner_PAD.load_state_dict(checkpoint["prompt_learner"])
        adapter.load_state_dict(checkpoint["adapter"])
        fusion.load_state_dict(checkpoint["fusion"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        
        logger.info(f"checkpoint:{args.checkpoint_path} loaded")
        
        # 转移至相同device
        prompt_learner_PAD.to(device)
        adapter.to(device)
        fusion.to(device)
        model.to(device)
        
        # 准备数据加载器
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
        
        # 初始化results字典
        results = {}
        results[category] = {
            'gt_sp': [],
            'pr_sp': [],
            'imgs_masks': [],
            'anomaly_maps': []
        }
        
        # 为每个类别创建独立的保存目录
        category_save_fig_dir = None
        if args.need_visualization and args.save_fig_dir:
            category_save_fig_dir = os.path.join(args.save_fig_dir, category)
            os.makedirs(category_save_fig_dir, exist_ok=True)
        
        # 直接调用 forward_process_pipline 而不是 evaluation
        from utils.process_utils import forward_process_pipline
        output = forward_process_pipline(
            model, prompt_learner_PAD, adapter, fusion, discriminator,
            device=device, mode="evaluation", dataloader=test_dataloader, logger=logger,
            test_data=test_data, args=args, results=results, 
            need_visualization=args.need_visualization
        )
        
        # 处理输出
        fig = None
        if args.need_visualization:
            results, fig = output
            # 自定义保存可视化结果，使用原图文件名
            os.makedirs(category_save_fig_dir, exist_ok=True)
            
            # 获取所有测试样本的图像路径
            from utils.other_utils import normalize
            
            # 归一化异常图
            anomaly_maps = fig['anomaly_maps']
            max_value = np.max(anomaly_maps)
            min_value = np.min(anomaly_maps)
            anomaly_maps_norm = (anomaly_maps - min_value) / max_value * 255
            anomaly_maps_norm = anomaly_maps_norm.astype(np.uint8)
            
            # 遍历所有样本并保存
            for idx in range(len(fig['imgs'])):
                # 从数据集中获取原图路径
                sample = test_data.dataset[idx]  # 获取原始数据集样本
                img_path = sample.get('filename', sample.get('img_path', ''))
                
                # 提取文件名（不含扩展名）
                if img_path:
                    original_filename = os.path.basename(img_path)
                    name_without_ext = os.path.splitext(original_filename)[0]
                else:
                    # 如果无法获取路径，使用默认命名
                    name_without_ext = f"{category}_{idx:04d}"
                
                # 保存原图
                ori_path = os.path.join(category_save_fig_dir, f"{name_without_ext}_ori.jpg")
                cv2.imwrite(ori_path, fig['imgs'][idx])
                
                # 保存 ground truth mask
                if idx < len(fig['imgs_masks']):
                    gt_mask = fig['imgs_masks'][idx]
                    mask_img = fig['imgs'][idx].copy()
                    mask_img[gt_mask > 0.5] = (0, 0, 255)  # 红色标记异常区域
                    gt_path = os.path.join(category_save_fig_dir, f"{name_without_ext}_gt.jpg")
                    cv2.imwrite(gt_path, mask_img)
                
                # 保存 NCLIP 预测结果
                if idx < len(anomaly_maps_norm):
                    heat_map = cv2.applyColorMap(anomaly_maps_norm[idx], cv2.COLORMAP_JET)
                    visz_map = cv2.addWeighted(heat_map, 0.5, fig['imgs'][idx], 0.5, 0)
                    nclip_path = os.path.join(category_save_fig_dir, f"{name_without_ext}_NCLIP.jpg")
                    cv2.imwrite(nclip_path, visz_map)
            
            logger.info(f"Saved {len(fig['imgs'])} visualization images to {category_save_fig_dir}")
        else:
            results = output
        
        # 从results中提取指标
        # results格式: {category: {'anomaly_maps': [...], 'gt_sp': [...], 'imgs_masks': [...], 'pr_sp': [...]}}
        # 需要计算指标
        category_metrics = {}
        
        if category in results:
            category_results = results[category]
            category_results['imgs_masks'] = torch.cat(category_results['imgs_masks'])
            category_results['anomaly_maps'] = torch.cat(category_results['anomaly_maps']).detach().cpu().numpy()
            
            # 计算指标
            from utils.metrics import image_level_metrics, pixel_level_metrics
            
            for metric in args.metrics:
                if metric == 'image-auroc':
                    result = image_level_metrics(results, category, metric)
                elif metric == 'image-ap':
                    result = image_level_metrics(results, category, metric)
                elif metric == 'image-f1max':
                    result = image_level_metrics(results, category, metric)
                elif metric == 'pixel-auroc':
                    result = pixel_level_metrics(results, category, metric, use_gpu=True)
                elif metric == 'pixel-ap':
                    result = pixel_level_metrics(results, category, metric, use_gpu=True)
                elif metric == 'pixel-f1max':
                    result = pixel_level_metrics(results, category, metric, use_gpu=True)
                
                # 处理返回值：pixel_level_metrics 返回 (value, time) 元组
                if isinstance(result, tuple):
                    value, elapsed_time = result
                    category_metrics[metric] = value
                else:
                    category_metrics[metric] = result
            
            # 打印当前类别的指标
            from tabulate import tabulate
            table = [category]
            for metric in args.metrics:
                if metric in category_metrics:
                    table.append(f"{category_metrics[metric]*100:.3f}")
            
            logger.info("\n" + tabulate([table], headers=['Category'] + args.metrics, tablefmt="grid"))
    
        # 返回该类别的结果
        return {
            'category': category,
            'results': category_metrics
        }
    
    finally:
        # 显式释放内存
        if results is not None:
            del results
        if fig is not None:
            del fig
        
        # 删除模型和组件
        if model is not None:
            del model
        if prompt_learner_PAD is not None:
            del prompt_learner_PAD
        if adapter is not None:
            del adapter
        if fusion is not None:
            del fusion
        if discriminator is not None:
            del discriminator
        
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 强制垃圾回收
        gc.collect()
        logger.info(f"Memory cleaned for category: {category}")


def aggregate_results(all_category_results, logger, args):
    """
    汇总所有类别的结果
    
    Args:
        all_category_results: 所有类别的结果列表
        logger: 日志记录器
        args: 参数
    """
    logger.info(f"\n{'='*60}")
    logger.info("Aggregating results from all categories")
    logger.info(f"{'='*60}")
    
    # 收集所有类别的指标
    metric_to_list = {
        'image-auroc': [],
        'image-ap': [],
        'image-f1max': [],
        'pixel-auroc': [],
        'pixel-ap': [],
        'pixel-f1max': [],
    }
    
    # 构建汇总表格
    table_ls = []
    
    for category_result in all_category_results:
        if category_result is None:
            continue
            
        category = category_result['category']
        results = category_result['results']
        
        # 检查results是否为None
        if results is None:
            logger.warning(f"Category {category} has no results, skipping...")
            continue
        
        table = [category]
        
        # 从results中提取指标
        for metric in args.metrics:
            if metric in results:
                value = results[metric]
                table.append(f"{value*100:.3f}")
                metric_to_list[metric].append(value)
        
        table_ls.append(table)
    
    # 计算平均值
    mean_row = ['mean']
    for metric in args.metrics:
        if metric_to_list[metric]:
            mean_value = np.mean(metric_to_list[metric])
            mean_row.append(f"{mean_value*100:.2f}")
        else:
            mean_row.append("N/A")
    
    table_ls.append(mean_row)
    
    # 打印汇总表格
    from tabulate import tabulate
    headers = ['Category'] + args.metrics
    logger.info("\n" + tabulate(table_ls, headers=headers, tablefmt="grid"))
    
    # 保存汇总结果到JSON
    summary = {
        'categories': {},
        'mean': {}
    }
    
    for category_result in all_category_results:
        if category_result is None:
            continue
        category = category_result['category']
        results = category_result['results']
        summary['categories'][category] = {
            metric: results[metric] if metric in results else None
            for metric in args.metrics
        }
    
    for metric in args.metrics:
        if metric_to_list[metric]:
            summary['mean'][metric] = float(np.mean(metric_to_list[metric]))
        else:
            summary['mean'][metric] = None
    
    summary_path = os.path.join(args.save_path, 'realiad_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"\nSummary saved to: {summary_path}")
    
    return summary


def test_realiad(args):
    """
    测试realiad数据集的每个类别并汇总结果
    """
    logger = get_logger(args.save_path, logfile_name=args.logfile_name)
    
    for key, value in sorted(vars(args).items()):
        logger.info(f'{key} = {value}')
    
    # 获取realiad的所有类别
    dataset_config = get_dataset_config(args.test_data_path)
    all_categories = []
    
    for meta_file in dataset_config["test"]["meta_file"]:
        category = os.path.basename(meta_file).replace('.json', '')
        all_categories.append(category)
    
    logger.info(f"\nFound {len(all_categories)} categories in realiad dataset")
    logger.info(f"Categories: {all_categories}")
    
    # 如果指定了单个类别，只测试该类别
    if args.single_category:
        if args.single_category not in all_categories:
            logger.error(f"Category '{args.single_category}' not found in dataset!")
            return
        logger.info(f"Testing only single category: {args.single_category}")
        all_categories = [args.single_category]
    
    # 测试每个类别
    all_category_results = []
    
    for category in all_categories:
        try:
            result = test_single_category(args, category, logger)
            if result is not None:
                all_category_results.append(result)
        except Exception as e:
            logger.error(f"Error testing category {category}: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
        
        # 每个类别测试完成后，再次清理内存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info(f"Completed category {category}, memory cleaned")
    
    # 汇总结果
    if all_category_results:
        summary = aggregate_results(all_category_results, logger, args)
        logger.info("\n" + "="*60)
        logger.info("RealIAD dataset testing completed!")
        logger.info("="*60)
    else:
        logger.warning("No valid results obtained from any category!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("NCLIPv3 - RealIAD Single Category Test", add_help=True)
    
    # paths
    parser.add_argument("--pretrain_clip_root", type=str, default="/root/pretrains/CLIP",
                        help="pretrain clip model path")
    parser.add_argument("--test_data_name", type=str, default='realiad')
    parser.add_argument("--test_data_path", type=str, default="/root/autodl-tmp/Datasets/realiad",
                        help="path to realiad dataset")
    parser.add_argument("--save_path", type=str, default='./results/realiad',
                        help='path to save results')
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint/',
                        help='path to checkpoint')
    parser.add_argument("--logfile_name", type=str, default='realiad_test_log')
    parser.add_argument("--single_category", type=str, default=None,
                        help="test only a single category (e.g., 'audiojack')")
    parser.add_argument("--need_visualization", type=str2bool, default=False, 
                        help="need save figures or not")
    parser.add_argument("--save_fig_dir", type=str, default="./results/realiad_figures",
                        help="path to save figures")
    
    # model
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--adapter_name", type=str, default="RA")
    parser.add_argument("--multifusion_name", type=str, default="RFM")
    parser.add_argument("--discriminator_name", type=str, default="MHAM")
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--pad_n_pro", type=int, default=3)
    parser.add_argument("--pad_n_ctx", type=int, default=4)
    parser.add_argument("--pad_n_pro_ab", type=int, default=4)
    parser.add_argument("--pad_n_ctx_ab", type=int, default=1)
    parser.add_argument("--VVatten_layers", type=int, default=20)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    
    # metrics
    parser.add_argument("--metrics", type=str, nargs="+",
                        default=['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max'],
                        help="choose from:['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max']")
    
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--sigma", type=int, default=4)
    parser.add_argument("--align_lambda", type=float, default=0.1)
    parser.add_argument("--EMA_mode", type=str, default="cos_similarity")
    
    args = parser.parse_args()
    
    if args.multifusion_name and args.multifusion_name.lower() == 'none':
        args.multifusion_name = None
    
    setup_seed(args.seed)
    test_realiad(args)
