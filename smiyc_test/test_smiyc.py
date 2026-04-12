import argparse
import random
import torch
import numpy as np
import os
import sys
from copy import deepcopy

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import CLIP_surgery as NCLIP
from CLIP_surgery.Discriminator import load_discriminator
from CLIP_surgery.Prompt_Learner import PromptLearner_PAD
from CLIP_surgery.Adaper import ResAdapter
from CLIP_surgery.MultiFusion import load_multifusion

from smiyc_dataset import load_smiyc_dataset
from utils.logger import get_logger
from utils.other_utils import get_transform, str2bool
from evaluation_wrapper import evaluation_wrapper


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test_single_scene(args, scene_name, logger):
    logger.info(f"\n{'='*60}")
    logger.info(f"Testing scene: {scene_name}")
    logger.info(f"{'='*60}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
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
    
    test_data = load_smiyc_dataset(
        root=args.test_data_path,
        transform=preprocess,
        target_transform=target_transform,
        scene_name=scene_name,
        load_all_images=True
    )
    
    if len(test_data) == 0:
        logger.warning(f"Scene {scene_name} has no images, skipping...")
        return None
    
    has_labels = test_data.has_labels()
    logger.info(f"Scene {scene_name} has {len(test_data)} images, has labels: {has_labels}")
    
    if not has_labels:
        logger.info(f"Scene {scene_name} has no labels, skipping metrics calculation, only running inference and visualization")
    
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
    
    if args.discriminator_name.lower() != "ori":
        discriminator.load_state_dict(checkpoint["discriminator"])
    else:
        logger.info("Ablation study: skipping discriminator state_dict loading for 'ori' discriminator")
        logger.info("Using dummy discriminator with random initialization")
    
    logger.info(f"checkpoint:{args.checkpoint_path} loaded")
    
    prompt_learner_PAD.to(device)
    adapter.to(device)
    fusion.to(device)
    model.to(device)
    
    results = evaluation_wrapper(
        model, prompt_learner_PAD, adapter, fusion, discriminator,
        test_data, device, logger, args,
        need_visualization=args.need_visualization,
        save_fig_dir=args.save_fig_dir,
        has_labels=has_labels
    )
    
    scene_metrics = {}
    
    if has_labels and scene_name in results and 'imgs_masks' in results[scene_name] and len(results[scene_name]['imgs_masks']) > 0:
        scene_results = results[scene_name]
        scene_results['imgs_masks'] = torch.cat(scene_results['imgs_masks'])
        scene_results['anomaly_maps'] = torch.cat(scene_results['anomaly_maps']).detach().cpu().numpy()
        
        from utils.metrics import image_level_metrics, pixel_level_metrics
        
        for metric in args.metrics:
            if metric == 'image-auroc':
                scene_metrics[metric] = image_level_metrics(results, scene_name, metric)
            elif metric == 'image-ap':
                scene_metrics[metric] = image_level_metrics(results, scene_name, metric)
            elif metric == 'image-f1max':
                scene_metrics[metric] = image_level_metrics(results, scene_name, metric)
            elif metric == 'pixel-auroc':
                scene_metrics[metric] = pixel_level_metrics(results, scene_name, metric)
            elif metric == 'pixel-ap':
                scene_metrics[metric] = pixel_level_metrics(results, scene_name, metric)
            elif metric == 'pixel-f1max':
                scene_metrics[metric] = pixel_level_metrics(results, scene_name, metric)
    elif not has_labels:
        logger.info(f"Skipping metrics calculation for scene {scene_name} (no labels)")
        scene_metrics = {metric: None for metric in args.metrics}
    else:
        logger.warning(f"Scene {scene_name} has labels but no valid results found, skipping metrics calculation")
        scene_metrics = {metric: None for metric in args.metrics}
    
    return {
        'scene': scene_name,
        'results': scene_metrics
    }


def aggregate_results(all_scene_results, logger, args):
    logger.info(f"\n{'='*60}")
    logger.info("Aggregating results from all scenes")
    logger.info(f"{'='*60}")
    
    metric_to_list = {
        'image-auroc': [],
        'image-ap': [],
        'image-f1max': [],
        'pixel-auroc': [],
        'pixel-ap': [],
        'pixel-f1max': [],
    }
    
    table_ls = []
    
    for scene_result in all_scene_results:
        if scene_result is None:
            continue
            
        scene = scene_result['scene']
        results = scene_result['results']
        
        if results is None:
            logger.warning(f"Scene {scene} has no results, skipping...")
            continue
        
        table = [scene]
        
        for metric in args.metrics:
            if metric in results:
                value = results[metric]
                if value is None or (isinstance(value, str) and value == "N/A"):
                    table.append("N/A")
                elif np.isnan(value):
                    table.append("N/A")
                else:
                    table.append(f"{value*100:.3f}")
                    metric_to_list[metric].append(value)
        
        table_ls.append(table)
    
    mean_row = ['mean']
    for metric in args.metrics:
        if metric_to_list[metric]:
            mean_value = np.mean(metric_to_list[metric])
            mean_row.append(f"{mean_value*100:.2f}")
        else:
            mean_row.append("N/A")
    
    table_ls.append(mean_row)
    
    from tabulate import tabulate
    headers = ['Scene'] + args.metrics
    logger.info("\n" + tabulate(table_ls, headers=headers, tablefmt="grid"))
    
    summary = {
        'scenes': {},
        'mean': {}
    }
    
    for scene_result in all_scene_results:
        if scene_result is None:
            continue
        scene = scene_result['scene']
        results = scene_result['results']
        summary['scenes'][scene] = {
            metric: results[metric] if metric in results else None
            for metric in args.metrics
        }
    
    for metric in args.metrics:
        if metric_to_list[metric]:
            summary['mean'][metric] = float(np.mean(metric_to_list[metric]))
        else:
            summary['mean'][metric] = None
    
    summary_path = os.path.join(args.save_path, 'smiyc_summary.json')
    with open(summary_path, 'w') as f:
        import json
        json.dump(summary, f, indent=2)
    
    logger.info(f"\nSummary saved to: {summary_path}")
    
    return summary


def test_smiyc(args):
    logger = get_logger(args.save_path, logfile_name=args.logfile_name)
    
    for key, value in sorted(vars(args).items()):
        logger.info(f'{key} = {value}')
    
    all_scenes = ['curvy-street', 'darkasphalt', 'darkasphalt2', 'driveway', 
                   'gravel', 'motorway', 'one-way-street', 'paving', 
                   'snowstorm1', 'snowstorm2', 'validation']
    
    logger.info(f"\nFound {len(all_scenes)} scenes in SMIYC dataset")
    logger.info(f"Scenes: {all_scenes}")
    
    if args.single_scene:
        if args.single_scene not in all_scenes:
            logger.error(f"Scene '{args.single_scene}' not found in dataset!")
            return
        logger.info(f"Testing only single scene: {args.single_scene}")
        all_scenes = [args.single_scene]
    
    all_scene_results = []
    
    for scene in all_scenes:
        try:
            result = test_single_scene(args, scene, logger)
            if result is not None:
                all_scene_results.append(result)
        except Exception as e:
            logger.error(f"Error testing scene {scene}: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
    
    if all_scene_results:
        summary = aggregate_results(all_scene_results, logger, args)
        logger.info("\n" + "="*60)
        logger.info("SMIYC dataset testing completed!")
        logger.info("="*60)
    else:
        logger.warning("No valid results obtained from any scene!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("NCLIPv3 - SMIYC Test", add_help=True)
    
    parser.add_argument("--pretrain_clip_root", type=str, default="/root/pretrains/CLIP",
                        help="pretrain clip model path")
    parser.add_argument("--test_data_name", type=str, default='smiyc')
    parser.add_argument("--test_data_path", type=str, default="/root/autodl-tmp/Datasets/SMIYC/dataset_ObstacleTrack",
                        help="path to SMIYC dataset")
    parser.add_argument("--save_path", type=str, default='./results/smiyc',
                        help='path to save results')
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint/',
                        help='path to checkpoint')
    parser.add_argument("--logfile_name", type=str, default='smiyc_test_log')
    parser.add_argument("--single_scene", type=str, default=None,
                        help="test only a single scene (e.g., 'validation')")
    parser.add_argument("--need_visualization", type=str2bool, default=False, help="need save figures or not")
    parser.add_argument("--save_fig_dir", type=str, default="./results/smiyc/figures", help="path to save figures")
    parser.add_argument("--metrics", type=str, nargs="+",
                        default=['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max'],
                        help="choose from:['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max']")
    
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
    
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--sigma", type=int, default=4)
    parser.add_argument("--align_lambda", type=float, default=0.1)
    parser.add_argument("--EMA_mode", type=str, default="cos_similarity")
    
    args = parser.parse_args()
    
    if args.multifusion_name and args.multifusion_name.lower() == 'none':
        args.multifusion_name = None
    
    setup_seed(args.seed)
    test_smiyc(args)
