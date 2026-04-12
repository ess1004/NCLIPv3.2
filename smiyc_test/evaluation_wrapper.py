import os
import torch
import numpy as np
from copy import deepcopy
from utils.tester import evaluation
from utils.metrics import image_level_metrics, pixel_level_metrics
from utils.process_utils import process_text_features


def evaluation_wrapper(model, prompt_learner_PAD, adapter, fusion, discriminator,
                       test_data, device, logger, args,
                       need_visualization=False, save_fig_dir=None, has_labels=True):
    if has_labels:
        return evaluation(model, prompt_learner_PAD, adapter, fusion, discriminator,
                         test_data, device, logger, args,
                         need_visualization=need_visualization,
                         save_fig_dir=save_fig_dir)
    else:
        return evaluation_no_labels(model, prompt_learner_PAD, adapter, fusion, discriminator,
                                    test_data, device, logger, args,
                                    need_visualization=need_visualization,
                                    save_fig_dir=save_fig_dir)


def evaluation_no_labels(model, prompt_learner_PAD, adapter, fusion, discriminator,
                         test_data, device, logger, args,
                         need_visualization=False, save_fig_dir=None):
    logger.info("Running inference without labels (no metrics calculation)")
    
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
    
    scene_name = test_data.scene_name
    results = {scene_name: {'gt_sp': [], 'imgs_masks': [], 'anomaly_maps': [], 'pr_sp': [], 'img_paths': []}}
    
    with torch.no_grad():
        for i, sample in enumerate(test_data):
            img = sample['img'].unsqueeze(0).to(device)
            img_path = sample['img_path']
            
            logger.info(f"Processing {i+1}/{len(test_data)}: {img_path}")
            
            image_features, patch_features = model.encode_image(img, features_list=args.features_list,
                                                                VVatten_layers=args.VVatten_layers)
            
            adapted_features = adapter(image_features, is_training=False)
            adapted_features = adapted_features / adapted_features.norm(dim=-1, keepdim=True)
            
            patch_feature = fusion(patch_features)
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
            
            (text_features, loss_match_abnormal,
             text_ori_features) = process_text_features(prompt_learner_PAD, model)
            
            if args.discriminator_name != "ori":
                (image_anomaly_scores, patch_anomaly_scores,
                 similarity_map, anomaly_map) = discriminator(patch_features=patch_feature,
                                                          text_features=text_features,
                                                          text_ori_features=text_ori_features,
                                                          image_size=args.image_size)
            else:
                (image_anomaly_scores, patch_anomaly_scores,
                 similarity_map, anomaly_map) = discriminator(patch_features=patch_feature,
                                                          text_features=text_features,
                                                          image_features=adapted_features,
                                                          image_size=args.image_size)
            
            anomaly_map_np = anomaly_map.squeeze().cpu().numpy()
            
            if anomaly_map_np.ndim == 1:
                anomaly_map_np = anomaly_map_np.reshape(1, -1)
            
            results[scene_name]['anomaly_maps'].append(torch.from_numpy(anomaly_map_np))
            results[scene_name]['img_paths'].append(img_path)
            
            if need_visualization and save_fig_dir:
                try:
                    from utils.visualization import visualizer
                    
                    os.makedirs(save_fig_dir, exist_ok=True)
                    save_name = os.path.basename(img_path).replace('.webp', '_result.png')
                    save_path = os.path.join(save_fig_dir, save_name)
                    
                    if anomaly_map_np.ndim == 2:
                        visualizer(img_path, anomaly_map_np[np.newaxis, ...], args.image_size, save_path)
                    else:
                        visualizer(img_path, anomaly_map_np, args.image_size, save_path)
                    
                    logger.info(f"Saved visualization to {save_path}")
                except Exception as e:
                    logger.warning(f"Failed to save visualization: {e}")
    
    logger.info(f"Inference completed for {scene_name}: {len(test_data)} images")
    
    return results
