#!/usr/bin/env python3
import sys
sys.path.append('..')

from smiyc_test.smiyc_dataset import load_smiyc_dataset
from utils.other_utils import get_transform
import torch

def test_dataset():
    print("Testing SMIYC Dataset Loader...")
    print("=" * 50)
    
    args = type('Args', (), {
        'image_size': 518
    })()
    
    preprocess, target_transform = get_transform(args)
    
    dataset = load_smiyc_dataset(
        root="/root/autodl-tmp/Datasets/SMIYC/dataset_ObstacleTrack",
        transform=preprocess,
        target_transform=target_transform,
        scene_name='validation'
    )
    
    print(f"Dataset length: {len(dataset)}")
    print(f"Scene name: {dataset.scene_name}")
    print(f"Object list: {dataset.obj_list}")
    print(f"Class name map: {dataset.class_name_map_class_id}")
    print()
    
    if len(dataset) > 0:
        sample = dataset[0]
        print("Sample keys:", sample.keys())
        print(f"Image shape: {sample['img'].shape}")
        print(f"Mask shape: {sample['img_mask'].shape if isinstance(sample['img_mask'], torch.Tensor) else 'PIL Image'}")
        print(f"Scene name: {sample['cls_name']}")
        print(f"Anomaly label: {sample['anomaly']}")
        print(f"Image path: {sample['img_path']}")
        print()
        
        print("Testing first 5 samples...")
        for i in range(min(5, len(dataset))):
            sample = dataset[i]
            mask = sample['img_mask']
            if isinstance(mask, torch.Tensor):
                has_anomaly = mask.sum() > 0
            else:
                has_anomaly = (torch.tensor(np.array(mask)) > 0).any()
            print(f"Sample {i}: {sample['img_path'].split('/')[-1]}, Has anomaly: {has_anomaly}")
    else:
        print("Warning: Dataset is empty!")
    
    print()
    print("=" * 50)
    print("Dataset test completed successfully!")

if __name__ == '__main__':
    import numpy as np
    test_dataset()
