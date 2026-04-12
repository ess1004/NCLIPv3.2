#!/usr/bin/env python3
import sys
import os

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import argparse
import torch
import CLIP_surgery as NCLIP
from smiyc_dataset import load_smiyc_dataset
from utils.other_utils import get_transform

def quick_test():
    print("Quick Test for SMIYC Dataset and NCLIP Model")
    print("=" * 60)
    
    args = argparse.Namespace(
        image_size=518,
        pretrain_clip_root="/root/pretrains/CLIP"
    )
    
    preprocess, target_transform = get_transform(args)
    
    print("\n1. Testing Dataset Loader...")
    dataset = load_smiyc_dataset(
        root="/root/autodl-tmp/Datasets/SMIYC/dataset_ObstacleTrack",
        transform=preprocess,
        target_transform=target_transform,
        scene_name='validation'
    )
    print(f"   Dataset loaded: {len(dataset)} samples")
    print(f"   Scene: {dataset.scene_name}")
    
    print("\n2. Testing CLIP Model Loading...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {device}")
    
    NCLIP_parameters = {
        "Prompt_length": 12, 
        "learnabel_text_embedding_depth": 9,
        "learnabel_text_embedding_length": 4
    }
    
    try:
        model, _ = NCLIP.load("ViT-L/14@336px", device=device,
                                        download_root=args.pretrain_clip_root,
                                        design_details=NCLIP_parameters)
        print(f"   Model loaded successfully")
        print(f"   Model type: ViT-L/14@336px")
    except Exception as e:
        print(f"   Error loading model: {e}")
        return False
    
    print("\n3. Testing Data Pipeline...")
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"   Sample image shape: {sample['img'].shape}")
        print(f"   Sample mask shape: {sample['img_mask'].shape}")
        print(f"   Sample path: {os.path.basename(sample['img_path'])}")
    else:
        print("   Warning: Dataset is empty!")
        return False
    
    print("\n" + "=" * 60)
    print("All tests passed successfully!")
    print("=" * 60)
    return True

if __name__ == '__main__':
    success = quick_test()
    sys.exit(0 if success else 1)
