import torch.utils.data as data
import os
import os.path as osp
from PIL import Image
import numpy as np
import glob
import re


def generate_class_info(dataset_name):
    if dataset_name == 'smiyc':
        obj_list = ['curvy-street', 'darkasphalt', 'darkasphalt2', 'driveway', 
                   'gravel', 'motorway', 'one-way-street', 'paving', 
                   'snowstorm1', 'snowstorm2', 'validation']
    else:
        raise NotImplementedError(f'Dataset {dataset_name} not implemented')
    
    class_name_map_class_id = {}
    for k, index in zip(obj_list, range(len(obj_list))):
        class_name_map_class_id[k] = index
    
    return obj_list, class_name_map_class_id


class SMIYCDataset(data.Dataset):
    def __init__(self, root, transform, target_transform, scene_name='validation', load_all_images=False):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.scene_name = scene_name
        self.load_all_images = load_all_images
        
        self.images_dir = osp.join(root, 'images')
        self.labels_dir = osp.join(root, 'labels_masks')
        
        self.image_list = []
        self.label_list = []
        
        if scene_name == 'all':
            image_files = sorted(glob.glob(osp.join(self.images_dir, '*.webp')))
            for img_file in image_files:
                img_name = osp.basename(img_file)
                label_file = osp.join(self.labels_dir, img_name.replace('.webp', '_labels_semantic.png'))
                
                if load_all_images or osp.exists(label_file):
                    self.image_list.append(img_file)
                    if osp.exists(label_file):
                        self.label_list.append(label_file)
                    else:
                        self.label_list.append(None)
        else:
            pattern = f"{scene_name}_*.webp"
            image_files = sorted(glob.glob(osp.join(self.images_dir, pattern)))
            
            for img_file in image_files:
                img_name = osp.basename(img_file)
                label_file = osp.join(self.labels_dir, img_name.replace('.webp', '_labels_semantic.png'))
                
                if load_all_images or osp.exists(label_file):
                    self.image_list.append(img_file)
                    if osp.exists(label_file):
                        self.label_list.append(label_file)
                    else:
                        self.label_list.append(None)
        
        self.length = len(self.image_list)
        
        self.obj_list, self.class_name_map_class_id = generate_class_info('smiyc')
    
    def __len__(self):
        return self.length
    
    def has_labels(self):
        return any(label is not None for label in self.label_list)
    
    def __getitem__(self, index):
        img_path = self.image_list[index]
        label_path = self.label_list[index]
        
        img = Image.open(img_path).convert('RGB')
        
        if label_path is not None and osp.exists(label_path):
            label = np.array(Image.open(label_path))
            anomaly_mask = (label == 1).astype(np.uint8)
            anomaly_mask = Image.fromarray(anomaly_mask * 255, mode='L')
            has_label = True
        else:
            anomaly_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
            has_label = False
        
        img = self.transform(img) if self.transform is not None else img
        anomaly_mask = self.target_transform(anomaly_mask) if self.target_transform is not None else anomaly_mask
        
        return {
            'img': img,
            'img_mask': anomaly_mask,
            'cls_name': self.scene_name,
            'anomaly': 1,
            'img_path': img_path,
            'cls_id': self.class_name_map_class_id.get(self.scene_name, 0),
            'has_label': has_label
        }


def load_smiyc_dataset(root, transform, target_transform, scene_name='validation', load_all_images=False):
    return SMIYCDataset(root, transform, target_transform, scene_name, load_all_images)
