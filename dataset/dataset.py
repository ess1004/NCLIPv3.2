import torch.utils.data as data
import json
from PIL import Image
import numpy as np
import os
import os.path as osp
from typing import List, Dict, Union
from utils.other_utils import PillowReader, OpenCVReader


def generate_class_info(dataset_name):
    class_name_map_class_id = {}
    if dataset_name == 'mvtec':
        obj_list = ['carpet', 'bottle', 'hazelnut', 'leather', 'cable', 'capsule', 'grid', 'pill',
                    'transistor', 'metal_nut', 'screw', 'toothbrush', 'zipper', 'tile', 'wood']
    elif dataset_name == 'mvtec_debug':
        obj_list = ['bottle']
    elif dataset_name == 'visa':
        obj_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                    'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    elif dataset_name == 'mpdd':
        obj_list = ['bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes']
    elif dataset_name == 'btad':
        obj_list = ['01', '02', '03']
    elif dataset_name == 'DAGM_KaggleUpload':
        obj_list = ['Class1','Class2','Class3','Class4','Class5','Class6','Class7','Class8','Class9','Class10']
    # elif dataset_name == 'SDD':
    #     obj_list = ['electrical commutators']
    elif dataset_name == 'SDD':
        obj_list = ['SDD']
    elif dataset_name == 'DTD':
        obj_list = ['Woven_001', 'Woven_127', 'Woven_104', 'Stratified_154', 'Blotchy_099', 'Woven_068', 'Woven_125', 'Marbled_078', 'Perforated_037', 'Mesh_114', 'Fibrous_183', 'Matted_069']

    # elif dataset_name == 'colon':
    #     obj_list = ['colon']
    # elif dataset_name == 'ISBI':
    #     obj_list = ['skin']
    # elif dataset_name == 'Chest':
    #     obj_list = ['chest']
    elif dataset_name == 'br35h':
        obj_list = ['brain']
    elif dataset_name == 'headCT':
        obj_list = ['headct']
    elif dataset_name == 'BrainMRI':
        obj_list = ['brain_mri']

    elif dataset_name == 'ISIC':
        obj_list = ['isic']
    elif dataset_name == 'clinicDB':
        obj_list = ['ClinicDB']
    elif dataset_name == 'colonDB':
        obj_list = ['ColonDB']
    elif dataset_name == 'TN3K':
        obj_list = ['tn3k']
    elif dataset_name == 'Kvasir':
        obj_list = ['colon']
    elif dataset_name == 'Endo':
        obj_list = ['colon']
    elif dataset_name == 'mydata':
        obj_list = ['xray']
    elif dataset_name == 'real-iad':
        obj_list = ['audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser',
                    'fire_hood', 'mint', 'mounts', 'pcb', 'phone_battery',
                    'plastic_nut', 'plastic_plug', 'porcelain_doll', 'regulator', 'rolled_strip_base',
                    'sim_card_set', 'switch', 'tape', 'terminalblock', 'toothbrush',
                    'toy', 'toy_brick', 'transistor1', 'u_block', 'usb',
                    'usb_adaptor', 'vcpill', 'wooden_beads', 'woodstick', 'zipper']
    elif dataset_name == 'smiyc':
        from smiyc import generate_class_info as smiyc_class_info
        return smiyc_class_info(dataset_name)
    else:
        raise NotImplementedError(f'Dataset {dataset_name} not implemented')


    for k, index in zip(obj_list, range(len(obj_list))):
        class_name_map_class_id[k] = index

    return obj_list, class_name_map_class_id


class Dataset(data.Dataset):
    def __init__(self, root, transform, target_transform, dataset_name, mode='test'):
        self.dataset_name = dataset_name
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.data_all = []
        meta_info = json.load(open(f'{self.root}/meta.json', 'r'))
        name = self.root.split('/')[-1]
        meta_info = meta_info[mode]

        self.cls_names = list(meta_info.keys())
        for cls_name in self.cls_names:
            self.data_all.extend(meta_info[cls_name])
        self.length = len(self.data_all)

        self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        data = self.data_all[index]
        img_path, mask_path, cls_name, specie_name, anomaly = data['img_path'], data['mask_path'], data['cls_name'], \
                                                              data['specie_name'], data['anomaly']
        img = Image.open(os.path.join(self.root, img_path))
        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
        else:
            if os.path.isdir(os.path.join(self.root, mask_path)):
                # just for classification not report error
                img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
            else:
                # Check if this is SMIYC dataset with color-coded masks
                if self.dataset_name == 'smiyc':
                    # Extract orange region from color mask
                    from smiyc import extract_orange_mask
                    full_mask_path = os.path.join(self.root, mask_path)
                    binary_mask = extract_orange_mask(full_mask_path)
                    if binary_mask is not None:
                        img_mask = Image.fromarray(binary_mask, mode='L')
                    else:
                        img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
                else:
                    img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
                    img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
        # transforms
        img = self.transform(img) if self.transform is not None else img
        img_mask = self.target_transform(   
            img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        img_mask = [] if img_mask is None else img_mask
        return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
                'img_path': os.path.join(self.root, img_path), "cls_id": self.class_name_map_class_id[cls_name]}


class ExplicitDataset(data.Dataset):
    def __init__(self,
        image_reader,
        cfg,
        img_preprocess,
        mask_preprocess,
        mode='test',):
        self.image_reader = image_reader
        self.training = True if mode == "train" else False
        self.img_transform = img_preprocess
        self.mask_transform = mask_preprocess

        if mode == "train":
            cfg.update(cfg.get("train", {}))
        else:
            cfg.update(cfg.get("test", {}))
        self.meta_file = cfg["meta_file"]

        if isinstance(self.meta_file, str):
            self.meta_file = [self.meta_file]

        # construct metas
        self.metas = sum((self.load_explicit(path, self.training)
                          for path in self.meta_file), [])
        self.obj_list, self.class_name_map_class_id = generate_class_info('real-iad')

    @staticmethod
    def load_explicit(path: str, is_training: bool) -> List[Dict[str, Union[str, int]]]:
        SAMPLE_KEYS = {'category', 'anomaly_class', 'image_path', 'mask_path'}

        with open(path, 'r') as fp:
            info = json.load(fp)
            assert isinstance(info, dict) and all(
                key in info for key in ('meta', 'train', 'test')
            )
            meta = info['meta']
            train = info['train']
            test = info['test']
            raw_samples = train if is_training else test

        assert isinstance(raw_samples, list) and all(
            isinstance(sample, dict) and set(sample.keys()) == SAMPLE_KEYS
            for sample in raw_samples
        )
        assert isinstance(meta, dict)
        prefix = meta['prefix']
        normal_class = meta['normal_class']

        if is_training:
            return [dict(filename=osp.join(prefix, sample['image_path']),
                         label_name=normal_class, label=0,
                         clsname=sample['category'])
                    for sample in raw_samples]
        else:
            def as_normal(sample):
                return (sample['mask_path'] is None or
                        sample['anomaly_class'] == normal_class)

            return [dict(
                filename=osp.join(prefix, sample['image_path']),
                maskname=None if as_normal(sample)
                else osp.join(prefix, sample['mask_path']),
                label=0 if as_normal(sample) else 1,
                label_name=sample['anomaly_class'],
                clsname=sample['category']
            ) for sample in raw_samples]

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, index):
        input = {}
        meta = self.metas[index]

        # read image
        filename = meta["filename"]
        label = meta["label"]
        image = self.image_reader(meta["filename"])
        # image = np.array(image)
        input.update(
            {
                "filename": filename,
                "ori_height": image.shape[0],
                "ori_width": image.shape[1],
                # "ori_height": image.size[1],
                # "ori_width": image.size[0],
                # "label": label,
                "anomaly": label,
            }
        )

        if meta.get("clsname", None):
            input["cls_name"] = meta["clsname"]
        else:
            input["clsname"] = filename.split("/")[-4]

        image = Image.fromarray(image, "RGB")

        # read / generate mask
        if meta.get("maskname", None):
            input['maskname'] = meta['maskname']
            mask = self.image_reader(meta["maskname"], is_mask=True)
        else:
            input['maskname'] = ''
            if label == 0:  # good
                mask = np.zeros((image.height, image.width)).astype(np.uint8)
            elif label == 1:  # defective
                mask = (np.ones((image.height, image.width)) * 255).astype(np.uint8)
            else:
                raise ValueError("Labels must be [None, 0, 1]!")

        mask = Image.fromarray(mask, "L")

        image = self.img_transform(image) if self.img_transform is not None else image
        mask = self.mask_transform(mask) if self.mask_transform is not None and mask is not None else mask
        mask = [] if mask is None else mask

        input.update({"img": image, "img_mask": mask})
        return input

def load_dataset(root,
                 transform,
                 target_transform,
                 dataset_name):
    if dataset_name.lower() in ["real-iad", "real", "iad", "realiad", "real_iad"]:
        from dataset.realiad_config import get_dataset_config
        dataset_config = get_dataset_config(root)

        if dataset_config["image_reader"]["type"] == "opencv":
            image_reader = OpenCVReader(**dataset_config["image_reader"]["kwargs"])
        elif dataset_config["image_reader"]["type"] == "PIL":
            image_reader = PillowReader(**dataset_config["image_reader"]["kwargs"])
        else:
            raise TypeError("no supported image reader type: {}".format(dataset_config["image_reader"]["type"]))

        dataset = ExplicitDataset(
            image_reader = image_reader,
            cfg = dataset_config,
            img_preprocess=transform,
            mask_preprocess=target_transform,
            mode='test',
        )
    else:
        dataset = Dataset(root, transform=transform, target_transform=target_transform, dataset_name=dataset_name)

    return dataset