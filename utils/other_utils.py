# from torchvision.transforms import Compose, Resize, ToTensor, Normalize, InterpolationMode
# from AnomalyCLIP_lib.transform import image_transform
# from AnomalyCLIP_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
import torchvision.transforms as transforms
import numpy as np
from .transform import image_transform
from .constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from PIL import Image
import os


def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)

def get_transform(args):
    preprocess = image_transform(args.image_size, is_train=False, mean = OPENAI_DATASET_MEAN, std = OPENAI_DATASET_STD)
    preprocess.transforms[0] = transforms.Resize(size=(args.image_size, args.image_size),
                                                 interpolation=transforms.InterpolationMode.BICUBIC,
                                                 max_size=None, antialias=None)
    preprocess.transforms[1] = transforms.CenterCrop(size=(args.image_size, args.image_size))
    target_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor()
    ])
    return preprocess, target_transform

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise TypeError('Boolean value expected.')

class OpenCVReader:
    def __init__(self, image_dir, color_mode):
        self.image_dir = image_dir
        self.color_mode = color_mode
        assert color_mode in ["RGB", "BGR", "GRAY"], f"{color_mode} not supported"
        if color_mode != "BGR":
            self.cvt_color = getattr(cv2, f"COLOR_BGR2{color_mode}")
        else:
            self.cvt_color = None

    def __call__(self, filename, is_mask=False):
        filename = os.path.join(self.image_dir, filename)
        assert os.path.exists(filename), filename
        if is_mask:
            img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
            return img
        img = cv2.imread(filename, cv2.IMREAD_COLOR)
        if self.color_mode != "BGR":
            img = cv2.cvtColor(img, self.cvt_color)
        return img


class PillowReader:
    def __init__(self, image_dir, color_mode):
        self.image_dir = image_dir
        self.color_mode = color_mode
        assert color_mode in ["RGB", "BGR", "GRAY"], f"{color_mode} not supported"

    def __call__(self, filename, is_mask=False):
        filename = os.path.join(self.image_dir, filename)
        assert os.path.exists(filename), filename
        img = Image.open(filename)

        if is_mask:
            img = img.convert("L")  # 转换为灰度图像
            return np.array(img)

        if self.color_mode == "RGB":
            img = img.convert("RGB")
        elif self.color_mode == "GRAY":
            img = img.convert("L")
        elif self.color_mode == "BGR":
            img = img.convert("RGB")
            img = np.array(img)[..., ::-1]
            return img

        return np.array(img)

from torch.utils.data import Sampler
import random

class DynamicSubsetSampler(Sampler):
    def __init__(self, dataset_size, subset_ratio=0.25):
        """
        自定义动态采样器
        Args:
            dataset_size (int): 数据集的总大小
            subset_ratio (float): 每次采样的比例 (如1/4)
        """
        self.dataset_size = dataset_size
        self.subset_size = int(dataset_size * subset_ratio)
        self.indices = list(range(dataset_size))
        self.call_count = 0  # 记录调用次数

    def __iter__(self):
        self.call_count += 1
        # print(f"Sampler __iter__ called {self.call_count} time(s)")
        random.shuffle(self.indices)
        subset_indices = self.indices[:self.subset_size]
        return iter(subset_indices)

    def __len__(self):
        # 返回子集大小
        return self.subset_size
