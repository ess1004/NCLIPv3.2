# -*- coding: utf-8 -*-
'''
@Time    : 2025/3/15 15:12
'''
from utils import *
import json
import os
from PIL import Image

def polygon_area(x, y):
    """利用鞋带公式计算多边形面积"""
    area = 0.0
    n = len(x)
    for i in range(n):
        j = (i + 1) % n
        area += x[i] * y[j] - x[j] * y[i]
    return abs(area) / 2.0

# 构造COCO格式基础模板（各部分内容后续填充）
coco = {
    "info": {
        "description": "COCO dataset converted from VIA",
        "url": "",
        "version": "1.0",
        "year": 2025,
        "contributor": "",
        "date_created": "2025-03-15"
    },
    "licenses": [],
    "images": [],
    "annotations": [],
    "categories": []
}

# 用于维护类别名称到 id 的映射（初始为空）
category_mapping = {}

# 读取 VIA 文件
with open(r'E:\Software Downloads\edge downloads/via_export_json.json', 'r', encoding='utf-8') as f:
    via_data = json.load(f)

image_id = 1
annotation_id = 1

# 指定图片存放目录，请根据实际情况修改
images_dir = r"E:\DeepLearning\Datasets\new_test_data\x_ray"

for key, item in via_data.items():
    # 获取图片的文件名
    file_name = item.get("filename", "")
    # 构造图片的完整路径
    image_path = os.path.join(images_dir, file_name)
    try:
        with Image.open(image_path) as img:
            width, height = img.size
    except Exception as e:
        print(f"读取图片 {image_path} 失败：{e}")
        width, height = 0, 0
    # 构造 image 信息
    image_info = {
        "id": image_id,
        "file_name": file_name,
        "width": width,
        "height": height
    }
    coco["images"].append(image_info)

    regions = item.get("regions", [])
    for region in regions:
        shape_attr = region.get("shape_attributes", {})
        region_attr = region.get("region_attributes", {})

        # 针对多边形标注
        if shape_attr.get("name") == "polygon":
            all_points_x = shape_attr.get("all_points_x", [])
            all_points_y = shape_attr.get("all_points_y", [])
            if len(all_points_x) != len(all_points_y) or len(all_points_x) < 3:
                # 非法多边形，跳过
                continue
            # segmentation 要求是二维数组，这里将多边形点展开成一维列表
            segmentation = [sum([[x, y] for x, y in zip(all_points_x, all_points_y)], [])]
            # 计算 bbox： [最小x, 最小y, 宽度, 高度]
            x_min = min(all_points_x)
            y_min = min(all_points_y)
            x_max = max(all_points_x)
            y_max = max(all_points_y)
            bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
            # 计算区域面积
            area = polygon_area(all_points_x, all_points_y)

        # 针对矩形标注
        elif shape_attr.get("name") == "rect":
            x = shape_attr.get("x", 0)
            y = shape_attr.get("y", 0)
            width_rect = shape_attr.get("width", 0)
            height_rect = shape_attr.get("height", 0)
            bbox = [x, y, width_rect, height_rect]
            # 用矩形四个顶点构造 segmentation
            segmentation = [[x, y, x + width_rect, y, x + width_rect, y + height_rect, x, y + height_rect]]
            area = width_rect * height_rect
        else:
            # 对于其他标注类型暂不处理
            continue

        # 从 region_attributes 中获取类别名称，假设取第一个非空值
        category_name = None
        if region_attr:
            for v in region_attr.values():
                if v:
                    category_name = v
                    break
        if category_name is None:
            category_name = "default"

        # 如果该类别尚未添加，则添加到 categories 中
        if category_name not in category_mapping:
            new_id = len(category_mapping) + 1
            category_mapping[category_name] = new_id
            coco["categories"].append({"id": new_id, "name": category_name})
        category_id = category_mapping[category_name]

        # 构造 annotation 对象
        annotation = {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": segmentation,
            "area": area,
            "bbox": bbox,
            "iscrowd": 0
        }
        coco["annotations"].append(annotation)
        annotation_id += 1

    image_id += 1

# 拆分数据集：验证集选取 10 张图片，其余为训练集
all_images = coco["images"]
all_annotations = coco["annotations"]

# 这里简单将前10张作为验证集，如有需要可改为随机抽取
val_images = all_images[:10]
train_images = all_images[10:]

# 根据 image_id 对应拆分 annotation
val_image_ids = set([img["id"] for img in val_images])
val_annotations = [ann for ann in all_annotations if ann["image_id"] in val_image_ids]
train_annotations = [ann for ann in all_annotations if ann["image_id"] not in val_image_ids]

# 构造训练集和验证集的 COCO 数据结构
coco_train = {
    "info": coco["info"],
    "licenses": coco["licenses"],
    "images": train_images,
    "annotations": train_annotations,
    "categories": coco["categories"]
}

coco_val = {
    "info": coco["info"],
    "licenses": coco["licenses"],
    "images": val_images,
    "annotations": val_annotations,
    "categories": coco["categories"]
}

# 分别保存为 train.json 和 val.json
with open('train.json', 'w', encoding='utf-8') as f:
    json.dump(coco_train, f, ensure_ascii=False, indent=2)

with open('val.json', 'w', encoding='utf-8') as f:
    json.dump(coco_val, f, ensure_ascii=False, indent=2)

print("转换完成，生成的 COCO 格式文件为：train.json 和 val.json")