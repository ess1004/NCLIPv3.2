# -*- coding: utf-8 -*-
'''
@Time    : 2025/3/16 14:46
'''
from utils import *
import os

# 文件夹路径
folder_path = r"E:\DeepLearning\Datasets\new_test_data\ndts\val"

# 获取该文件夹中的所有文件
for filename in os.listdir(folder_path):
    # 只处理图片文件，例如bmp格式
    if filename.endswith(".bmp"):
        old_file_path = os.path.join(folder_path, filename)

        # 构造新的文件名
        new_filename = filename.replace(".bmp", "_ori.bmp")
        new_file_path = os.path.join(folder_path, new_filename)

        # 重命名文件
        os.rename(old_file_path, new_file_path)
        print(f"Renamed: {filename} -> {new_filename}")
