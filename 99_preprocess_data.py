# 把autodl-fs/Datasets.zip解压到autodl-tmp/dataset
import zipfile
import os

# 定义源 ZIP 文件路径和目标解压目录
zip_path = '/root/autodl-fs/Datasets.zip'
extract_to = '/root/autodl-tmp/dataset'

# 确保目标目录存在
os.makedirs(extract_to, exist_ok=True)

# 解压 ZIP 文件
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_to)

print(f"已成功将 {zip_path} 解压到 {extract_to}")