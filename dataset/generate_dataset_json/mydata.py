# -*- coding: utf-8 -*-
'''
@Time    : 2025/3/15 11:09
'''
import os
import json

# class XRaySolver:
#     def __init__(self, image_root=r'E:\DeepLearning\Datasets\new_test_data\x_ray',
#                  mask_root=r'E:\DeepLearning\Datasets\new_test_data\xray_mask',
#                  meta_path=r'E:\DeepLearning\Datasets\new_test_data\meta.json'):
#         """
#         初始化方法
#         :param image_root: 图像文件根目录
#         :param mask_root: 掩码文件根目录
#         :param meta_path: 元数据文件保存路径
#         """
#         self.image_root = image_root
#         self.mask_root = mask_root
#         self.meta_path = meta_path
#
#     def run(self):
#         info = dict(test={})  # 只需要测试集
#         anomaly_samples = 0  # 异常样本计数
#         normal_samples = 0  # 正常样本计数
#
#         # 获取所有图像文件名
#         img_names = os.listdir(self.image_root)
#         img_names.sort()  # 按文件名排序
#
#         # 获取所有掩码文件名
#         mask_names = os.listdir(self.mask_root)
#         mask_names.sort()  # 按文件名排序
#
#         # 遍历所有图像
#         cls_info = []
#         for img_name in img_names:
#             # 检查是否存在对应的掩码
#             mask_name = img_name  # 假设掩码文件名与图像文件名相同
#             if mask_name in mask_names:
#                 # 异常样本（有掩码）
#                 info_img = dict(
#                     img_path=f'x_ray/{img_name}',  # 图像路径
#                     mask_path=f'xray_mask/{mask_name}',  # 掩码路径
#                     cls_name='xray',  # 类别名称
#                     specie_name='abnormal',  # 子类别名称（异常）
#                     anomaly=1,  # 异常样本
#                 )
#                 anomaly_samples += 1
#             else:
#                 # 正常样本（无掩码）
#                 info_img = dict(
#                     img_path=f'x_ray/{img_name}',  # 图像路径
#                     mask_path='',  # 无掩码
#                     cls_name='xray',  # 类别名称
#                     specie_name='normal',  # 子类别名称（正常）
#                     anomaly=0,  # 正常样本
#                 )
#                 normal_samples += 1
#             cls_info.append(info_img)
#
#         # 将信息保存到测试集
#         info['test']['xray'] = cls_info
#
#         # 保存元数据到 JSON 文件
#         with open(self.meta_path, 'w') as f:
#             f.write(json.dumps(info, indent=4) + "\n")
#
#         # 打印统计信息
#         print('normal_samples:', normal_samples, 'anomaly_samples:', anomaly_samples)
import random
class XRaySolver:
    def __init__(self, image_root='E:/DeepLearning/Datasets/new_test_data/x_ray',
                 mask_root='E:/DeepLearning/Datasets/new_test_data/xray_mask'):
        self.image_root = image_root  # 图像路径
        self.mask_root = mask_root    # 掩码路径
        self.meta_path = 'E:/DeepLearning/Datasets/new_test_data/meta_1.json'  # 元数据保存路径

    def run(self):
        info = dict(train={}, test={})  # 包含训练集和测试集
        anomaly_samples_train = 0  # 训练集异常样本计数
        normal_samples_train = 0   # 训练集正常样本计数
        anomaly_samples_test = 0   # 测试集异常样本计数
        normal_samples_test = 0    # 测试集正常样本计数

        # 获取所有图像文件名
        img_names = os.listdir(self.image_root)
        img_names.sort()  # 按文件名排序

        # 获取所有掩码文件名
        mask_names = os.listdir(self.mask_root)
        mask_names.sort()  # 按文件名排序

        # 随机选择 10 张图作为测试集
        test_img_names = random.sample(img_names, 10)
        train_img_names = [name for name in img_names if name not in test_img_names]

        # 处理训练集
        train_info = []
        for img_name in train_img_names:
            mask_name = img_name  # 假设掩码文件名与图像文件名相同
            if mask_name in mask_names:
                # 异常样本（有掩码）
                info_img = dict(
                    img_path=f'x_ray/{img_name}',  # 图像路径
                    mask_path=f'xray_mask/{mask_name}',  # 掩码路径
                    cls_name='xray',  # 类别名称
                    specie_name='abnormal',  # 子类别名称（异常）
                    anomaly=1,  # 异常样本
                )
                anomaly_samples_train += 1
            else:
                # 正常样本（无掩码）
                info_img = dict(
                    img_path=f'x_ray/{img_name}',  # 图像路径
                    mask_path='',  # 无掩码
                    cls_name='xray',  # 类别名称
                    specie_name='normal',  # 子类别名称（正常）
                    anomaly=0,  # 正常样本
                )
                normal_samples_train += 1
            train_info.append(info_img)
        info['train']['xray'] = train_info

        # 处理测试集
        test_info = []
        for img_name in test_img_names:
            mask_name = img_name  # 假设掩码文件名与图像文件名相同
            if mask_name in mask_names:
                # 异常样本（有掩码）
                info_img = dict(
                    img_path=f'x_ray/{img_name}',  # 图像路径
                    mask_path=f'xray_mask/{mask_name}',  # 掩码路径
                    cls_name='xray',  # 类别名称
                    specie_name='abnormal',  # 子类别名称（异常）
                    anomaly=1,  # 异常样本
                )
                anomaly_samples_test += 1
            else:
                # 正常样本（无掩码）
                info_img = dict(
                    img_path=f'x_ray/{img_name}',  # 图像路径
                    mask_path='',  # 无掩码
                    cls_name='xray',  # 类别名称
                    specie_name='normal',  # 子类别名称（正常）
                    anomaly=0,  # 正常样本
                )
                normal_samples_test += 1
            test_info.append(info_img)
        info['test']['xray'] = test_info

        # 保存元数据到 JSON 文件
        with open(self.meta_path, 'w') as f:
            f.write(json.dumps(info, indent=4) + "\n")

        # 打印统计信息
        print('训练集:')
        print('normal_samples:', normal_samples_train, 'anomaly_samples:', anomaly_samples_train)
        print('测试集:')
        print('normal_samples:', normal_samples_test, 'anomaly_samples:', anomaly_samples_test)


# 运行代码
if __name__ == '__main__':
    solver = XRaySolver()
    solver.run()