import os
import json
import numpy as np
import skimage.draw
import cv2
from skimage.draw import polygon

IMAGE_FOLDER = r"E:\DeepLearning\Datasets\new_test_data\xray"
MASK_FOLOER = r"E:\DeepLearning\Datasets\new_test_data\xray_mask\\"
PATH_ANNOTATION_JSON = r'E:\DeepLearning\Datasets\new_test_data\xray\via_project_15Mar2025_10h9m_json.json'

# 加载VIA导出的json文件
annotations = json.load(open(PATH_ANNOTATION_JSON, 'r'))
# imgs = annotations["_via_img_metadata"]

for imgId in annotations:
    filename = annotations[imgId]['filename']
    regions = annotations[imgId]['regions']
    if len(regions) <= 0:
        continue


    # 图片路径
    image_path = os.path.join(IMAGE_FOLDER, filename)
    # 读出图片，目的是获取到宽高信息
    image = cv2.imread(image_path)  # image = skimage.io.imread(image_path)
    height, width = image.shape[:2]
    # 创建空的mask
    maskImage = np.zeros((height, width), dtype=np.uint8)

    # # 遍历所有标注区域
    # for region in regions:
    #     polygons = region['shape_attributes']
    #
    #     # 获取多边形的点
    #     countOfPoints = len(polygons['all_points_x'])
    #     points = [None] * countOfPoints
    #     for i in range(countOfPoints):
    #         x = int(polygons['all_points_x'][i])
    #         y = int(polygons['all_points_y'][i])
    #         points[i] = (x, y)
    #
    #     # 将点转换为轮廓
    #     contours = np.array(points)
    #
    #     # 遍历图片所有坐标，检查是否在多边形内
    #     for i in range(width):
    #         for j in range(height):
    #             if cv2.pointPolygonTest(contours, (i, j), False) > 0:
    #                 maskImage[j, i] = 255  # 在多边形内的点设为 1

    # 遍历所有标注区域
    for region in regions:
        polygons = region['shape_attributes']
        rr, cc = polygon(
            [int(y) for y in polygons['all_points_y']],
            [int(x) for x in polygons['all_points_x']],
            shape=(height, width)
        )
        maskImage[rr, cc] = 1

    savePath = MASK_FOLOER + filename
    # 保存mask
    # cv2.imwrite(savePath, maskImage)
    # 保存或处理 maskImage
    cv2.imwrite(savePath, maskImage * 255)



    # # 取出第一个标注的类别，本例只标注了一个物件
    # polygons = regions[0]['shape_attributes']
    #
    #
    # countOfPoints = len(polygons['all_points_x'])
    # points = [None] * countOfPoints
    # for i in range(countOfPoints):
    #     x = int(polygons['all_points_x'][i])
    #     y = int(polygons['all_points_y'][i])
    #     points[i] = (x, y)
    #
    # contours = np.array(points)
    #
    # # 遍历图片所有坐标
    # for i in range(width):
    #     for j in range(height):
    #         if cv2.pointPolygonTest(contours, (i, j), False) > 0:
    # #             maskImage[j, i] = 1
    #
    # savePath = MASK_FOLOER + filename
    # # 保存mask
    # cv2.imwrite(savePath, maskImage)