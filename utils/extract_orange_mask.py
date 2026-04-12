import cv2
import numpy as np

def extract_orange_mask(color_mask_path):
    """
    从彩色mask中提取橙色区域
    
    Args:
        color_mask_path: 彩色mask文件路径
    
    Returns:
        binary_mask: 二值mask（0或255）
    """
    # 读取彩色mask
    color_mask = cv2.imread(color_mask_path, cv2.IMREAD_COLOR)
    if color_mask is None:
        return None
    
    # 转换为RGB
    color_mask = cv2.cvtColor(color_mask, cv2.COLOR_BGR2RGB)
    
    # 定义橙色范围（RGB）
    # 橙色大约是 (255, 165, 0) 到 (255, 200, 50)
    # 根据实际数据调整
    lower_orange = np.array([0, 100, 0])
    upper_orange = np.array([50, 255, 100])
    
    # 创建橙色mask
    orange_mask = cv2.inRange(color_mask, lower_orange, upper_orange)
    
    # 转换为二值图（0或255）
    binary_mask = (orange_mask > 0).astype(np.uint8) * 255
    
    return binary_mask
