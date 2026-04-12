from .MHA import MultiHeadAttention_MLP, MultiHeadAttention_X_Text
from .TTA import TestTimeAdapter_X_Text, TestTimeAdapter_MLP
from .ori_disc import ori_discriminator

# 创建一个字典来映射类名到对应的模块
class_map = {
    'MHAxT': MultiHeadAttention_X_Text,
    'MHAM': MultiHeadAttention_MLP,
    'TTAxT': TestTimeAdapter_X_Text,
    'TTAM': TestTimeAdapter_MLP,
    'ori': ori_discriminator
}

def load_discriminator(class_name, *args, **kwargs):
    """
    根据类名字符串和初始化参数返回类的一个新实例。

    :param class_name: 要实例化的类的名字（字符串）
    :param args: 传递给类构造函数的位置参数
    :param kwargs: 传递给类构造函数的关键字参数
    :return: 类的新实例
    :raises: KeyError 如果类名不在映射中
    """
    # 检查请求的类是否存在于映射中
    if class_name is None:
        return None
    elif class_name not in class_map:
        raise KeyError(f"Class '{class_name}' not found.")

    # 获取类并用提供的参数实例化
    cls = class_map[class_name]
    return cls(*args, **kwargs)

