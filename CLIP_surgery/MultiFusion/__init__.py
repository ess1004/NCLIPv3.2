from .NF import NoFusion, NoFusion1, FusionAvg, FusionMax
from .ABFA import ABFA
from .AGFF import AGFF, AGFF_Reverse
from .CFNet import CascadeFusionNetwork, CascadeFusionNetwork_Reverse
from .CFP import CFPNet, CFPNet_Reverse
from .CSEM import CSEM
from .GLCF import GlobalLocalContextFusion, GlobalLocalContextFusion_Reverse
from .RFM import ResidualFusionModule
# from CLIP_surgery.MultiFusion import *

# 创建一个字典来映射类名到对应的模块
class_map = {
    'ABFA': ABFA,
    'AGFF': AGFF,
    'AGFF_R': AGFF_Reverse,
    'CFNet': CascadeFusionNetwork,
    'CFNet_R': CascadeFusionNetwork_Reverse,
    'CFP': CFPNet,
    'CFP_R': CFPNet_Reverse,
    'CSEM': CSEM,
    'GLCF': GlobalLocalContextFusion,
    'GLCF_R': GlobalLocalContextFusion_Reverse,
    'RFM': ResidualFusionModule,
    'NF': NoFusion,
    'NF1': NoFusion1,
    'avgF': FusionAvg,
    'maxF': FusionMax,
}


def load_multifusion(class_name, *args, **kwargs):
    """
    根据类名字符串和初始化参数返回类的一个新实例。

    :param class_name: 要实例化的类的名字（字符串）
    :param args: 传递给类构造函数的位置参数
    :param kwargs: 传递给类构造函数的关键字参数
    :return: 类的新实例
    :raises: KeyError 如果类名不在映射中
    """
    # 检查请求的类是否存在于映射中
    if class_name not in class_map:
        raise KeyError(f"Class '{class_name}' not found.")

    # 获取类并用提供的参数实例化
    cls = class_map[class_name]
    return cls(*args, **kwargs)

