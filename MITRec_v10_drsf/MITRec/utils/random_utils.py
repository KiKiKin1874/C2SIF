import os
import random

import dgl
import numpy as np
import torch


def reset_seed(seed):
    seed = int(seed)

    print("set seed: {} ...".format(seed))

    # Python 随机环境
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 保证部分 CUDA 矩阵运算具有确定性
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    # Python 和 NumPy
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch CPU 和 GPU
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # CuDNN 确定性设置
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 对非确定性算子发出警告，而不是直接终止训练
    try:
        torch.use_deterministic_algorithms(True)
    except TypeError:
        # 兼容较旧版本 PyTorch
        torch.use_deterministic_algorithms(True)

    # DGL
    dgl.seed(seed)

    try:
        dgl.random.seed(seed)
    except Exception:
        pass
