# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Ultralytics modules.

Example:
    Visualize a module with Netron.
    ```python
    from ultralytics.nn.modules import *
    import torch
    import os

    x = torch.ones(1, 128, 40, 40)
    m = Conv(128, 128)
    f = f'{m._get_name()}.onnx'
    torch.onnx.export(m, x, f)
    os.system(f'onnxsim {f} {f} && open {f}')
    ```
"""
import sys
sys.path.append('/data/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_zdy1_IAPM')

from .MDFA import (
    MDFA,
    MDFA_f_v0, MDFA_f_v0_1,
    A_of_MDFA, B_of_MDFA,
    B_of_MDFA_2,
    B_of_MDFA_tongdao_with_DSC,
    B_of_MDFA_tongdao_with_C,
    B_of_MDFA_tongdao_PIC, B_of_MDFA_tongdao_PIC_2,
    B_of_MDFA_tongdao_PIC_to_code,
    B_of_MDFA_tongdao_PIC_3,
    B_of_MDFA_tongdao_PIC_Star,
)

from .gated_dip import (
    GatedDIP,
)

from network.dip import(
    CNN_PP,
)

from .IPAM import(
    IPAM,
    IPAM_CatOrigin,
)

from .block import (
    C1,
    C2,
    C3,
    C3TR,
    DFL,
    SPP,
    SPPELAN,
    SPPF,
    ADown,
    BNContrastiveHead,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C3Ghost,
    C3x,
    CBFuse,
    CBLinear,
    ContrastiveHead,
    GhostBottleneck,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    Proto,
    RepC3,
    RepNCSPELAN4,
    ResNetLayer,
    Silence,

    Bottleneck_Star, C2fStar,
    ConvBN, StarBlock, C2f_StarBlock,
    StarBlock_v2, C2f_StarBlock_v2,
    StarBlock_v3, C2f_StarBlock_v3,
    DemoBlock, C2f_DemoBlock,
    _GS_Conv, GSConv, C2f_GSConv_StarBlock_v2,
)
from .conv import (
    CBAM,
    ChannelAttention,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostConv,
    LightConv,
    RepConv,
    SpatialAttention,
)
from .head import OBB, Classify, Detect, Pose, RTDETRDecoder, Segment, WorldDetect
from .transformer import (
    AIFI,
    MLP,
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
    LayerNorm2d,
    MLPBlock,
    MSDeformAttn,
    TransformerBlock,
    TransformerEncoderLayer,
    TransformerLayer,
)

__all__ = (
    "Conv",
    "Conv2",
    "LightConv",
    "RepConv",
    "DWConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "TransformerLayer",
    "TransformerBlock",
    "MLPBlock",
    "LayerNorm2d",
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C2fAttn",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "Detect",
    "Segment",
    "Pose",
    "Classify",
    "TransformerEncoderLayer",
    "RepC3",
    "RTDETRDecoder",
    "AIFI",
    "DeformableTransformerDecoder",
    "DeformableTransformerDecoderLayer",
    "MSDeformAttn",
    "MLP",
    "ResNetLayer",
    "OBB",
    "WorldDetect",
    "ImagePoolingAttn",
    "ContrastiveHead",
    "BNContrastiveHead",
    "RepNCSPELAN4",
    "ADown",
    "SPPELAN",
    "CBFuse",
    "CBLinear",
    "Silence",

    "CNN_PP",
    "IPAM", "IPAM_CatOrigin",

    "Bottleneck_Star", "C2fStar",
    "ConvBN", "StarBlock", "C2f_StarBlock",
    "StarBlock_v2", "C2f_StarBlock_v2",
    "StarBlock_v3", "C2f_StarBlock_v3",
    "DemoBlock", "C2f_DemoBlock",
    "_GS_Conv", "GSConv", "C2f_GSConv_StarBlock_v2",

    "GatedDIP",

    "MDFA",
    "MDFA_f_v0", "MDFA_f_v0_1",
    "A_of_MDFA", "B_of_MDFA",
    "B_of_MDFA_2",
    "B_of_MDFA_tongdao_with_DSC",
    "B_of_MDFA_tongdao_with_C",  # 这个和B_of_MDFA_2一样，需要改
    "B_of_MDFA_tongdao_PIC", "B_of_MDFA_tongdao_PIC_2",
    "B_of_MDFA_tongdao_PIC_to_code",
    "B_of_MDFA_tongdao_PIC_3",
    "B_of_MDFA_tongdao_PIC_Star",
)
