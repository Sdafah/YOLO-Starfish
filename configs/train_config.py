import argparse
from easydict import EasyDict as edict
from network.filters import *


__C                             = edict()
cfg                             = __C
# Consumers can get config by: from config import cfg


###########################################################################
# Filter Parameters
###########################################################################
# cfg.filters = [
#     ExposureFilter, GammaFilter, ImprovedWhiteBalanceFilter,
#     SaturationPlusFilter, ToneFilter, ContrastFilter, WNBFilter, ColorFilter
# ]

# cfg.filters = [GammaFilter, DefogFilter]
# cfg.num_filter_parameters = 2
#
# cfg.gamma_begin_param = 0
# cfg.defog_begin_param = 1

# cfg.filters = [DefogFilter]
# cfg.num_filter_parameters = 1
#
# cfg.defog_begin_param = 0

# cfg.filters = [UsmFilter]
# cfg.num_filter_parameters = 1
#
# cfg.usm_begin_param = 0

# cfg.filters = [
#     DefogFilter, UsmFilter
# ]
# cfg.num_filter_parameters = 2
#
# cfg.defog_begin_param = 0
# cfg.usm_begin_param = 1

# cfg.filters = [ExposureFilter, GammaFilter, ContrastFilter, UsmFilter]
# # cfg.filters = []
#
# cfg.num_filter_parameters = 4
#
# cfg.exposure_begin_param = 0
# cfg.gamma_begin_param = 1
# cfg.contrast_begin_param = 2
# cfg.usm_begin_param = 3


# cfg.filters = [ExposureFilter, GammaFilter, ToneFilter, ContrastFilter, UsmFilter]
# # cfg.filters = [GammaFilter]
# cfg.num_filter_parameters = 12
#
# cfg.exposure_begin_param = 0
# cfg.gamma_begin_param = 1
# cfg.tone_begin_param = 2
# cfg.contrast_begin_param = 10
# cfg.usm_begin_param = 11
# cfg.defog_begin_param = 0
#
# cfg.wb_begin_param = 1
# cfg.gamma_begin_param = 4
# cfg.tone_begin_param = 5
# cfg.contrast_begin_param = 13
# cfg.usm_begin_param = 14

# cfg.filters = [
#     DefogFilter, ImprovedWhiteBalanceFilter,  GammaFilter,
#     ToneFilter, ContrastFilter
# ]
# cfg.num_filter_parameters = 14
#
# cfg.defog_begin_param = 0
#
# cfg.wb_begin_param = 1
# cfg.gamma_begin_param = 4
# cfg.tone_begin_param = 5
# cfg.contrast_begin_param = 13

cfg.filters = [
    ImprovedWhiteBalanceFilter,  GammaFilter, ToneFilter, ContrastFilter, UsmFilter
]
cfg.num_filter_parameters = 5

cfg.wb_begin_param = 0
cfg.gamma_begin_param = 3
cfg.tone_begin_param = 4
cfg.contrast_begin_param = 12
cfg.usm_begin_param = 13

# cfg.filters = [
#     ImprovedWhiteBalanceFilter,  GammaFilter,
#     ToneFilter, ContrastFilter
# ]
# cfg.num_filter_parameters = 13
#
# cfg.wb_begin_param = 0
# cfg.gamma_begin_param = 3
# cfg.tone_begin_param = 4
# cfg.contrast_begin_param = 12

# cfg.filters = [
#     DefogFilter, ExposureFilter, ImprovedWhiteBalanceFilter, SaturationPlusFilter,
#     GammaFilter, ToneFilter, ContrastFilter, UsmFilter
# ]
# cfg.num_filter_parameters = 17
#
# cfg.defog_begin_param = 0
# cfg.exposure_begin_param = 1
# cfg.wb_begin_param = 2
# cfg.saturation_begin_param = 5
# cfg.gamma_begin_param = 6
# cfg.tone_begin_param = 7
# cfg.contrast_begin_param = 15
# cfg.usm_begin_param = 16

# cfg.filters = [
#     ImprovedWhiteBalanceFilter,  GammaFilter, ExposureFilter,
#     ToneFilter, ContrastFilter, DefogFilter
# ]
# cfg.num_filter_parameters = 15
#
# cfg.wb_begin_param = 0
# cfg.gamma_begin_param = 3
# cfg.exposure_begin_param = 4
# cfg.tone_begin_param = 5
# cfg.contrast_begin_param = 13
# cfg.defog_begin_param = 14
# cfg.color_begin_param = 5
#
# cfg.wnb_begin_param = 4
# cfg.level_begin_param = 5
# cfg.vignet_begin_param = 5


# Gamma = 1/x ~ x
cfg.curve_steps = 8
cfg.gamma_range = 3
cfg.exposure_range = 3.5
cfg.wb_range = 1.1
cfg.color_curve_range = (0.90, 1.10)
cfg.lab_curve_range = (0.90, 1.10)
cfg.tone_curve_range = (0.5, 2)
cfg.defog_range = (0.1, 1.0)
cfg.usm_range = (0.0, 5)
cfg.cont_range = (0.0, 1.0)