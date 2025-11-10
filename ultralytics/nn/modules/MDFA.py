import torch
from torch import nn
import torch.nn.functional as F

__all__ = (
    "MDFA",
    "MDFA_f_v0", "MDFA_f_v0_1",
    "A_of_MDFA", "B_of_MDFA",
    "B_of_MDFA_2",
    "B_of_MDFA_tongdao_with_DSC",
    "B_of_MDFA_tongdao_with_C", # 这个和B_of_MDFA_2一样，需要改
    "B_of_MDFA_tongdao_PIC", "B_of_MDFA_tongdao_PIC_2",
    "B_of_MDFA_tongdao_PIC_to_code",
    "B_of_MDFA_tongdao_PIC_3",
    "B_of_MDFA_tongdao_PIC_Star",
    "B_of_MDFA_tongdao_PIC_noKongjian",
)

class tongdao(nn.Module):  #处理通道部分   函数名就是拼音名称
    # 通道模块初始化，输入通道数为in_channel
    def __init__(self, in_channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 自适应平均池化，输出大小为1x1
        self.fc = nn.Conv2d(in_channel, 1, kernel_size=1, bias=False)  # 1x1卷积用于降维
        self.relu = nn.ReLU(inplace=True)  # ReLU激活函数，就地操作以节省内存

    # 前向传播函数
    def forward(self, x):
        b, c, _, _ = x.size()  # 提取批次大小和通道数
        # print(x.size(), "负一")
        y = self.avg_pool(x)  # 应用自适应平均池化
        # print(y.size(), "零")
        y = self.fc(y)  # 应用1x1卷积
        # print(y.size(),"一，已恢复")
        y = self.relu(y)  # 应用ReLU激活
        # print(y.size(),"二")
        y = nn.functional.interpolate(y, size=(x.size(2), x.size(3)), mode='nearest')  # 调整y的大小以匹配x的空间维度
        # print(y.size(),"三")
        return x * y.expand_as(x)  # 将计算得到的通道权重应用到输入x上，实现特征重校准

class kongjian(nn.Module):
    # 空间模块初始化，输入通道数为in_channel
    def __init__(self, in_channel):
        super().__init__()
        self.Conv1x1 = nn.Conv2d(in_channel, 1, kernel_size=1, bias=False)  # 1x1卷积用于产生空间激励
        self.norm = nn.Sigmoid()  # Sigmoid函数用于归一化

    # 前向传播函数
    def forward(self, x):
        y = self.Conv1x1(x)  # 应用1x1卷积
        y = self.norm(y)  # 应用Sigmoid函数
        return x * y  # 将空间权重应用到输入x上，实现空间激励

class hebing(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel):
        super().__init__()
        self.tongdao = tongdao(in_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao(U)  # 通过通道模块处理输入U
        return torch.max(U_tongdao, U_kongjian)  # 取两者的逐元素最大值，结合通道和空间激励


class MDFA(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(MDFA, self).__init__()
        self.branch1 = nn.Sequential(# 第一分支：使用1x1卷积，保持通道维度不变，不使用空洞
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential( # 第二分支：使用3x3卷积，空洞率为6，可以增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=6 * rate, dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential( # 第三分支：使用3x3卷积，空洞率为12，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=12 * rate, dilation=12 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(# 第四分支：使用3x3卷积，空洞率为18，最大化感受野的扩展
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=18 * rate, dilation=18 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch5_conv = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True) # 第五分支：全局特征提取，使用全局平均池化后的1x1卷积处理
        # 原代码
        self.branch5_bn = nn.BatchNorm2d(dim_out, momentum=bn_mom)
        # 更改后的代码(已被注释)
        # self.branch5_bn = nn.GroupNorm(num_groups=1, num_channels=dim_out)
        self.branch5_relu = nn.ReLU(inplace=True)
        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.Hebing=hebing(in_channel=dim_out*5)# 整合通道和空间特征的合并模块

    def forward(self, x):
        [b, c, row, col] = x.size()
        # 应用各分支
        conv1x1 = self.branch1(x)
        conv3x3_1 = self.branch2(x)
        conv3x3_2 = self.branch3(x)
        conv3x3_3 = self.branch4(x)
        # 全局特征提取
        global_feature = torch.mean(x, 2, True)
        global_feature = torch.mean(global_feature, 3, True)
        global_feature = self.branch5_conv(global_feature)
        global_feature = self.branch5_bn(global_feature)
        global_feature = self.branch5_relu(global_feature)
        global_feature = F.interpolate(global_feature, (row, col), None, 'bilinear', True)

        # 合并所有特征
        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_2, conv3x3_3, global_feature], dim=1)
        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(feature_cat)
        larry_feature_cat = larry * feature_cat
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result

class MDFA_f_v0(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(MDFA_f_v0, self).__init__()
        self.step1 = nn.Sequential(# 第一步：使用1x1卷积，保持通道维度不变，不使用空洞
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step2 = nn.Sequential( # 第二步：使用3x3卷积，空洞率为3，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=3 * rate, dilation=3 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step3 = nn.Sequential( # 第三步：使用3x3卷积，空洞率为3，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=3 * rate, dilation=3 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step4 = nn.Sequential(# 第四步：使用3x3卷积，空洞率为3，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=3 * rate, dilation=3 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step5 = nn.Sequential(# 第五步：全局特征提取，使用全局平均池化后的1x1卷积处理
            nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True)
        )

        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.Hebing=hebing(in_channel=dim_out*5)# 整合通道和空间特征的合并模块

    def forward(self, x):
        [b, c, row, col] = x.size()
        # 应用各步骤
        x0 = x

        x1 = self.step1(x) + x

        x2 = self.step2(x) + x1

        x3 = self.step3(x) + x2

        x4 = self.step4(x) + x3

        x5 = torch.mean(x4, 2, True)
        x5 = torch.mean(x5, 3, True)
        x5 = self.step5(x5)
        x5 = F.interpolate(x5, (row, col), None, 'bilinear', True) + x4


        # 合并所有特征
        feature_cat = torch.cat([x1, x2, x3, x4, x5], dim=1)
        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(feature_cat)
        larry_feature_cat = larry * feature_cat
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result

class MDFA_f_v0_1(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(MDFA_f_v0_1, self).__init__()
        self.step1 = nn.Sequential(# 第一步：使用1x1卷积，保持通道维度不变，不使用空洞
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step2 = nn.Sequential( # 第二步：使用3x3卷积，空洞率为2，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=2 * rate, dilation=2 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step3 = nn.Sequential( # 第三步：使用3x3卷积，空洞率为2，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=2 * rate, dilation=2 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step4 = nn.Sequential(# 第四步：使用3x3卷积，空洞率为2，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=2 * rate, dilation=2 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step5 = nn.Sequential(# 第五步：全局特征提取，使用全局平均池化后的1x1卷积处理
            nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True)
        )

        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.Hebing=hebing(in_channel=dim_out*5)# 整合通道和空间特征的合并模块

    def forward(self, x):
        [b, c, row, col] = x.size()
        # 应用各步骤
        x0 = x

        x1 = self.step1(x) + x

        x2 = self.step2(x) + x1

        x3 = self.step3(x) + x2

        x4 = self.step4(x) + x3

        x5 = torch.mean(x4, 2, True)
        x5 = torch.mean(x5, 3, True)
        x5 = self.step5(x5)
        x5 = F.interpolate(x5, (row, col), None, 'bilinear', True) + x4


        # 合并所有特征
        feature_cat = torch.cat([x1, x2, x3, x4, x5], dim=1)
        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(feature_cat)
        larry_feature_cat = larry * feature_cat
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result

class A_of_MDFA(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(A_of_MDFA, self).__init__()
        self.step1 = nn.Sequential(# 第一步：使用1x1卷积，保持通道维度不变，不使用空洞
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step2 = nn.Sequential( # 第二步：使用3x3卷积，空洞率为2，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=2 * rate, dilation=2 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step3 = nn.Sequential( # 第三步：使用3x3卷积，空洞率为2，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=2 * rate, dilation=2 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step4 = nn.Sequential(# 第四步：使用3x3卷积，空洞率为2，进一步增加感受野
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=2 * rate, dilation=2 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.step5 = nn.Sequential(# 第五步：全局特征提取，使用全局平均池化后的1x1卷积处理
            nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        [b, c, row, col] = x.size()
        # 应用各步骤
        x0 = x

        x1 = self.step1(x) + x

        x2 = self.step2(x) + x1

        x3 = self.step3(x) + x2

        x4 = self.step4(x) + x3

        x5 = torch.mean(x4, 2, True)
        x5 = torch.mean(x5, 3, True)
        x5 = self.step5(x5)
        x5 = F.interpolate(x5, (row, col), None, 'bilinear', True) + x4


        # 合并所有特征
        feature_cat = torch.cat([x1, x2, x3, x4, x5], dim=1)

        return feature_cat

class B_of_MDFA(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA, self).__init__()

        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.Hebing=hebing(in_channel=dim_in)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(x)
        larry_feature_cat = larry * x
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result

class tongdao_2(nn.Module):  #处理通道部分   函数名就是拼音名称
    # 通道模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 自适应平均池化，输出大小为1x1
        self.fc = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False)  # 1xout_channel卷积
        self.relu = nn.ReLU(inplace=True)  # ReLU激活函数，就地操作以节省内存

    # 前向传播函数
    def forward(self, x):
        b, c, _, _ = x.size()  # 提取批次大小和通道数
        y = self.avg_pool(x)  # 应用自适应平均池化
        y = self.fc(y)  # 应用1xout_channel卷积
        y = self.relu(y)  # 应用ReLU激活
        y = nn.functional.interpolate(y, size=(x.size(2), x.size(3)), mode='nearest')  # 调整y的大小以匹配x的空间维度
        return x * y.expand_as(x)  # 将计算得到的通道权重应用到输入x上，实现特征重校准

class hebing_2(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.tongdao_2 = tongdao_2(in_channel, out_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao_2(U)  # 通过通道模块处理输入U
        return torch.max(U_tongdao, U_kongjian)  # 取两者的逐元素最大值，结合通道和空间激励

class B_of_MDFA_2(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_2, self).__init__()

        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.Hebing=hebing_2(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(x)
        larry_feature_cat = larry * x
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result



class tongdao_with_DSC(nn.Module):  #处理通道部分   函数名就是拼音名称
    # 通道模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 自适应平均池化，输出大小为1x1
        self.DSC = nn.Conv2d(in_channel, out_channel, kernel_size=1, groups=in_channel, bias=False)  # DSC卷积
        self.relu = nn.ReLU(inplace=True)  # ReLU激活函数，就地操作以节省内存

    # 前向传播函数
    def forward(self, x):
        b, c, _, _ = x.size()  # 提取批次大小和通道数
        y = self.avg_pool(x)  # 应用自适应平均池化
        y = self.DSC(y)  # 应用DSC卷积
        y = self.relu(y)  # 应用ReLU激活
        y = nn.functional.interpolate(y, size=(x.size(2), x.size(3)), mode='nearest')  # 调整y的大小以匹配x的空间维度
        return x * y.expand_as(x)  # 将计算得到的通道权重应用到输入x上，实现特征重校准

class hebing_tongdao_with_DSC(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.tongdao_with_DSC = tongdao_with_DSC(in_channel, out_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao_with_DSC(U)  # 通过通道模块处理输入U
        return torch.max(U_tongdao, U_kongjian)  # 取两者的逐元素最大值，结合通道和空间激励

class B_of_MDFA_tongdao_with_DSC(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_with_DSC, self).__init__()

        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.Hebing=hebing_tongdao_with_DSC(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(x)
        larry_feature_cat = larry * x
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result




class tongdao_with_C(nn.Module):  #处理通道部分   函数名就是拼音名称
    # 通道模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 自适应平均池化，输出大小为1x1
        self.C = nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)  # ReLU激活函数，就地操作以节省内存

    # 前向传播函数
    def forward(self, x):
        b, c, _, _ = x.size()  # 提取批次大小和通道数
        y = self.avg_pool(x)  # 应用自适应平均池化
        y = self.C(y)
        y = self.relu(y)  # 应用ReLU激活
        y = nn.functional.interpolate(y, size=(x.size(2), x.size(3)), mode='nearest')  # 调整y的大小以匹配x的空间维度
        return x * y.expand_as(x)  # 将计算得到的通道权重应用到输入x上，实现特征重校准

class hebing_tongdao_with_C(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.tongdao_with_C = tongdao_with_C(in_channel, out_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao_with_C(U)  # 通过通道模块处理输入U
        return torch.max(U_tongdao, U_kongjian)  # 取两者的逐元素最大值，结合通道和空间激励

class B_of_MDFA_tongdao_with_C(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_with_C, self).__init__()

        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.Hebing=hebing_tongdao_with_C(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(x)
        larry_feature_cat = larry * x
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result




class tongdao_PIC(nn.Module):  #处理通道部分   函数名就是拼音名称
    # 通道模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        mid_channel = in_channel // 2
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 自适应平均池化，输出大小为1x1
        self.c1 = nn.Conv2d(in_channel, mid_channel, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)  # ReLU激活函数，就地操作以节省内存
        self.c2 = nn.Conv2d(mid_channel, out_channel, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid() # Sigmoid激活函数，归一化

    # 前向传播函数
    def forward(self, x):
        b, c, _, _ = x.size()  # 提取批次大小和通道数
        y = self.avg_pool(x)  # 应用自适应平均池化
        y = self.c1(y)  # 应用c1
        y = self.relu(y)  # 应用ReLU激活
        y = self.c2(y)  # 应用c2
        y = self.sigmoid(y)
        y = nn.functional.interpolate(y, size=(x.size(2), x.size(3)), mode='nearest')  # 调整y的大小以匹配x的空间维度
        return x * y.expand_as(x)  # 将计算得到的通道权重应用到输入x上，实现特征重校准

class hebing_tongdao_PIC(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.tongdao_PIC = tongdao_PIC(in_channel, out_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao_PIC(U)  # 通过通道模块处理输入U
        return U_tongdao + U_kongjian  # 取两者的逐元素和

class B_of_MDFA_tongdao_PIC(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_PIC, self).__init__()
        self.Hebing=hebing_tongdao_PIC(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        result = self.Hebing(x)

        return result

class B_of_MDFA_tongdao_PIC_2(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_PIC_2, self).__init__()
        self.Hebing=hebing_tongdao_PIC(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(x)
        result = larry * x

        return result

class B_of_MDFA_tongdao_PIC_noKongjian(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_PIC_noKongjian, self).__init__()
        self.tongdao_PIC = tongdao_PIC(dim_in, dim_out)  # 创建通道子模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        tongdao_result = self.tongdao_PIC(x)

        return tongdao_result + x




class hebing_tongdao_PIC_to_code(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.tongdao_PIC = tongdao_PIC(in_channel, out_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao_PIC(U)  # 通过通道模块处理输入U
        return torch.max(U_tongdao, U_kongjian)  # 取两者的逐元素最大值

class B_of_MDFA_tongdao_PIC_to_code(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_PIC_to_code, self).__init__()

        self.conv_cat = nn.Sequential( # 合并所有分支的输出，并通过1x1卷积降维
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.Hebing=hebing_tongdao_PIC(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        larry = self.Hebing(x)
        larry_feature_cat = larry * x
        # 最终输出经过降维处理
        result = self.conv_cat(larry_feature_cat)

        return result




class hebing_tongdao_PIC_3(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.tongdao_PIC = tongdao_PIC(in_channel, out_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao_PIC(U)  # 通过通道模块处理输入U
        return U_tongdao + U_kongjian + U  # 取三者之和

class B_of_MDFA_tongdao_PIC_3(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_PIC_3, self).__init__()
        self.Hebing=hebing_tongdao_PIC_3(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        result = self.Hebing(x)

        return result




class tongdao_PIC_Star(nn.Module):  #处理通道部分   函数名就是拼音名称
    # 通道模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        mid_channel = in_channel // 2
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 自适应平均池化，输出大小为1x1
        self.f1 = nn.Conv2d(in_channel, mid_channel, kernel_size=1, bias=False)
        self.f2 = nn.Conv2d(in_channel, mid_channel, kernel_size=1, bias=False)
        self.f2relu = nn.ReLU(inplace=True)
        self.g = nn.Conv2d(mid_channel, out_channel, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid() # Sigmoid激活函数，归一化

    # 前向传播函数
    def forward(self, x):
        b, c, _, _ = x.size()  # 提取批次大小和通道数
        y = self.avg_pool(x)  # 应用自适应平均池化
        y1, y2 = self.f1(y), self.f2(y)  # 应用f1,f2
        y = self.f2relu(y2) + y1
        y = self.g(y)  # 应用c2
        y = self.sigmoid(y)
        y = nn.functional.interpolate(y, size=(x.size(2), x.size(3)), mode='nearest')  # 调整y的大小以匹配x的空间维度
        return x * y.expand_as(x)  # 将计算得到的通道权重应用到输入x上，实现特征重校准

class hebing_tongdao_PIC_Star(nn.Module):    #函数名为合并, 意思是把空间和通道分别提取的特征合并起来
    # 合并模块初始化，输入通道数为in_channel
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.tongdao_PIC_Star = tongdao_PIC_Star(in_channel, out_channel)  # 创建通道子模块
        self.kongjian = kongjian(in_channel)  # 创建空间子模块

    # 前向传播函数
    def forward(self, U):
        U_kongjian = self.kongjian(U)  # 通过空间模块处理输入U
        U_tongdao = self.tongdao_PIC_Star(U)  # 通过通道模块处理输入U
        return U_tongdao + U_kongjian  # 取两者的逐元素和

class B_of_MDFA_tongdao_PIC_Star(nn.Module):                       ##多尺度空洞融合注意力模块。
    def __init__(self, dim_in, dim_out, bn_mom=0.1):# 初始化多尺度空洞卷积结构模块，dim_in和dim_out分别是输入和输出的通道数，rate是空洞率，bn_mom是批归一化的动量
        super(B_of_MDFA_tongdao_PIC_Star, self).__init__()
        self.Hebing=hebing_tongdao_PIC_Star(in_channel=dim_in, out_channel=dim_out)# 整合通道和空间特征的合并模块

    def forward(self, x):

        # 应用合并模块进行通道和空间特征增强
        result = self.Hebing(x)

        return result

if __name__ == '__main__':
    input = torch.randn(3, 32, 64, 64)  # 随机生成输入数据
    model = MDFA(dim_in=32,dim_out=32)  # 实例化模块
    output = model(input)  # 将输入通过模块处理
    print(output.shape)  # 输出处理后的数据形状