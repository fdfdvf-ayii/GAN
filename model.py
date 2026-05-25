import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torch.autograd import Variable
from torch.nn import Softmax
import functools
from reg.layers import DownBlock, Conv, ResnetTransformer
import os

sampling_align_corners = False

# The number of filters in each block of the encoding part (down-sampling).
ndf = {
    "A": [32, 64, 64, 64, 64, 64, 64],
}
# The number of filters in each block of the decoding part (up-sampling).
# If len(ndf[cfg]) > len(nuf[cfg]) - then the deformation field is up-sampled
# to match the input size.
nuf = {
    "A": [64, 64, 64, 64, 64, 64, 32],
}
# Indicate if res-blocks are used in the down-sampling path.
use_down_resblocks = {
    "A": True,
}
# indicate the number of res-blocks applied on the encoded features.
resnet_nblocks = {
    "A": 3,
}
# Indicate if the a final refinement layer is applied on the before deriving
# the deformation field
refine_output = {
    "A": True,
}
# The activation used in the down-sampling path.
down_activation = {
    "A": "leaky_relu",
}
# The activation used in the up-sampling path.
up_activation = {
    "A": "leaky_relu",
}


def encoder(gpu_ids=[]):
    decoder = None
    decoder = Coder(gpu_ids)
    if len(gpu_ids) > 0:
        decoder.cuda(gpu_ids[0])
    return decoder


def decode(gpu_ids=[]):
    decoder = None
    decoder = Discriminator(gpu_ids=gpu_ids)
    if len(gpu_ids) > 0:
        decoder.cuda(gpu_ids[0])
    return decoder


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
        self.relu = nn.PReLU()
        self.bn = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out


class ConvBlock_downsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock_downsample, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, padding_mode='replicate')
        self.relu = nn.PReLU()
        self.bn = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out


class ConvBlock_Res(nn.Module):
    def __init__(self, in_channels, out_channels, div, reduction):
        super(ConvBlock_Res, self).__init__()
        mid_channels = (in_channels + out_channels) // 2
        self.conv1 = ConvBlock(in_channels, mid_channels)
        self.conv2 = ConvBlock(mid_channels, mid_channels)

        self.conv3 = ConvBlock(mid_channels, mid_channels)
        self.conv_down = ConvBlock_downsample(mid_channels, out_channels)
        self.adjust_size = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0)
    def forward(self, x):
        out1 = self.conv1(x)
        out2 = self.conv2(out1)
        x=self.adjust_size(x)
        out3 = self.conv3(out2)+x
        out4 = self.conv_down(out2)
        return out4


class ConvBlock_Up_Res(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock_Up_Res, self).__init__()
        self.conv1 = ConvBlock(in_channels, in_channels)
        self.conv2 = ConvBlock(in_channels * 2, out_channels)

    def forward(self, x):
        out1 = self.conv1(x)
        out1 = torch.cat([out1, x], 1)
        out2 = self.conv2(out1)
        return out2


class ConvBlock_fusion(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock_fusion, self).__init__()
        mid_channels=(in_channels+out_channels)//2
        self.conv1=ConvBlock(in_channels,mid_channels)
        self.conv2=ConvBlock(mid_channels,mid_channels)
        self.conv3 = ConvBlock(mid_channels, out_channels)
        self.adjust_size = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
    def forward(self, x):
        out1 = self.conv1(x)
        out2 = self.conv2(out1)
        out3 = self.conv3(out2)
        x=self. adjust_size(x)
        return out3+x


class ConvBlock_fusion_out(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock_fusion_out, self).__init__()
        self.mid_channels=(in_channels+out_channels)/2
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
        #self.tanh = nn.PReLU()
        self.bn = nn.InstanceNorm2d(in_channels)
        self.relu = nn.PReLU()

        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')

    def forward(self, x):
        out1 = self.conv1(x)
        out1 = self.bn(out1)
        out1 = self.relu(out1)
        fusion = self.conv2(out1)
        return fusion


class CustomUpsampleLayer(nn.Module):
    def __init__(self, target_size=(1600, 1600)):
        super(CustomUpsampleLayer, self).__init__()
        self.target_size = target_size

    def forward(self, x):
        return F.interpolate(x, size=self.target_size, mode='bicubic', align_corners=False)


class ResUnet(torch.nn.Module):
    def __init__(self, nc_a, nc_b, cfg, init_func, init_to_identity):
        super(ResUnet, self).__init__()
        act = down_activation[cfg]
        # ------------ Down-sampling path
        self.ndown_blocks = len(ndf[cfg])
        self.nup_blocks = len(nuf[cfg])
        assert self.ndown_blocks >= self.nup_blocks
        in_nf = nc_a + nc_b
        conv_num = 1
        skip_nf = {}
        for out_nf in ndf[cfg]:
            setattr(
                self,
                "down_{}".format(conv_num),
                DownBlock(in_nf,out_nf,3,1,1,activation=act,init_func=init_func,bias=True,use_resnet=use_down_resblocks[cfg],use_norm=False,
                ),
            )
            skip_nf["down_{}".format(conv_num)] = out_nf
            in_nf = out_nf
            conv_num += 1
        conv_num -= 1
        if use_down_resblocks[cfg]:
            self.c1 = Conv(in_nf,2 * in_nf,1,1,0,activation=act,init_func=init_func,bias=True,use_resnet=False,use_norm=False,
            )
            self.t = (
                (lambda x: x)
                if resnet_nblocks[cfg] == 0
                else ResnetTransformer(2 * in_nf, resnet_nblocks[cfg], init_func)
            )
            self.c2 = Conv(2 * in_nf,in_nf,1,1,0,activation=act,init_func=init_func,bias=True,use_resnet=False,use_norm=False,
            )
        # ------------- Up-sampling path
        act = up_activation[cfg]
        for out_nf in nuf[cfg]:
            setattr(
                self,
                "up_{}".format(conv_num),
                Conv(
                    in_nf + skip_nf["down_{}".format(conv_num)],out_nf,3,1,1,bias=True,activation=act,init_fun=init_func,use_norm=False,use_resnet=False,
                ),
            )
            in_nf = out_nf
            conv_num -= 1
        if refine_output[cfg]:
            self.refine = nn.Sequential(
                ResnetTransformer(in_nf, 1, init_func),
                Conv(in_nf, in_nf, 1, 1, 0, use_resnet=False, init_func=init_func, activation=act, use_norm=False,
                     ),
            )
        else:
            self.refine = lambda x: x
        self.output = Conv(in_nf, 2, 3, 1, 1, use_resnet=False, bias=True,
                           init_func=("zeros" if init_to_identity else init_func), activation=None, use_norm=False, )

    def forward(self, img_a, img_b):
        x = torch.cat([img_a, img_b], 1)
        skip_vals = {}
        conv_num = 1
        # Down
        while conv_num <= self.ndown_blocks:
            x, skip = getattr(self, "down_{}".format(conv_num))(x)
            skip_vals["down_{}".format(conv_num)] = skip
            conv_num += 1
        if hasattr(self, "t"):
            x = self.c1(x)
            x = self.t(x)
            x = self.c2(x)
        # Up
        conv_num -= 1
        while conv_num > (self.ndown_blocks - self.nup_blocks):
            s = skip_vals["down_{}".format(conv_num)]
            x = F.interpolate(x, (s.size(2), s.size(3)), mode="bilinear")
            x = torch.cat([x, s], 1)
            x = getattr(self, "up_{}".format(conv_num))(x)
            conv_num -= 1
        x = self.refine(x)
        x = self.output(x)
        return x


class Decoder(nn.Module):
    def __init__(self, batch_size=2):
        super(Decoder, self).__init__()

        self.conv_v_5 = ConvBlock_Res(8, 32, div=1, reduction=1)
        self.conv_v_6 = ConvBlock_Res(32, 64, div=2, reduction=2)
        self.conv_v_7 = ConvBlock_Res(64, 128, div=4, reduction=4)
        self.conv_v_8 = ConvBlock_Res(128, 256, div=8, reduction=8)
        self.conv_v_9 = ConvBlock_Res(256, 512, div=16, reduction=16)
        self.Upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv_up5 = ConvBlock_fusion(512, 256)
        self.conv_up6 = ConvBlock_fusion(256 * 2, 128)
        self.conv_up7 = ConvBlock_fusion(128 * 2, 64)
        self.conv_up8 = ConvBlock_fusion(64 * 2, 32)
        self.conv_up9 = ConvBlock_fusion_out(32 * 2, 3)

    def forward(self, inp):
        v_1 = self.conv_v_5(inp)
        v_2 = self.conv_v_6(v_1)
        v_3 = self.conv_v_7(v_2)
        v_4 = self.conv_v_8(v_3)
        v_5 = self.conv_v_9(v_4)

        r_gb_up_out1 = self.Upsample(v_5)
        r_gb_up_out1 = self.conv_up5(r_gb_up_out1)
        r_gb_up_out1 = torch.cat([r_gb_up_out1, v_4], 1)
        r_gb_up_out2 = self.Upsample(r_gb_up_out1)
        r_gb_up_out2 = self.conv_up6(r_gb_up_out2)
        r_gb_up_out2 = torch.cat([r_gb_up_out2, v_3], 1)
        r_gb_up_out3 = self.Upsample(r_gb_up_out2)
        r_gb_up_out3 = self.conv_up7(r_gb_up_out3)
        r_gb_up_out3 = torch.cat([r_gb_up_out3, v_2], 1)
        r_gb_up_out4 = self.Upsample(r_gb_up_out3)
        r_gb_up_out4 = self.conv_up8(r_gb_up_out4)
        r_gb_up_out4 = torch.cat([r_gb_up_out4, v_1], 1)
        r_gb_up_out5 = self.Upsample(r_gb_up_out4)
        result = self.conv_up9(r_gb_up_out5)

        return result


class Coder(nn.Module):
    def __init__(self, gpu=[]):
        super(Coder, self).__init__()
        self.gpu_ids = [0]
        self.model = Decoder(batch_size=2)

    def forward(self, b420, b460, b540, b660, b780, b860, b900,b960):
        inp = torch.cat([b420, b460, b540, b660, b780, b860, b900,b960], 1).cuda()
        output = nn.parallel.data_parallel(self.model, inp, self.gpu_ids)
        return output


class Discriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d, use_sigmoid=False, gpu_ids=[7, 8],
                 use_parallel=True):
        super(Discriminator, self).__init__()
        self.gpu_ids = gpu_ids
        self.use_parallel = use_parallel
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = int(np.ceil((kw - 1) / 2))
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True)
        ]

        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 3)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                          kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 3)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                      kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]

        if use_sigmoid:
            sequence += [nn.Sigmoid()]

        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        if len(self.gpu_ids) and isinstance(input.data, torch.cuda.FloatTensor) and self.use_parallel:
            return nn.parallel.data_parallel(self.model, input, self.gpu_ids)
        else:
            return self.model(input)


class Reg(nn.Module):
    def __init__(self, height=1024, width=1024, in_channels_a=3, in_channels_b=3):
        super(Reg, self).__init__()
        # height,width=256,256
        # in_channels_a,in_channels_b=1,1
        init_func = "kaiming"
        init_to_identity = True

        # paras end------------

        self.oh, self.ow = height, width
        self.in_channels_a = in_channels_a
        self.in_channels_b = in_channels_b
        self.offset_map = ResUnet(
            self.in_channels_a,
            self.in_channels_b,
            cfg="A",
            init_func=init_func,
            init_to_identity=init_to_identity,
        )
        self.identity_grid = self.get_identity_grid()

    def get_identity_grid(self):
        x = torch.linspace(-1.0, 1.0, self.ow)
        y = torch.linspace(-1.0, 1.0, self.oh)
        xx, yy = torch.meshgrid([y, x])
        xx = xx.unsqueeze(dim=0)
        yy = yy.unsqueeze(dim=0)
        identity = torch.cat((yy, xx), dim=0).unsqueeze(0)
        return identity

    def forward(self, img_a, img_b):
        return self.offset_map(img_a, img_b)


if __name__ == "__main__":
    # 假设输入尺寸为 (batch_size=1, channels=64, height=32, width=32)
    x = torch.randn(1, 64, 32, 32)  # 随机生成输入数据
    in_channels = 64
    out_channels = 128

    # 创建模型
    model = ConvBlock_fusion(in_channels, out_channels)

    # 执行前向传播
    output = model(x)

    # 打印输出尺寸
    print(f"Output shape: {output.shape}")

