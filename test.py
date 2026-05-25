import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HChannelLoss(nn.Module):
    def __init__(self, device='cpu'):
        super(HChannelLoss, self).__init__()
        self.device = device

    def RGB2H_mask(self, rgb_tensor):
        """计算图像的 H 通道掩膜（二值）"""
        rgb_from_hed = torch.tensor([
            [0.65, 0.70, 0.29],  # H
            [0.07, 0.99, 0.11],  # E
            [0.27, 0.57, 0.78]   # D
        ], dtype=torch.float32, device=self.device)

        hed_from_rgb = torch.linalg.inv(rgb_from_hed).to(self.device)

        eps = 1e-6
        rgb_tensor = torch.clamp(rgb_tensor, eps, 1.0)  # 避免 log(0)
        rgb_tensor = rgb_tensor.to(self.device)

        # Reshape to (B * H * W, 3)
        B, C, H, W = rgb_tensor.shape
        rgb_flat = rgb_tensor.permute(0, 2, 3, 1).reshape(-1, 3)

        # 转换到 HED 空间并取对数
        stains = -torch.log(rgb_flat) @ hed_from_rgb.T

        # 重构为 (B, H, W, 3)
        stains = stains.reshape(B, H, W, 3)

        # 提取 H 通道
        h_channel = stains[..., 0]

        # Sigmoid + 阈值二值化
        h_mask = 1 / (1 + torch.exp(-(h_channel - 0.3) * 100))
        h_mask_binary = (h_mask > 0.3).float()

        return h_mask_binary

    def forward(self, real_rgb, result_rgb):
        a = self.RGB2H_mask(real_rgb)
        b = self.RGB2H_mask(result_rgb)
        return F.l1_loss(a, b)


if __name__ == "__main__":
    # 读取图像
    img_path_1 = r'C:\Users\AA\Desktop\result\epoch_100_30_2_2_g.png'
    img_path_2 = r'C:\Users\AA\Desktop\result\epoch_100_20_2_2_r.png'


    img1 = cv2.imread(img_path_1)[:, :, ::-1].copy()  # BGR to RGB + 修复 stride
    img2 = cv2.imread(img_path_2)[:, :, ::-1].copy()

    # 转换为 float32 并归一化到 [0, 1]
    img1 = torch.from_numpy(img1).float().div(255.0)
    img2 = torch.from_numpy(img2).float().div(255.0)

    # 调整维度为 (1, 3, H, W)
    img1 = img1.permute(2, 0, 1).unsqueeze(0)
    img2 = img2.permute(2, 0, 1).unsqueeze(0)

    # 初始化损失类
    l1 = HChannelLoss(device='cpu')  # 或 'cuda' if available

    # 计算 H 通道的 L1 损失
    loss = l1(img1, img2)
    print(f"H Channel L1 Loss: {loss.item():.6f}")
