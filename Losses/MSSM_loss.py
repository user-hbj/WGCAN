import torch
import torch.nn as nn
from pytorch_msssim import ms_ssim

class MSSSIMLoss(nn.Module):
    def __init__(self):
        super(MSSSIMLoss, self).__init__()

    def forward(self, generated_image, real_image):
        # 分离通道
        gen_channels = torch.split(generated_image, 1, dim=1)
        real_channels = torch.split(real_image, 1, dim=1)

        # 分别计算每个通道的 MSSSIM
        msssim_per_channel = [ms_ssim(gen, real, data_range=1.0) for gen, real in zip(gen_channels, real_channels)]

        # 取每个通道 MSSSIM 的平均值
        avg_msssim = torch.mean(torch.stack(msssim_per_channel))

        # 将 MSSSIM 作为损失返回（1 - MSSSIM）
        loss = 1 - avg_msssim
        return loss

# 示例用法
if __name__ == "__main__":
    # 创建 MSSSIMLoss 对象
    msssim_loss_fn = MSSSIMLoss()

    # 示例生成的 RGBA 图像和真实的 RGBA 图像
    generated_image = torch.rand((1, 4, 256, 256))  # 生成的 RGBA 图像
    real_image = torch.rand((1, 4, 256, 256))       # 真实的 RGBA 图像

    # 计算损失
    loss = msssim_loss_fn(generated_image, real_image)
    print(f"MSSSIM Loss: {loss.item()}")
