import torch
import torch.nn.functional as F
import os
def compute_histogram(image, bins=256):
    # 假设image的形状为 (1, 3, 256, 256)
    batch_size, channels, height, width = image.shape
    
    # 初始化直方图
    histograms = torch.zeros((batch_size, channels, bins)).to(image.device)
    
    # 计算每个通道的直方图
    for b in range(batch_size):
        for c in range(channels):
            hist = torch.histc(image[b, c], bins=bins, min=0.0, max=1.0)
            histograms[b, c] = hist / hist.sum()  # 归一化
    
    return histograms

def color_histogram_loss(source, target, bins=256):
    source_hist = compute_histogram(source, bins)
    target_hist = compute_histogram(target, bins)
    loss = F.mse_loss(source_hist, target_hist)
    return loss
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = '1'
    # 示例图像（假设已归一化到[0, 1]范围内），形状为(1, 3, 256, 256)
    source_image = torch.rand((1, 3, 256, 256)).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    target_image = torch.rand((1, 3, 256, 256)).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    # 计算颜色直方图损失
    loss = color_histogram_loss(source_image, target_image)
    print(f"Color Histogram Loss: {loss.item()}")
