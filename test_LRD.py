import argparse
import os
import time
import torch
import torch.nn.functional as F
import numpy as np
import logging
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import torch.utils.data as data
from tqdm import tqdm

from models.WCGAN_Two import MGCC  # 确保路径匹配你的工程结构

# ==========================================
# 1. 测试精简数据集类 (读取 npy 与 EV 解析)
# ==========================================
class SIDLRDTestDataset(data.Dataset):
    def __init__(self, data_dir, image_list_file, processed_dir):
        self.processed_dir = processed_dir 
        assert os.path.exists(self.processed_dir), f"processed_dir: {self.processed_dir} 不存在。"
        
        list_path = os.path.join(data_dir, image_list_file)
        self.img_info = []
        
        with open(list_path, 'r') as f:
            for i, img_pair in enumerate(f):
                img_pair = img_pair.strip()
                if not img_pair:
                    continue
                parts = img_pair.split()
                gt_path, input_path = parts[0], parts[1]
                
                ev_str = parts[3] if len(parts) >= 4 else "Unknown_EV"
                iso_str = parts[2] if len(parts) >= 3 else "Unknown_ISO"
                
                filename = os.path.basename(input_path).replace('.DNG', '')
                
                self.img_info.append({
                    'input_path': input_path,
                    'gt_path': gt_path,
                    'filename': filename,
                    'ev': ev_str,
                    'iso': iso_str,
                    'index': i
                })
                
        print(f"成功加载 {len(self.img_info)} 张测试图片信息。")

    def __len__(self):
        return len(self.img_info)

    def __getitem__(self, index):
        info = self.img_info[index]
        input_raw = np.load(os.path.join(self.processed_dir, 'input_raw', f'{index}.npy'))
        gt_raw = np.load(os.path.join(self.processed_dir, 'gt_raw', f'{index}.npy'))
        gt_rgb = np.load(os.path.join(self.processed_dir, 'gt_rgb', f'{index}.npy'))
        
        input_raw = torch.from_numpy(np.ascontiguousarray(input_raw)).float()
        gt_raw = torch.from_numpy(np.ascontiguousarray(gt_raw)).float()
        gt_rgb = torch.from_numpy(np.ascontiguousarray(gt_rgb)).float()

        return {
            'input_raw': input_raw,
            'gt_raw': gt_raw,
            'gt_rgb': gt_rgb,
            'filename': info['filename'],
            'ev': info['ev'],
            'iso': info['iso']
        }


# ==========================================
# 2. 测试主函数 (整图直出版)
# ==========================================
def test_model(args):
    # 构建规范的输出文件夹结构
    save_dir = os.path.join(args.result_dir, 'Test_Results')
    save_denoised_dir = os.path.join(save_dir, 'denoised')
    save_clean_dir = os.path.join(save_dir, 'clean')
    os.makedirs(save_denoised_dir, exist_ok=True)
    os.makedirs(save_clean_dir, exist_ok=True)
    
    logging.basicConfig(
        filename=os.path.join(save_dir, 'test_results.log'), 
        level=logging.INFO, 
        format='%(message)s'
    )
    
    testset = SIDLRDTestDataset(
        data_dir=args.data_dir, 
        image_list_file=args.test_list,  
        processed_dir=args.processed_dir
    )
    test_loader = DataLoader(testset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MGCC().to(device)
    
    print(f"正在加载模型权重: {args.weights_path}")
    model.load_state_dict(torch.load(args.weights_path, map_location=device))
    model.eval() 
    
    metrics = {
        '-1EV': {'rgb_psnr': 0.0, 'rgb_ssim': 0.0, 'raw_psnr': 0.0, 'raw_ssim': 0.0, 'count': 0},
        '-2EV': {'rgb_psnr': 0.0, 'rgb_ssim': 0.0, 'raw_psnr': 0.0, 'raw_ssim': 0.0, 'count': 0},
        '-3EV': {'rgb_psnr': 0.0, 'rgb_ssim': 0.0, 'raw_psnr': 0.0, 'raw_ssim': 0.0, 'count': 0},
        'Overall': {'rgb_psnr': 0.0, 'rgb_ssim': 0.0, 'raw_psnr': 0.0, 'raw_ssim': 0.0, 'count': 0}
    }
    
    total_time = 0.0
    print("================ 开始测试 (整图推理模式) ================")
    logging.info("================ 开始测试 (整图推理模式) ================")
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Testing")
        for i, data in enumerate(pbar):
            input_raw = data['input_raw'].cuda(non_blocking=True)
            gt_rgb = data['gt_rgb'].cuda(non_blocking=True)
            gt_raw = data['gt_raw'].cuda(non_blocking=True)

            filename = data['filename'][0]
            ev_level = data['ev'][0]
            iso_level = data['iso'][0]
            
            if ev_level not in metrics:
                metrics[ev_level] = {'rgb_psnr': 0.0, 'rgb_ssim': 0.0, 'raw_psnr': 0.0, 'raw_ssim': 0.0, 'count': 0}

            # --- 核心：动态 Padding 确保模型结构不出错 ---
            _, _, H, W = input_raw.shape
            pad_h = (16 - H % 16) % 16
            pad_w = (16 - W % 16) % 16
            
            if pad_h > 0 or pad_w > 0:
                input_raw = F.pad(input_raw, (0, pad_w, 0, pad_h), mode='reflect')

            # --- 整图直接推理 ---
            start_time = time.time()
            long_raw, preds = model(input_raw, filename)
            infer_time = time.time() - start_time
            total_time += infer_time
            
            # --- 去除 Padding，裁切回原图尺寸 (处理双尺度) ---
            if pad_h > 0 or pad_w > 0:
                long_raw = long_raw[:, :, :H, :W]           # RAW 是 1 倍尺寸
                preds = preds[:, :, :H*2, :W*2]             # RGB 是 2 倍尺寸
                
            long_raw = torch.clamp(long_raw, 0, 1)
            preds = torch.clamp(preds, 0, 1)

            # === 计算指标 ===
            single_rgb_psnr = peak_signal_noise_ratio(preds, gt_rgb, data_range=1.0).item()
            single_rgb_ssim = structural_similarity_index_measure(preds, gt_rgb, data_range=1.0).item()
            
            single_raw_psnr = peak_signal_noise_ratio(long_raw, gt_raw, data_range=1.0).item()
            B, C, H_raw, W_raw = long_raw.shape
            single_raw_ssim = structural_similarity_index_measure(
                long_raw.view(B * C, 1, H_raw, W_raw), 
                gt_raw.view(B * C, 1, H_raw, W_raw), 
                data_range=1.0
            ).item()

            for key in [ev_level, 'Overall']:
                metrics[key]['rgb_psnr'] += single_rgb_psnr
                metrics[key]['rgb_ssim'] += single_rgb_ssim
                metrics[key]['raw_psnr'] += single_raw_psnr
                metrics[key]['raw_ssim'] += single_raw_ssim
                metrics[key]['count'] += 1
            
            # === 保存图片 ===
            save_name = f"{filename}_{iso_level}_{ev_level}.bmp"
            save_image(preds, os.path.join(save_denoised_dir, save_name))
            save_image(gt_rgb, os.path.join(save_clean_dir, save_name))
            
            log_str = (f"[{metrics['Overall']['count']}/{len(test_loader)}] {filename} ({ev_level}) | "
                       f"RGB PSNR: {single_rgb_psnr:.2f}, SSIM: {single_rgb_ssim:.4f} | "
                       f"RAW PSNR: {single_raw_psnr:.2f}, SSIM: {single_raw_ssim:.4f} | "
                       f"Time: {infer_time:.3f}s")
            pbar.set_postfix({'EV': ev_level, 'RGB_PSNR': f'{single_rgb_psnr:.2f}'})
            logging.info(log_str)
            
    # === 计算并打印最终平均结果 ===
    print("\n================ 测试统计结果 ================")
    logging.info("\n================ 测试统计结果 ================")
    
    for ev_key, ev_data in metrics.items():
        if ev_data['count'] == 0:
            continue
            
        avg_rgb_psnr = ev_data['rgb_psnr'] / ev_data['count']
        avg_rgb_ssim = ev_data['rgb_ssim'] / ev_data['count']
        avg_raw_psnr = ev_data['raw_psnr'] / ev_data['count']
        avg_raw_ssim = ev_data['raw_ssim'] / ev_data['count']
        
        prefix = f"【{ev_key}】 (共 {ev_data['count']} 张)" if ev_key != 'Overall' else f"【整体平均】 (共 {ev_data['count']} 张)"
        
        res_str = (f"{prefix}:\n"
                   f"  RGB: PSNR = {avg_rgb_psnr:.4f} dB, SSIM = {avg_rgb_ssim:.4f}\n"
                   f"  RAW: PSNR = {avg_raw_psnr:.4f} dB, SSIM = {avg_raw_ssim:.4f}")
        
        print(res_str)
        logging.info(res_str)
        print("-" * 40)
        logging.info("-" * 40)

    avg_time = total_time / metrics['Overall']['count']
    time_str = f"单张平均推理耗时: {avg_time:.3f} s"
    print(time_str)
    logging.info(time_str)
    print("========================================")
    print(f"详细日志和结果图片已保存至: {save_dir}")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = '0'
    torch.backends.cudnn.benchmark = False  
    torch.backends.cudnn.deterministic = True
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--data_dir', type=str, default='/mnt/data/zpc/data/LRD') 
    parser.add_argument('--processed_dir', type=str, default='/mnt/data/zpc/data/LRD/processed_test') 
    parser.add_argument('--test_list', type=str, default='LRD_test_list.txt') 
    parser.add_argument('--result_dir', type=str, default='/mnt/data/zpc/hbj_code/test_result_hbj/LRD/Long_Raw_GT') 
    parser.add_argument('--weights_path', type=str, default='/mnt/data/zpc/hbj_code/result_hbj/LRD/Long_Raw_GT/alpha_0.5_beta_0.5/best_raw_psnr_model/best_raw_psnr_model_38.1540_640.pth', help='预训练模型权重的绝对或相对路径') 
    
    args = parser.parse_args()
    
    test_model(args)