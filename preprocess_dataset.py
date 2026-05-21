import os
import numpy as np
import rawpy
from tqdm import tqdm

def pack_raw_LRD(raw):
    # 针对 LRD 的 RAW 打包方式 (Bayer -> RGGB 4通道)
    im = raw.raw_image_visible.astype(np.float32)
    white_point = 65535.0
    H, W = im.shape
    
    out = np.stack((im[0:H:2, 0:W:2],  # R
                    im[0:H:2, 1:W:2],  # G1
                    im[1:H:2, 0:W:2],  # G2
                    im[1:H:2, 1:W:2]), axis=0).astype(np.float32)
                    
    # 获取每个通道的黑电平并归一化
    black_level = np.array(raw.black_level_per_channel)[:, None, None].astype(np.float32)
    out = (out - black_level) / (white_point - black_level)
    out = np.clip(out, 0.0, 1.0)
    return out

def preprocess_dataset(data_dir, image_list_file, save_dir):
    list_path = os.path.join(data_dir, image_list_file)
    assert os.path.exists(list_path), f"List file {list_path} not found."

    # 创建保存目录
    os.makedirs(os.path.join(save_dir, 'input_raw'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'gt_raw'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'gt_rgb'), exist_ok=True)

    with open(list_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    print(f"Total images to process: {len(lines)}")
    
    for i, img_pair in enumerate(tqdm(lines)):
        parts = img_pair.split(' ')
        gt_path, input_path, iso_str, ev_str = parts[0], parts[1], parts[2], parts[3]

        ISO = int(''.join([x for x in iso_str if x.isdigit()]))
        gt_exposure = float(os.path.split(gt_path)[-1].split('_')[-1].replace('s.DNG', ''))
        input_exposure = float(os.path.split(input_path)[-1].split('_')[-1].replace('s.DNG', ''))
        ratio = (100 * gt_exposure) / (ISO * input_exposure)

        # 1. 读取并处理 Noisy 图像
        with rawpy.imread(os.path.join(data_dir, input_path)) as raw_noisy:
            input_raw = pack_raw_LRD(raw_noisy)
            input_raw = input_raw * np.float32(ratio)  # 预先乘好 ratio
            input_raw = np.clip(input_raw, 0.0, 1.0)

        # 2. 读取并处理 Clean 图像
        with rawpy.imread(os.path.join(data_dir, gt_path)) as raw_clean:
            gt_raw = pack_raw_LRD(raw_clean)
            
            gt_rgb = raw_clean.postprocess(use_camera_wb=True, half_size=False, no_auto_bright=True, output_bps=16)
            gt_rgb = gt_rgb.transpose(2, 0, 1)
            gt_rgb = np.float32(gt_rgb) / 65535.0

        # 3. 保存为 .npy 格式 (以索引命名，方便读取)
        # 使用 float32 保存，确保精度不变
        np.save(os.path.join(save_dir, 'input_raw', f'{i}.npy'), input_raw)
        np.save(os.path.join(save_dir, 'gt_raw', f'{i}.npy'), gt_raw)
        np.save(os.path.join(save_dir, 'gt_rgb', f'{i}.npy'), gt_rgb)

if __name__ == "__main__":
    # 配置你的路径
    DATA_DIR = '/mnt/data/zpc/data/LRD'
    TRAIN_LIST = 'LRD_test_list.txt'
    SAVE_DIR = '/mnt/data/zpc/data/LRD/processed_test'  # 新的存放预处理数据的路径
    
    preprocess_dataset(DATA_DIR, TRAIN_LIST, SAVE_DIR)