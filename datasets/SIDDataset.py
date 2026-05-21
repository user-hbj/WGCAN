import numpy as np
import os
import rawpy
import torch
from torch.utils import data

import sys
# sys.path.append('/root/autodl-tmp/RetinexRawMamba')
# from utils.registry import DATASET_REGISTRY

# @DATASET_REGISTRY.register()
class SIDSonyDataset(data.Dataset):
    def __init__(self, data_dir, image_list_file, patch_size=None, split='train', transpose=False,
                h_flip=False, v_flip=False, ratio=True, **kwargs):
        assert os.path.exists(data_dir), "data_dir: {} not found.".format(data_dir)
        self.data_dir = data_dir
        image_list_file = os.path.join(data_dir, image_list_file)
        assert os.path.exists(image_list_file), "image_list_file: {} not found.".format(image_list_file)
        self.image_list_file = image_list_file
        self.patch_size = patch_size
        self.split = split
        self.transpose = transpose
        self.h_flip = h_flip
        self.v_flip = v_flip
        self.ratio = ratio
        self.black_level = 512
        self.white_level = 16383
        
        self.img_info = []
        with open(self.image_list_file, 'r') as f:
            for i, img_pair in enumerate(f):
                img_pair = img_pair.strip()  # ./Sony/short/10003_00_0.04s.ARW ./Sony/long/10003_00_10s.ARW
                input_path, gt_path, iso, focus = img_pair.split(' ')
                input_exposure = float(os.path.split(input_path)[-1][9:-5]) # 0.04
                gt_exposure = float(os.path.split(gt_path)[-1][9:-5]) # 10
                ratio = min(gt_exposure/input_exposure, 300)
                input_exposure = float(os.path.split(input_path)[-1][9:-5]) # 0.04
                gt_exposure = float(os.path.split(gt_path)[-1][9:-5]) # 10
                ratio = min(gt_exposure/input_exposure, 300)
                self.img_info.append({
                    'input_path': input_path,
                    'gt_path': gt_path,
                    'input_exposure': input_exposure,
                    'gt_exposure': gt_exposure,
                    'ratio': np.float32(ratio),
                    'iso': float(iso[3::]),
                    'focus': focus,
                })
        print("processing: {} images for {}".format(len(self.img_info), self.split))

    def __len__(self):
        return len(self.img_info)

    def __getitem__(self, index):
        info = self.img_info[index]
        input_path = info['input_path']#./Sony/short/10003_00_0.04s.ARW 
        input_raw = rawpy.imread(os.path.join(self.data_dir, input_path))
        input_raw = self.pack_raw(input_raw)#(4,2848/2,4256/2) numpy

        gt_path = info['gt_path']
        gt_raw = rawpy.imread(os.path.join(self.data_dir, gt_path))
        gt_rgb = gt_raw.postprocess(use_camera_wb=True, half_size=False, no_auto_bright=True, output_bps=16)
        gt_rgb = gt_rgb.transpose(2, 0, 1)#未归一 (3,2848,4256) numpy
        gt_raw = self.pack_raw(gt_raw)#(4,2848/2,4256/2) numpy

        input_raw = (np.float32(input_raw) - self.black_level) / np.float32(self.white_level - self.black_level)
        gt_raw = (np.float32(gt_raw) - self.black_level) / np.float32(self.white_level - self.black_level)
        gt_rgb = np.float32(gt_rgb) / np.float32(65535)
        if self.ratio:
            input_raw = input_raw * info['ratio']
        input_raw = np.maximum(np.minimum(input_raw, 1.0), 0.0)
        gt_raw = np.maximum(np.minimum(gt_raw, 1.0), 0.0)

        if self.split == 'train':
            if self.h_flip and np.random.randint(0,2) == 1:  # random horizontal flip
                input_raw = np.flip(input_raw, axis=2)
                gt_raw = np.flip(gt_raw, axis=2)
                gt_rgb = np.flip(gt_rgb, axis=2)
            if self.v_flip and np.random.randint(0,2) == 1:  # random vertical flip
                input_raw = np.flip(input_raw, axis=1)
                gt_raw = np.flip(gt_raw, axis=1)
                gt_rgb = np.flip(gt_rgb, axis=1)
            if self.transpose and np.random.randint(0,2) == 1:  # random transpose
                input_raw = np.transpose(input_raw, (0, 2, 1))
                gt_raw = np.transpose(gt_raw, (0, 2, 1)) 
                gt_rgb = np.transpose(gt_rgb, (0, 2, 1)) 
            if self.patch_size:
                input_patch, gt_raw_patch, gt_rgb_patch = self.crop_random_patch(input_raw, gt_raw, gt_rgb, self.patch_size)
                input_raw = input_patch.copy()
                gt_raw = gt_raw_patch.copy()
                gt_rgb = gt_rgb_patch.copy()
        
        input_raw = np.ascontiguousarray(input_raw)
        gt_raw = np.ascontiguousarray(gt_raw)
        gt_rgb = np.ascontiguousarray(gt_rgb)

        input_raw = torch.from_numpy(input_raw).float()
        gt_raw = torch.from_numpy(gt_raw).float()
        gt_rgb = torch.from_numpy(gt_rgb).float()

        return {
            'input_raw': input_raw,
            'gt_raw': gt_raw,
            'gt_rgb': gt_rgb,
            'input_path': input_path,
            'gt_path': gt_path,
            'input_exposure': info['input_exposure'],
            'gt_exposure': info['gt_exposure'],
            'ratio': info['ratio'],
            'index':index
        }

    def pack_raw(self, raw):
        # pack Bayer image to 4 channels (RGBG)
        im = raw.raw_image_visible.astype(np.uint16)
        H, W = im.shape
        im = np.expand_dims(im, axis=0)
        out = np.concatenate((im[:, 0:H:2, 0:W:2],
                            im[:, 0:H:2, 1:W:2],
                            im[:, 1:H:2, 1:W:2],
                            im[:, 1:H:2, 0:W:2]), axis=0)
        return out

    def crop_random_patch(self, input_raw, gt_raw, gt_rgb, patch_size):
        '''
        input_raw, gt_raw: numpy with shape (4,H/2,W/2)
        gt_rgb: numpy with shape (3,H,W)
        '''
        _, H, W = input_raw.shape
        yy, xx = np.random.randint(0, H - patch_size),  np.random.randint(0, W - patch_size)
        input_raw = input_raw[:, yy:yy + patch_size, xx:xx + patch_size]
        gt_raw = gt_raw[:, yy:yy + patch_size, xx:xx + patch_size]
        gt_rgb = gt_rgb[:, yy*2:(yy + patch_size)*2 , xx*2:(xx + patch_size)*2]
        return input_raw, gt_raw, gt_rgb


# @DATASET_REGISTRY.register()
class SIDFujiDataset(data.Dataset):
    def __init__(self, data_dir, image_list_file, patch_size=None, split='train', transpose=False,
                h_flip=False, v_flip=False, ratio=True, **kwargs):
        assert os.path.exists(data_dir), "data_dir: {} not found.".format(data_dir)
        self.data_dir = data_dir
        image_list_file = os.path.join(data_dir, image_list_file)
        assert os.path.exists(image_list_file), "image_list_file: {} not found.".format(image_list_file)
        self.image_list_file = image_list_file
        self.patch_size = patch_size
        self.split = split
        self.transpose = transpose
        self.h_flip = h_flip
        self.v_flip = v_flip
        self.ratio = ratio
        self.black_level = 1024
        self.white_level = 16383

        self.img_info = []
        with open(self.image_list_file, 'r') as f:
            for i, img_pair in enumerate(f):
                img_pair = img_pair.strip()  # ./Sony/short/10003_00_0.04s.ARW ./Sony/long/10003_00_10s.ARW ISO200 F9
                input_path, gt_path, iso, focus = img_pair.split(' ')
                input_exposure = float(os.path.split(input_path)[-1][9:-5]) # 0.04
                gt_exposure = float(os.path.split(gt_path)[-1][9:-5]) # 10
                ratio = min(gt_exposure/input_exposure, 300)
                self.img_info.append({
                    'input_path': input_path,
                    'gt_path': gt_path,
                    'input_exposure': input_exposure,
                    'gt_exposure': gt_exposure,
                    'ratio': np.float32(ratio),
                    'iso': float(iso[3::]),
                    'focus': focus,
                })
        print("processing: {} images for {}".format(len(self.img_info), self.split))

    def __len__(self):
        return len(self.img_info)

    def __getitem__(self, index):
        info = self.img_info[index]
        input_path = info['input_path']#./Sony/short/10003_00_0.04s.ARW 
        input_raw = rawpy.imread(os.path.join(self.data_dir, input_path))
        input_raw = self.pack_raw(input_raw)#(4,2848/2,4256/2) numpy

        gt_path = info['gt_path']
        gt_raw = rawpy.imread(os.path.join(self.data_dir, gt_path))
        gt_rgb = gt_raw.postprocess(use_camera_wb=True, half_size=False, no_auto_bright=True, output_bps=16)
        gt_rgb = gt_rgb.transpose(2, 0, 1)#未归一 (3,2848,4256) numpy
        gt_raw = self.pack_raw(gt_raw)#(4,2848/2,4256/2) numpy
        
        packed_H, packed_W = gt_raw.shape[1:]
        #to ensure the shape of the output of the model is same as gt_rgb
        gt_rgb = gt_rgb[:, :3*packed_H, :3*packed_W]

        input_raw = (np.float32(input_raw) - self.black_level) / np.float32(self.white_level - self.black_level)
        gt_raw = (np.float32(gt_raw) - self.black_level) / np.float32(self.white_level - self.black_level)
        gt_rgb = np.float32(gt_rgb) / np.float32(65535)
        
        if self.ratio:
            input_raw = input_raw * info['ratio']
        input_raw = np.maximum(np.minimum(input_raw, 1.0), 0.0)
        gt_raw = np.maximum(np.minimum(gt_raw, 1.0), 0.0)

        if self.split == 'train':
            if self.h_flip and np.random.randint(0,2) == 1:  # random horizontal flip
                input_raw = np.flip(input_raw, axis=2)
                gt_raw = np.flip(gt_raw, axis=2)
                gt_rgb = np.flip(gt_rgb, axis=2)
            if self.v_flip and np.random.randint(0,2) == 1:  # random vertical flip
                input_raw = np.flip(input_raw, axis=1)
                gt_raw = np.flip(gt_raw, axis=1)
                gt_rgb = np.flip(gt_rgb, axis=1)
            if self.transpose and np.random.randint(0,2) == 1:  # random transpose
                input_raw = np.transpose(input_raw, (0, 2, 1))
                gt_raw = np.transpose(gt_raw, (0, 2, 1)) 
                gt_rgb = np.transpose(gt_rgb, (0, 2, 1)) 
            if self.patch_size:
                input_patch, gt_raw_patch, gt_rgb_patch = self.crop_random_patch(input_raw, gt_raw, gt_rgb, self.patch_size)
                input_raw = input_patch.copy()
                gt_raw = gt_raw_patch.copy()
                gt_rgb = gt_rgb_patch.copy()
        
        input_raw = np.ascontiguousarray(input_raw)
        gt_raw = np.ascontiguousarray(gt_raw)
        gt_rgb = np.ascontiguousarray(gt_rgb)

        input_raw = torch.from_numpy(input_raw).float()
        gt_raw = torch.from_numpy(gt_raw).float()
        gt_rgb = torch.from_numpy(gt_rgb).float()

        return {
            'input_raw': input_raw,
            'gt_raw': gt_raw,
            'gt_rgb': gt_rgb,
            'input_path': input_path,
            'gt_path': gt_path,
            'input_exposure': info['input_exposure'],
            'gt_exposure': info['gt_exposure'],
            'ratio': info['ratio']
        }
    
    def pack_raw(self, raw):
        # pack XTrans image to 9 channels ()
        im = raw.raw_image_visible.astype(np.uint16)

        H, W = im.shape
        h1 = 0
        h2 = H // 6 * 6
        w1 = 0
        w2 = W // 6 * 6
        out = np.zeros((9, h2 // 3, w2 // 3), dtype=np.uint16)
        
        # 0 R
        out[0, 0::2, 0::2] = im[h1:h2:6, w1:w2:6]
        out[0, 0::2, 1::2] = im[h1:h2:6, w1+4:w2:6]
        out[0, 1::2, 0::2] = im[h1+3:h2:6, w1+1:w2:6]
        out[0, 1::2, 1::2] = im[h1+3:h2:6, w1+3:w2:6]

        # 1 G
        out[1, 0::2, 0::2] = im[h1:h2:6, w1+2:w2:6]
        out[1, 0::2, 1::2] = im[h1:h2:6, w1+5:w2:6]
        out[1, 1::2, 0::2] = im[h1+3:h2:6, w1+2:w2:6]
        out[1, 1::2, 1::2] = im[h1+3:h2:6, w1+5:w2:6]

        # 1 B
        out[2, 0::2, 0::2] = im[h1:h2:6, w1+1:w2:6]
        out[2, 0::2, 1::2] = im[h1:h2:6, w1+3:w2:6]
        out[2, 1::2, 0::2] = im[h1+3:h2:6, w1:w2:6]
        out[2, 1::2, 1::2] = im[h1+3:h2:6, w1+4:w2:6]

        # 4 R
        out[3, 0::2, 0::2] = im[h1+1:h2:6, w1+2:w2:6]
        out[3, 0::2, 1::2] = im[h1+2:h2:6, w1+5:w2:6]
        out[3, 1::2, 0::2] = im[h1+5:h2:6, w1+2:w2:6]
        out[3, 1::2, 1::2] = im[h1+4:h2:6, w1+5:w2:6]

        # 5 B
        out[4, 0::2, 0::2] = im[h1+2:h2:6, w1+2:w2:6]
        out[4, 0::2, 1::2] = im[h1+1:h2:6, w1+5:w2:6]
        out[4, 1::2, 0::2] = im[h1+4:h2:6, w1+2:w2:6]
        out[4, 1::2, 1::2] = im[h1+5:h2:6, w1+5:w2:6]

        out[5, :, :] = im[h1+1:h2:3, w1:w2:3]
        out[6, :, :] = im[h1+1:h2:3, w1+1:w2:3]
        out[7, :, :] = im[h1+2:h2:3, w1:w2:3]
        out[8, :, :] = im[h1+2:h2:3, w1+1:w2:3]
        return out

    def crop_random_patch(self, input_raw, gt_raw, gt_rgb, patch_size):
        '''
        input_raw, gt_raw: numpy with shape (9,1344,2010)
        gt_rgb: numpy with shape (3,4032,6030)
        '''
        _, H, W = input_raw.shape
        yy, xx = np.random.randint(0, H - patch_size),  np.random.randint(0, W - patch_size)
        input_raw = input_raw[:, yy:yy + patch_size, xx:xx + patch_size]
        gt_raw = gt_raw[:, yy:yy + patch_size, xx:xx + patch_size]
        gt_rgb = gt_rgb[:, yy*3:(yy + patch_size)*3 , xx*3:(xx + patch_size)*3]

        return input_raw, gt_raw, gt_rgb


import os
import torch
import numpy as np
import torch.utils.data as data
from tqdm import tqdm
import concurrent.futures # <--- 新增导入多线程库
class SIDLRDDataset(data.Dataset):
    def __init__(self, data_dir, image_list_file, processed_dir=None, patch_size=None, split='train', transpose=True,
                h_flip=True, v_flip=True, ratio=True, **kwargs):
        
        self.processed_dir = processed_dir 
        assert os.path.exists(self.processed_dir), f"processed_dir: {self.processed_dir} not found."
        
        list_path = os.path.join(data_dir, image_list_file)
        self.patch_size = patch_size
        self.split = split
        self.transpose = transpose
        self.h_flip = h_flip
        self.v_flip = v_flip
        
        self.img_info = []

        # 1. 先读取 txt 文件获取所有有效行
        with open(list_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
            
        # ====== 提前分配好固定长度的内存列表（防止乱序） ======
        num_images = len(lines)
        self.all_input_raw = [None] * num_images
        self.all_gt_raw = [None] * num_images
        self.all_gt_rgb = [None] * num_images
        
        print(f"[{self.split}] 开启多线程加速，准备将 {num_images} 组数据轰进 504G 内存...")
        
        # 2. 提前解析好所有的 img_info
        for i, img_pair in enumerate(lines):
            parts = img_pair.split()
            self.img_info.append({
                'input_path': parts[1],
                'gt_path': parts[0],
                'index': i
            })

        # 3. 定义一个单任务读取函数
        def load_single_item(index):
            in_raw = np.load(os.path.join(self.processed_dir, 'input_raw', f'{index}.npy'))
            gt_r = np.load(os.path.join(self.processed_dir, 'gt_raw', f'{index}.npy'))
            gt_rgb = np.load(os.path.join(self.processed_dir, 'gt_rgb', f'{index}.npy'))
            return index, in_raw, gt_r, gt_rgb

        # 4. 开启多线程并发读取 (max_workers 根据你的 CPU 和 SSD 性能可调，推荐 8-16)
        max_threads = 1 
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as executor:
            # 提交所有任务
            futures = [executor.submit(load_single_item, i) for i in range(num_images)]
            
            # 配合 tqdm 显示进度条
            for future in tqdm(concurrent.futures.as_completed(futures), total=num_images, desc=f"Loading {self.split}"):
                # 获取返回值，并根据 index 放入对应的位置（保证顺序不乱）
                idx, in_raw, gt_r, gt_rgb = future.result()
                self.all_input_raw[idx] = in_raw
                self.all_gt_raw[idx] = gt_r
                self.all_gt_rgb[idx] = gt_rgb
            
        print(f"[{self.split}] 内存加载完毕，准备起飞！")

    def __len__(self):
        return len(self.img_info)

    def __getitem__(self, index):
        info = self.img_info[index]
        
        # 1. 直接从内存列表中获取数据
        input_raw = self.all_input_raw[index].copy()
        gt_raw = self.all_gt_raw[index].copy()
        gt_rgb = self.all_gt_rgb[index].copy()
        
        # 2. 数据增强处理
        if self.split == 'train':
            if self.h_flip and np.random.randint(0,2) == 1:
                input_raw = np.flip(input_raw, axis=2)
                gt_raw = np.flip(gt_raw, axis=2)
                gt_rgb = np.flip(gt_rgb, axis=2)
            if self.v_flip and np.random.randint(0,2) == 1:
                input_raw = np.flip(input_raw, axis=1)
                gt_raw = np.flip(gt_raw, axis=1)
                gt_rgb = np.flip(gt_rgb, axis=1)
            if self.transpose and np.random.randint(0,2) == 1:
                input_raw = np.transpose(input_raw, (0, 2, 1))
                gt_raw = np.transpose(gt_raw, (0, 2, 1)) 
                gt_rgb = np.transpose(gt_rgb, (0, 2, 1)) 
            if self.patch_size:
                input_patch, gt_raw_patch, gt_rgb_patch = self.crop_random_patch(input_raw, gt_raw, gt_rgb, self.patch_size)
                # 裁剪本身就会生成新的拷贝，为了稳妥起见再 copy 一次
                input_raw = input_patch.copy()
                gt_raw = gt_raw_patch.copy()
                gt_rgb = gt_rgb_patch.copy()
        
        # 3. 转换为张量
        input_raw = torch.from_numpy(np.ascontiguousarray(input_raw)).float()
        gt_raw = torch.from_numpy(np.ascontiguousarray(gt_raw)).float()
        gt_rgb = torch.from_numpy(np.ascontiguousarray(gt_rgb)).float()

        return {
            'input_raw': input_raw,
            'gt_raw': gt_raw,
            'gt_rgb': gt_rgb,
            'input_path': info['input_path'],
            'gt_path': info['gt_path'],
            'index': info['index']
        }

    def crop_random_patch(self, input_raw, gt_raw, gt_rgb, patch_size):
        _, H, W = input_raw.shape
        yy, xx = np.random.randint(0, H - patch_size),  np.random.randint(0, W - patch_size)
        input_raw = input_raw[:, yy:yy + patch_size, xx:xx + patch_size]
        gt_raw = gt_raw[:, yy:yy + patch_size, xx:xx + patch_size]
        gt_rgb = gt_rgb[:, yy*2:(yy + patch_size)*2 , xx*2:(xx + patch_size)*2]
        return input_raw, gt_raw, gt_rgb

# class SIDLRDDataset(data.Dataset):
#     def __init__(self, data_dir, image_list_file, processed_dir=None, patch_size=None, split='train', transpose=True,
#                 h_flip=True, v_flip=True, ratio=True, **kwargs):
        
#         # processed_dir 指向你上面脚本中保存的 SAVE_DIR
#         self.processed_dir = processed_dir 
#         assert os.path.exists(self.processed_dir), f"processed_dir: {self.processed_dir} not found."
        
#         image_list_file = os.path.join(data_dir, image_list_file)
#         self.patch_size = patch_size
#         self.split = split
#         self.transpose = transpose
#         self.h_flip = h_flip
#         self.v_flip = v_flip
        
#         self.img_info = []

# # ====== 新增：在初始化时把所有数据预先加载到内存列表 ======
#         self.all_input_raw = []
#         self.all_gt_raw = []
#         self.all_gt_rgb = []
        
#         print("正在将所有数据加载到内存中，这可能需要几分钟并消耗大量 RAM...")
#         for i in tqdm(range(len(lines))): # 假设你有获取总长度的逻辑
#             # 去掉 mmap_mode，真金白银地全部读进内存
#             self.all_input_raw.append(np.load(os.path.join(self.processed_dir, 'input_raw', f'{i}.npy')))
#             self.all_gt_raw.append(np.load(os.path.join(self.processed_dir, 'gt_raw', f'{i}.npy')))
#             self.all_gt_rgb.append(np.load(os.path.join(self.processed_dir, 'gt_rgb', f'{i}.npy')))
#         print("内存加载完毕，起飞！")



#         with open(image_list_file, 'r') as f:
#             for i, img_pair in enumerate(f):
#                 img_pair = img_pair.strip()
#                 if not img_pair:
#                     continue
#                 parts = img_pair.split(' ')
#                 gt_path, input_path = parts[0], parts[1]
                
#                 # 由于数据已经预处理好了(ratio也在预处理时乘过了)，
#                 # 这里只需要保存路径以便查找对应的 .npy 文件
#                 self.img_info.append({
#                     'input_path': input_path,
#                     'gt_path': gt_path,
#                     'index': i
#                 })
                
#         print("processing: {} precomputed images for LRD {}".format(len(self.img_info), self.split))

#     def __len__(self):
#         return len(self.img_info)

#     def __getitem__(self, index):
#         info = self.img_info[index]
        
#         # 1. 直接加载处理好的 numpy 数组 (速度极快)
#         # 注意路径结构要与预处理脚本的 SAVE_DIR 保持一致
#         input_raw = np.load(os.path.join(self.processed_dir, 'input_raw', f'{index}.npy'), mmap_mode='r')
#         gt_raw = np.load(os.path.join(self.processed_dir, 'gt_raw', f'{index}.npy'), mmap_mode='r')
#         gt_rgb = np.load(os.path.join(self.processed_dir, 'gt_rgb', f'{index}.npy'), mmap_mode='r')
        
#         # 2. 数据增强处理
#         if self.split == 'train':
#             if self.h_flip and np.random.randint(0,2) == 1:
#                 input_raw = np.flip(input_raw, axis=2)
#                 gt_raw = np.flip(gt_raw, axis=2)
#                 gt_rgb = np.flip(gt_rgb, axis=2)
#             if self.v_flip and np.random.randint(0,2) == 1:
#                 input_raw = np.flip(input_raw, axis=1)
#                 gt_raw = np.flip(gt_raw, axis=1)
#                 gt_rgb = np.flip(gt_rgb, axis=1)
#             if self.transpose and np.random.randint(0,2) == 1:
#                 input_raw = np.transpose(input_raw, (0, 2, 1))
#                 gt_raw = np.transpose(gt_raw, (0, 2, 1)) 
#                 gt_rgb = np.transpose(gt_rgb, (0, 2, 1)) 
#             if self.patch_size:
#                 input_patch, gt_raw_patch, gt_rgb_patch = self.crop_random_patch(input_raw, gt_raw, gt_rgb, self.patch_size)
#                 input_raw = input_patch.copy()
#                 gt_raw = gt_raw_patch.copy()
#                 gt_rgb = gt_rgb_patch.copy()
        
#         # 3. 转换为张量
#         input_raw = torch.from_numpy(np.ascontiguousarray(input_raw)).float()
#         gt_raw = torch.from_numpy(np.ascontiguousarray(gt_raw)).float()
#         gt_rgb = torch.from_numpy(np.ascontiguousarray(gt_rgb)).float()

#         return {
#             'input_raw': input_raw,
#             'gt_raw': gt_raw,
#             'gt_rgb': gt_rgb,
#             'input_path': info['input_path'],
#             'gt_path': info['gt_path'],
#             'index': info['index']
#         }

#     def crop_random_patch(self, input_raw, gt_raw, gt_rgb, patch_size):
#         _, H, W = input_raw.shape
#         yy, xx = np.random.randint(0, H - patch_size),  np.random.randint(0, W - patch_size)
#         input_raw = input_raw[:, yy:yy + patch_size, xx:xx + patch_size]
#         gt_raw = gt_raw[:, yy:yy + patch_size, xx:xx + patch_size]
#         gt_rgb = gt_rgb[:, yy*2:(yy + patch_size)*2 , xx*2:(xx + patch_size)*2]
#         return input_raw, gt_raw, gt_rgb
    
    
if __name__=='__main__':
    seed = 3407
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    dataset = SIDSonyDataset(data_dir='/raid/hbj/datas/SID/Sony',image_list_file='Sony_test_list.txt',
                             split='test',patch_size=512)
    # dataset = SIDFujiDataset(data_dir='/root/autodl-tmp/datasets/SID/Fuji',image_list_file='Fuji_train_list.txt',
    #                        split='train',patch_size=512)
    print(len(dataset))
    data = dataset[7]
    print(data)
    input_raw, gt_raw, gt_rgb ,index = data['input_raw'], data['gt_raw'], data['gt_rgb'],data['index']
    
    print(input_raw.shape, gt_raw.shape, gt_rgb.shape)
    print(input_raw.min(),input_raw.max())
    print(gt_raw.min(),gt_raw.max())
    print(gt_rgb.min(),gt_rgb.max())
    print(index)

