import argparse
import os
import time
import torch
from torch import optim
import torch.nn.functional as F
from datasets.dataset import *
import logging
# 注意：更新为 torchmetrics.image 避免由于库更新产生的 warning
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from utils.util import *
from models.WCGAN_Two import *
from Losses.wavelet_loss import CombinedLoss
from datasets.SIDDataset import *
from tqdm import tqdm  

# ==========================================
# 专门为验证/测试精简的数据集类
# ==========================================
class SIDLRDValDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, image_list_file, processed_dir):
        self.processed_dir = processed_dir 
        assert os.path.exists(self.processed_dir), f"val processed_dir: {self.processed_dir} 不存在。"
        
        list_path = os.path.join(data_dir, image_list_file)
        self.img_info = []
        
        # ====== 内存列表初始化 ======
        self.all_input_raw = []
        self.all_gt_raw = []
        self.all_gt_rgb = []
        
        # 1. 读取 txt 文件获取所有有效行
        with open(list_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
            
        print(f"[Validation] 正在将 {len(lines)} 组验证数据一次性加载到内存中...")
        
        # 2. 遍历加载所有数据到内存
        for i, img_pair in enumerate(tqdm(lines)):
            parts = img_pair.split()
            
            # 保存索引和文件名信息
            self.img_info.append({
                'index': i,
                'filename': os.path.basename(parts[1]).replace('.DNG', '')
            })
            
            # 直接加载进内存
            self.all_input_raw.append(np.load(os.path.join(self.processed_dir, 'input_raw', f'{i}.npy')))
            self.all_gt_raw.append(np.load(os.path.join(self.processed_dir, 'gt_raw', f'{i}.npy')))
            self.all_gt_rgb.append(np.load(os.path.join(self.processed_dir, 'gt_rgb', f'{i}.npy')))
            
        print(f"[Validation] 验证集内存加载完毕！")

    def __len__(self):
        return len(self.img_info)

    def __getitem__(self, index):
        info = self.img_info[index]
        
        # 从内存列表中获取数据
        # 验证集虽然通常不做数据增强，但加上 .copy() 防止底层的张量操作意外污染原始内存数据，是个好习惯
        input_raw = self.all_input_raw[index].copy()
        gt_raw = self.all_gt_raw[index].copy()
        gt_rgb = self.all_gt_rgb[index].copy()
        
        # 转换为张量
        input_raw = torch.from_numpy(np.ascontiguousarray(input_raw)).float()
        gt_raw = torch.from_numpy(np.ascontiguousarray(gt_raw)).float()
        gt_rgb = torch.from_numpy(np.ascontiguousarray(gt_rgb)).float()

        return {
            'input_raw': input_raw,
            'gt_raw': gt_raw,
            'gt_rgb': gt_rgb,
            'filename': info['filename']
        }


def train_and_evaluate(args, alpha, beta):
    # 创建权重组合子文件夹
    weight_dir = os.path.join(args.result_dir, f'alpha_{alpha}_beta_{beta}')
    os.makedirs(weight_dir, exist_ok=True)
    
    save_bestmodel = os.path.join(weight_dir, 'best_loss_model')
    save_lastmodel = os.path.join(weight_dir, 'last_model')
    save_best_psnr_model = os.path.join(weight_dir, 'best_psnr_model')
    save_best_ssim_model = os.path.join(weight_dir, 'best_ssim_model')
    save_best_raw_psnr_model = os.path.join(weight_dir, 'best_raw_psnr_model')
    save_best_raw_ssim_model = os.path.join(weight_dir, 'best_raw_ssim_model')
    
    for p in [save_bestmodel, save_lastmodel, save_best_psnr_model, save_best_ssim_model, save_best_raw_psnr_model, save_best_raw_ssim_model]:
        os.makedirs(p, exist_ok=True)

    # last_info_list = process_files(save_lastmodel)[0]

    logs_folder = os.path.join(weight_dir, 'logs') 
    os.makedirs(logs_folder, exist_ok=True)
    
    logging.basicConfig(filename=os.path.join(logs_folder, 'train.log'), level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')

    # --- 数据集加载 ---
    trainset = SIDLRDDataset(data_dir=args.data_dir, 
                             image_list_file=args.train_list,  
                             processed_dir=args.processed_dir, 
                             split='train', patch_size=args.ps,
                             h_flip=True, v_flip=True, transpose=True) 
    print(f"训练集大小: {len(trainset)}")
    
    train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=2, pin_memory=True, drop_last=True)

    # --- 新增：验证集加载 (batch_size=1, 用于全分辨率) ---
    valset = SIDLRDValDataset(data_dir=args.data_dir, 
                              image_list_file=args.val_list,  
                              processed_dir=args.val_processed_dir)
    val_loader = DataLoader(valset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MGCC().to(device)
    criterion_wave = CombinedLoss().cuda()
    criterion = torch.nn.L1Loss().cuda()
   
    if args.resume:   
        last_info_list = process_files(save_lastmodel)[0] 
        model_name = last_info_list['文件名']
        model_epoch = int(last_info_list['epoch'])  
        model_path = os.path.join(save_lastmodel, model_name)    
        model.load_state_dict(torch.load(model_path))
        model = model.to(device)  
        lastepoch = model_epoch + 1
        print(f"从{lastepoch}轮继续训练")
        
        # 恢复最佳验证指标记录
        min_val_loss = float(process_files(save_bestmodel)[0]['Loss']) if len(process_files(save_bestmodel))>0 else float('inf')
        max_val_psnr = float(process_files(save_best_psnr_model)[0]['Loss']) if len(process_files(save_best_psnr_model))>0 else 0
        max_val_ssim = float(process_files(save_best_ssim_model)[0]['Loss']) if len(process_files(save_best_ssim_model))>0 else 0
        
        # RAW 指标初始化
        max_val_raw_psnr = 0
        max_val_raw_ssim = 0
    else:
        lastepoch = 1
        min_val_loss = float('inf')
        max_val_psnr = 0
        max_val_ssim = 0
        max_val_raw_psnr = 0
        max_val_raw_ssim = 0
        
    print(f"lastepoch为 {lastepoch}")
    log_dir = os.path.join(weight_dir, 'logs_tensorboard')
    writer = SummaryWriter(log_dir)

    G_opt = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(G_opt, step_size=200, gamma=0.5)

    for epoch in range(lastepoch, args.num_epoch):
            # =======================
            #       Training
            # =======================
            model.train()
            etime = time.time()
            
            eloss, epsnr, essim, eraw_psnr, eraw_ssim = 0, 0, 0, 0, 0
            count = 0
            
            pbar = tqdm(train_loader, desc=f"Train Epoch [{epoch}/{args.num_epoch-1}]", leave=False)
            for data in pbar:
                input_raw = data['input_raw'].cuda(non_blocking=True)
                gt_rgb = data['gt_rgb'].cuda(non_blocking=True)
                gt_raw = data['gt_raw'].cuda(non_blocking=True)
                # input_path = data['input_path'].cuda(non_blocking=True)
                
                long_raw, preds = model(input_raw)
                count += 1
                
                long_raw = torch.clamp(long_raw , 0, 1)
                preds = torch.clamp(preds , 0, 1)
                
                loss_wave = criterion_wave(preds, gt_rgb)
                loss_1 = criterion(long_raw, gt_raw)
                loss_2 = criterion(preds, gt_rgb)
                
                loss = 0.7 * loss_1 + 0.2 * loss_2 + 0.1 * loss_wave
                
                G_opt.zero_grad()
                loss.backward()
                G_opt.step()
                
                eloss += loss.item()   
                pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
                
                epsnr += peak_signal_noise_ratio(preds, gt_rgb, data_range=1.0).item()
                essim += structural_similarity_index_measure(preds, gt_rgb, data_range=1.0).item()
                
                eraw_psnr += peak_signal_noise_ratio(long_raw, gt_raw, data_range=1.0).item()
                B, C, H, W = long_raw.shape
                eraw_ssim += structural_similarity_index_measure(
                    long_raw.view(B * C, 1, H, W), gt_raw.view(B * C, 1, H, W), data_range=1.0
                ).item()
                
            pbar.close() 
            scheduler.step()
        
            train_loss = eloss / count
            train_psnr = epsnr / count
            train_ssim = essim / count
            train_raw_psnr = eraw_psnr / count  
            train_raw_ssim = eraw_ssim / count  

            writer.add_scalar('Train/Loss', train_loss, epoch)
            writer.add_scalar('Train/RGB_PSNR', train_psnr, epoch)
            writer.add_scalar('Train/RGB_SSIM', train_ssim, epoch)
            writer.add_scalar('Train/RAW_PSNR', train_raw_psnr, epoch) 
            writer.add_scalar('Train/RAW_SSIM', train_raw_ssim, epoch) 

            # --- 每天/每轮必做的记录：打印并保存训练日志 ---
            print(f"\nEpoch = {epoch} | Time = {time.time() - etime:.2f}s")
            print(f"  [Train] Loss = {train_loss:.4f} | RGB(P:{train_psnr:.2f}, S:{train_ssim:.4f}) | RAW(P:{train_raw_psnr:.2f}, S:{train_raw_ssim:.4f})")
            logging.info(f"Epoch {epoch} - [Train] Loss: {train_loss:.4f} | RGB(P:{train_psnr:.2f}, S:{train_ssim:.4f}) | RAW(P:{train_raw_psnr:.2f}, S:{train_raw_ssim:.4f})")


            # =======================
            #      Validation
            # =======================
            # 每 10 个 epoch 验证一次
            if epoch % 10 == 0:
                model.eval()
                val_loss_total, val_psnr_total, val_ssim_total = 0, 0, 0
                val_raw_psnr_total, val_raw_ssim_total = 0, 0
                val_count = 0

                with torch.no_grad():
                    vbar = tqdm(val_loader, desc=f"Val Epoch [{epoch}/{args.num_epoch-1}]", leave=False)
                    for data in vbar:
                        input_raw = data['input_raw'].cuda(non_blocking=True)
                        gt_rgb = data['gt_rgb'].cuda(non_blocking=True)
                        gt_raw = data['gt_raw'].cuda(non_blocking=True)
                        # input_path = data['input_path'].cuda(non_blocking=True)

                        # --- 动态 Padding (支持任意分辨率全图) ---
                        _, _, H, W = input_raw.shape
                        pad_h = (16 - H % 16) % 16
                        pad_w = (16 - W % 16) % 16
                        if pad_h > 0 or pad_w > 0:
                            input_raw = F.pad(input_raw, (0, pad_w, 0, pad_h), mode='reflect')

                        long_raw, preds = model(input_raw)
                        
                        # 去除 Padding，裁切回原图尺寸
                        if pad_h > 0 or pad_w > 0:
                            long_raw = long_raw[:, :, :H, :W]           
                            preds = preds[:, :, :H*2, :W*2]             
                            
                        long_raw = torch.clamp(long_raw, 0, 1)
                        preds = torch.clamp(preds, 0, 1)

                        val_count += 1
                        
                        # Validation Loss
                        v_loss_wave = criterion_wave(preds, gt_rgb)
                        v_loss_1 = criterion(long_raw, gt_raw)
                        v_loss_2 = criterion(preds, gt_rgb)
                        v_loss = 0.5 * v_loss_1 + 0.4 * v_loss_2 + 0.1 * v_loss_wave
                        val_loss_total += v_loss.item()
                        
                        # Metrics
                        val_psnr_total += peak_signal_noise_ratio(preds, gt_rgb, data_range=1.0).item()
                        val_ssim_total += structural_similarity_index_measure(preds, gt_rgb, data_range=1.0).item()
                        
                        val_raw_psnr_total += peak_signal_noise_ratio(long_raw, gt_raw, data_range=1.0).item()
                        B, C, H_raw, W_raw = long_raw.shape
                        val_raw_ssim_total += structural_similarity_index_measure(
                            long_raw.view(B * C, 1, H_raw, W_raw), gt_raw.view(B * C, 1, H_raw, W_raw), data_range=1.0
                        ).item()
                    
                # 计算平均验证指标
                val_loss = val_loss_total / val_count
                val_psnr = val_psnr_total / val_count
                val_ssim = val_ssim_total / val_count
                val_raw_psnr = val_raw_psnr_total / val_count
                val_raw_ssim = val_raw_ssim_total / val_count

                writer.add_scalar('Val/Loss', val_loss, epoch)
                writer.add_scalar('Val/RGB_PSNR', val_psnr, epoch)
                writer.add_scalar('Val/RGB_SSIM', val_ssim, epoch)
                writer.add_scalar('Val/RAW_PSNR', val_raw_psnr, epoch) 
                writer.add_scalar('Val/RAW_SSIM', val_raw_ssim, epoch) 

                # =======================
                #  基于验证集保存权重
                # =======================
                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    for filename in os.listdir(save_bestmodel):
                        if filename.endswith('.pth'): os.remove(os.path.join(save_bestmodel, filename))
                    torch.save(model.state_dict(), os.path.join(save_bestmodel, f"bestmodel_{val_loss:.4f}_{epoch}.pth"))   
                        
                if val_psnr > max_val_psnr:
                    max_val_psnr = val_psnr
                    for filename in os.listdir(save_best_psnr_model):
                        if filename.endswith('.pth'): os.remove(os.path.join(save_best_psnr_model, filename))
                    torch.save(model.state_dict(), os.path.join(save_best_psnr_model, f"bestpsnrmodel_{val_psnr:.4f}_{epoch}.pth")) 
                
                if val_ssim > max_val_ssim:
                    max_val_ssim = val_ssim
                    for filename in os.listdir(save_best_ssim_model):
                        if filename.endswith('.pth'): os.remove(os.path.join(save_best_ssim_model, filename))
                    torch.save(model.state_dict(), os.path.join(save_best_ssim_model, f"bestssimmodel_{val_ssim:.4f}_{epoch}.pth")) 
                
                if val_raw_psnr > max_val_raw_psnr:
                    max_val_raw_psnr = val_raw_psnr
                    for filename in os.listdir(save_best_raw_psnr_model):
                        if filename.endswith('.pth'): os.remove(os.path.join(save_best_raw_psnr_model, filename))
                    torch.save(model.state_dict(), os.path.join(save_best_raw_psnr_model, f"best_raw_psnr_model_{val_raw_psnr:.4f}_{epoch}.pth")) 

                if val_raw_ssim > max_val_raw_ssim:
                    max_val_raw_ssim = val_raw_ssim
                    for filename in os.listdir(save_best_raw_ssim_model):
                        if filename.endswith('.pth'): os.remove(os.path.join(save_best_raw_ssim_model, filename))
                    torch.save(model.state_dict(), os.path.join(save_best_raw_ssim_model, f"best_raw_ssim_model_{val_raw_ssim:.4f}_{epoch}.pth")) 

                # --- 验证完毕，打印并保存验证日志 ---
                print(f"  [ Val ] Loss = {val_loss:.4f} | RGB(P:{val_psnr:.2f}, S:{val_ssim:.4f}) | RAW(P:{val_raw_psnr:.2f}, S:{val_raw_ssim:.4f})")
                print(f"  [Best ] Val RGB PSNR = {max_val_psnr:.2f} | Val RAW PSNR = {max_val_raw_psnr:.2f}")

                logging.info(f"Epoch {epoch} - [ Val ] Loss: {val_loss:.4f} | RGB(P:{val_psnr:.2f}, S:{val_ssim:.4f}) | RAW(P:{val_raw_psnr:.2f}, S:{val_raw_ssim:.4f}) | Best RGB PSNR: {max_val_psnr:.2f}")
            
            # =======================
            # 永远保存最后一个 Epoch
            # (确保跳出了上面的 if epoch % 10 == 0 判断)
            # =======================
            for filename in os.listdir(save_lastmodel):
                if filename.endswith('.pth'): 
                    os.remove(os.path.join(save_lastmodel, filename))
            torch.save(model.state_dict(), os.path.join(save_lastmodel, f"ModelSnapshot_{train_loss:.4f}_{epoch}.pth"))

    writer.close()        

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = '0'
    torch.backends.cudnn.benchmark = True
    
    parser = argparse.ArgumentParser()
    
    # 基础数据路径
    parser.add_argument('--data_dir', type=str, default='/mnt/data/zpc/data/LRD') 
    
    # --- 训练数据 ---
    parser.add_argument('--processed_dir', type=str, default='/mnt/data/zpc/data/LRD/processed_train', help='dir of precomputed train npy data') 
    parser.add_argument('--train_list', type=str, default='LRD_train_list.txt') 
    
    # --- 验证数据 (新增) ---
    parser.add_argument('--val_processed_dir', type=str, default='/mnt/data/zpc/data/LRD/processed_test', help='dir of precomputed val/test npy data')
    parser.add_argument('--val_list', type=str, default='LRD_test_list.txt')
    
    parser.add_argument('--gt_dir', type=str, default='/mnt/data/zpc/data/LRD/Clean/')
    parser.add_argument('--result_dir', type=str, default='/mnt/data/zpc/hbj_code/result_hbj/LRD/Long_Raw_GT') 

    parser.add_argument('--ps', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_epoch', type=int, default=6001)
    parser.add_argument('--resume', type=bool, default=True, help='continue training') 
    
    args = parser.parse_args()
    train_and_evaluate(args, 0.5, 0.5)