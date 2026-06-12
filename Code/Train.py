import os
import glob
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from Code.Model import Beatmap_Conditional_UNet
from Code.DDPM_Config import device, T, q_noise_x0

""" PyTorch Dataset 定義，負責讀取前處理階段產生的譜面矩陣和對應的 MERT 特徵，並將它們轉換成適合訓練的 Tensor 格式 """
class OsuBeatmapDataset(Dataset):
    def __init__(self, matrix_dir, feature_dir):
        self.matrix_dir = matrix_dir
        self.feature_dir = feature_dir
        # 抓取所有 matrix 檔案
        self.matrix_files = sorted(glob.glob(os.path.join(matrix_dir, "*_Matrix.npy")))
        
    def __len__(self):
        return len(self.matrix_files)

    def __getitem__(self, idx):
        matrix_path = self.matrix_files[idx]
        # 推導對應的 MERT 特徵路徑 (替換檔名後綴)
        base_name = os.path.basename(matrix_path).replace("_Matrix.npy", "")
        feature_path = os.path.join(self.feature_dir, f"{base_name}_mert.npy")
        
        # 1. 處理譜面矩陣 [96, 4]
        matrix = np.load(matrix_path).astype(np.int64) # 確保是整數
        matrix_tensor = torch.tensor(matrix)
        
        # 轉成 One-Hot: [96, 4, 3] -> Permute: [3, 96, 4]
        one_hot = F.one_hot(matrix_tensor, num_classes=3).float()
        x = one_hot.permute(2, 0, 1)
        
        # 將 [0, 1] 映射到 [-1, 1] 給擴散模型
        x = x * 2.0 - 1.0 
        
        # 2. 處理音訊特徵 [Seq_Len, 768]
        mert_feature = np.load(feature_path).astype(np.float32)
        cond = torch.tensor(mert_feature)
        
        return x, cond

""" 主訓練函式，負責載入資料、建立模型、執行訓練迴圈，並定期輸出訓練進度和最終儲存模型權重 """
def train_ddpm(dataset_folder, epochs=50, batch_size=16, lr=1e-4, model_name="ddpm_beatmap_cond", save_dir="./Models"):

    dataset = OsuBeatmapDataset(
        os.path.join(dataset_folder, "matrix_slices"),
        os.path.join(dataset_folder, "mert_features")
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = Beatmap_Conditional_UNet(T=T).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    os.makedirs(save_dir, exist_ok=True)

    print("-" * 30)
    print(f"開始訓練 DDPM 模型，總 Epochs: {epochs}, Batch Size: {batch_size}, Learning Rate: {lr}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        
        # 這裡的 x 已經是 scaled 到 [-1, 1] 的 Tensor
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        
        for step, (x, cond) in enumerate(pbar):
            x = x.to(device)
            cond = cond.to(device) # MERT feature
            
            b = x.size(0)
            
            # 隨機抽取 t 步
            t = torch.randint(low=0, high=T, size=(b,), device=device).long()
            
            # 產生標準常態分佈的 Noise
            noise = torch.randn_like(x)
            
            # 計算前向加噪的 x_t
            x_t = q_noise_x0(x0=x, t=t, noise=noise)
            
            # 丟入 U-Net 預測 Noise (注意傳入了 cond)
            pred_noise = model(x_t, t, cond)
            
            # 計算 MSE Loss
            loss = F.mse_loss(pred_noise, noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * b

            pbar.set_postfix(loss=loss.item())
            
        avg_loss = total_loss / len(dataset)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs} | Avg Loss: {avg_loss:.4f}")

    # 儲存模型權重
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, f"{model_name}.pth"))
    print("\n訓練完成，模型已儲存至:", os.path.join(save_dir, f"{model_name}.pth"))
    print("-" * 30)