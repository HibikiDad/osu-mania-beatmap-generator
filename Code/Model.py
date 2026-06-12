import torch
import torch.nn as nn

"""基本的 Residual Block，加入了 Time Embedding 的條件資訊"""
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        # 為了避免 in_ch < groups 的問題，GroupNorm 是作用在 out_ch 上
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.act1 = nn.SiLU()
        
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act2 = nn.SiLU()
        
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        
        # 加入 Time Embedding
        time_out = self.time_mlp(t_emb) # 形狀是 [B, out_ch]
        h = h + time_out.unsqueeze(-1).unsqueeze(-1) # 加到原本的 [B, C, H, W] 的每一個 H X W 的位置上
        
        h = self.act1(h)
        h = self.conv2(h)
        h = self.norm2(h)
        
        # 加上 Residual
        return self.act2(h + self.shortcut(x))

"""看 MERT 特徵的 Cross-Attention Block"""
class CrossAttentionBlock(nn.Module):
    def __init__(self, channels, mert_dim=768):
        super().__init__()
        self.channels = channels
        # 將 MERT 特徵維度投影至與當前卷積通道數相同
        self.mert_proj = nn.Linear(mert_dim, channels)
        # Multi-head Attention
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=4, batch_first=True)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x, mert_feat):
        B, C, H, W = x.shape
        # 將空間維度攤平: [B, C, H, W] -> [B, C, H*W] -> [B, H*W, C]
        x_flat = x.view(B, C, -1).transpose(1, 2)
        
        # 投影 MERT 特徵: [B, Seq_Len, 768] -> [B, Seq_Len, C]
        cond_proj = self.mert_proj(mert_feat)
        
        # Cross Attention: Query=圖特徵, Key/Value=音樂特徵
        attn_out, _ = self.attn(query=x_flat, key=cond_proj, value=cond_proj)
        
        # 變回原本的形狀並加上 Residual
        attn_out = attn_out.transpose(1, 2).view(B, C, H, W)
        return self.norm(x + attn_out)
    
""" U-Net 本體架構 """ 
class Beatmap_Conditional_UNet(nn.Module):
    def __init__(self, T=1000, time_emb_dim=256):
        super().__init__()
        self.time_embed = nn.Sequential(
            nn.Embedding(T, time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU()
        )
        
        # === Downsampling Path ===
        self.down_res1 = ResBlock(3, 64, time_emb_dim) # 輸出: [B, 64, 96, 4]
        # 使用非對稱的卷積核和步幅來只縮小 Time 軸，保持 Note 軸的解析度
        self.down_conv1 = nn.Conv2d(64, 64, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)) 
        
        self.down_res2 = ResBlock(64, 128, time_emb_dim) # 輸出: [B, 128, 48, 4]
        self.down_conv2 = nn.Conv2d(128, 128, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1))
        
        self.down_res3 = ResBlock(128, 256, time_emb_dim) # 輸出: [B, 256, 24, 4]
        
        # === Bottleneck ===
        self.mid_res1 = ResBlock(256, 256, time_emb_dim)
        self.mid_attn = CrossAttentionBlock(256, mert_dim=768)
        self.mid_res2 = ResBlock(256, 256, time_emb_dim)
        
        # === Upsampling Path ===
        # 一樣使用非對稱捲積只放大時間軸
        self.up_sample = nn.Upsample(scale_factor=(2, 1), mode="nearest") 
        
        self.up_res1 = ResBlock(256 + 128, 128, time_emb_dim) # Concat: 256 + skip(128) = 384
        
        self.up_res2 = ResBlock(128 + 64, 64, time_emb_dim) # Concat: 128 + skip(64) = 192
        self.up_attn = CrossAttentionBlock(64, mert_dim=768)
        
        self.up_res3 = ResBlock(64 + 3, 64, time_emb_dim) # Concat: 64 + original input(3) = 67
        
        # === Output ===
        self.final_conv = nn.Conv2d(64, 3, kernel_size=1) # 輸出預測的 Noise

    def forward(self, x, t, mert_feat):
        # 原始圖存起來做最後的 Skip Connection
        x_input = x 
        t_emb = self.time_embed(t)
        
        # Down
        d1 = self.down_res1(x, t_emb)             # [B, 64, 96, 4]
        d1_ds = self.down_conv1(d1)               # [B, 64, 48, 4]
        
        d2 = self.down_res2(d1_ds, t_emb)         # [B, 128, 48, 4]
        d2_ds = self.down_conv2(d2)               # [B, 128, 24, 4]
        
        d3 = self.down_res3(d2_ds, t_emb)         # [B, 256, 24, 4]
        
        # Mid
        m = self.mid_res1(d3, t_emb)
        m = self.mid_attn(m, mert_feat)
        m = self.mid_res2(m, t_emb)
        
        # Up
        u1 = self.up_sample(m)                    # [B, 256, 48, 4]
        u1 = torch.cat([u1, d2], dim=1)           # [B, 384, 48, 4]
        u1 = self.up_res1(u1, t_emb)              # [B, 128, 48, 4]
        
        u2 = self.up_sample(u1)                   # [B, 128, 96, 4]
        u2 = torch.cat([u2, d1], dim=1)           # [B, 192, 96, 4]
        u2 = self.up_res2(u2, t_emb)              # [B, 64, 96, 4]
        u2 = self.up_attn(u2, mert_feat)
        
        u3 = torch.cat([u2, x_input], dim=1)      # [B, 67, 96, 4]
        u3 = self.up_res3(u3, t_emb)              # [B, 64, 96, 4]
        
        return self.final_conv(u3)