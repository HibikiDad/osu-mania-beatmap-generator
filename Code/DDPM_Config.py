import torch

# 取得硬體設備
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DDPM 超參數
T = 1000
beta_start = 1e-4
beta_end = 0.02

# 線性 Beta 排程
betas = torch.linspace(beta_start, beta_end, T).to(device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), alphas_cumprod[:-1]])

# 前向加噪 (q_sample) 用的參數
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_acumprod = torch.sqrt(1.0 - alphas_cumprod)

# 反向採樣 (p_sample) 用的參數
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

"""前向過程：為輸入圖片加上 t 時刻的噪聲"""
def q_noise_x0(x0, t, noise=None):

    if noise is None:
        noise = torch.randn_like(x0)
    
    sqrt_acum = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_om_acum = sqrt_one_minus_acumprod[t].view(-1, 1, 1, 1)
    
    return sqrt_acum * x0 + sqrt_om_acum * noise