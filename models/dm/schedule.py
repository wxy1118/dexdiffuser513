from typing import Dict, List, Tuple

import torch
import math

def make_schedule_ddpm(timesteps: int, beta: List, beta_schedule: str, s=0.008) -> Dict:
    """
    创建DDPM（去噪扩散概率模型）的噪声调度计划。
    计算前向扩散和反向去噪过程所需的各种参数。

    Args:
        timesteps: 扩散步数T
        beta: beta范围[beta_start, beta_end]，控制噪声添加程度
        beta_schedule: beta调度策略，支持'linear'/'cosine'/'sqrt'
        s: 余弦调度的偏移量参数，默认0.008（仅用于cosine调度）

    Returns:
        包含扩散过程所有预计算参数的字典
    """
    assert beta[0] < beta[1] < 1.0  # 确保beta范围合法
    
    # 根据调度策略生成beta序列（控制每步添加的噪声方差）
    if beta_schedule == 'linear':
        # 线性调度：beta从beta[0]线性增加到beta[1]
        betas = torch.linspace(beta[0], beta[1], timesteps)
    elif beta_schedule == 'cosine':
        # 余弦调度（改进的调度策略，训练更稳定）
        # 基于余弦平方函数生成alpha_cumprod，再反推beta
        x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]  # 归一化到起始为1
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])  # 从alpha_cumprod计算beta
        betas = torch.clip(betas, 0, 0.999)  # 裁剪防止数值溢出
    elif beta_schedule == 'sqrt':
        # 平方根调度：beta按平方根规律增长
        betas = torch.sqrt(torch.linspace(beta[0], beta[1], timesteps))
    else:
        raise Exception('Unsupport beta schedule.')

    # 计算alpha = 1 - beta（保留信号的比例）
    alphas = 1 - betas
    # 计算累积alpha乘积：bar_alpha_t = prod_{i=1}^t alpha_i
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    # 前一个时间步的累积alpha（用于计算后验方差）
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])
    
    # 计算反向过程的后验方差：tilde_beta_t = beta_t * (1 - bar_alpha_{t-1}) / (1 - bar_alpha_t)
    posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

    # 返回扩散过程所需的所有预计算参数
    return {
        'betas': betas,  # 每步的噪声方差参数
        'alphas_cumprod': alphas_cumprod,  # 累积alpha乘积 bar_alpha_t
        'alphas_cumprod_prev': alphas_cumprod_prev,  # 前一时刻累积alpha
        # 前向扩散q(x_t|x_0)重参数化所需参数
        'sqrt_alphas_cumprod': torch.sqrt(alphas_cumprod),  # sqrt(bar_alpha_t)
        'sqrt_one_minus_alphas_cumprod': torch.sqrt(1 - alphas_cumprod),  # sqrt(1 - bar_alpha_t)
        'log_one_minus_alphas_cumprod': torch.log(1 - alphas_cumprod),  # log(1 - bar_alpha_t)
        # 从预测噪声计算x_0所需参数
        'sqrt_recip_alphas_cumprod': torch.sqrt(1 / alphas_cumprod),  # 1/sqrt(bar_alpha_t)
        'sqrt_recipm1_alphas_cumprod': torch.sqrt(1 / alphas_cumprod - 1),  # sqrt(1/bar_alpha_t - 1)
        # 反向过程p(x_{t-1}|x_t)后验分布参数
        'posterior_variance': posterior_variance,  # 后验方差 tilde_beta_t
        'posterior_log_variance_clipped': torch.log(posterior_variance.clamp(min=1e-20)),  # 对数后验方差（裁剪防数值问题）
        # 后验均值参数：tilde_mu_t = coef1 * x_0 + coef2 * x_t
        'posterior_mean_coef1': betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod),
        'posterior_mean_coef2': (1 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod)
    }

if __name__ == '__main__':
    make_schedule_ddpm(10, [0, 0.9], 'linear', **{'s': 0.01})