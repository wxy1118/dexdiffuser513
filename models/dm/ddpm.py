from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from utils.handmodel import angle_denormalize, trans_denormalize
from models.dm.schedule import make_schedule_ddpm
import numpy as np
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d, compute_pitch

# @DIFFUSER.register()
class DDPM(nn.Module):
    """
    DDPM (Denoising Diffusion Probabilistic Models) 扩散模型实现。
    支持条件生成、观察值约束和分类器引导采样。
    """
    
    def __init__(self, cfg: DictConfig, eps_model: nn.Module, has_obser: bool, *args, **kwargs) -> None:
        """
        初始化DDPM模型。
        
        Args:
            cfg: 配置对象，包含扩散步数、调度器配置等
            eps_model: 噪声预测网络（epsilon model）
            has_obser: 是否使用观察值约束（用于路径规划或条件运动生成）
        """
        super(DDPM, self).__init__()
        
        self.eps_model = eps_model
        self.timesteps = cfg.diffuser.steps  # 扩散步数T
        self.schedule_cfg = cfg.diffuser.schedule_cfg  # 噪声调度配置
        self.rand_t_type = cfg.diffuser.rand_t_type  # 时间步采样策略

        self.has_observation = has_obser  # 标记是否使用观察值约束

        # 注册扩散过程所需的缓冲区变量（alphas, betas等）
        for k, v in make_schedule_ddpm(self.timesteps, **self.schedule_cfg).items():
            self.register_buffer(k, v)
        
        # 根据配置选择损失函数类型
        if cfg.diffuser.loss_type == 'l1':
            self.criterion = F.l1_loss
        elif cfg.diffuser.loss_type == 'l2':
            self.criterion = F.mse_loss
        else:
            raise Exception('Unsupported loss type.')
                
        # self.handmodel = get_handmodel(1, 'cuda', urdf_path=cfg.task.dataset.urdf_root)
        # self.normalize_x = cfg.task.dataset.normalize_x
        # self.normalize_x_trans = cfg.task.dataset.normalize_x_trans

    @property
    def device(self):
        """获取模型所在设备（cuda/cpu）"""
        return self.betas.device
    
    def apply_observation(self, x_t: torch.Tensor, data: Dict) -> torch.Tensor:
        """ 
        将观察值应用到当前噪声样本x_t中。
        如果has_observation为False，直接返回输入。
        用于路径规划和起始条件运动生成任务。

        Args:
            x_t: 第t步的噪声样本
            data: 数据字典，包含'start'起始帧和'obser'观察帧
        
        Returns:
            应用观察值约束后的x_t
        """
        ## 存在起始观察值，用于路径规划和起始条件运动生成
        if self.has_observation and 'start' in data:
            start = data['start']  # 形状: <B, T, D>
            T = start.shape[1]
            x_t[:, 0:T, :] = start[:, 0:T, :].clone()  # 替换前T帧为起始观察值
        
            if 'obser' in data:
                obser = data['obser']
                O = obser.shape[1]
                x_t[:, T:T+O, :] = obser.clone()  # 替换后续O帧为观察值
        
        return x_t
    
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """ 
        前向扩散过程 q(x_t | x_0)，该过程是确定性的，无可学习参数。
        根据重参数化技巧计算任意时刻t的加噪样本：
        x_t = sqrt(bar_alpha_t) * x0 + sqrt(1 - bar_alpha_t) * epsilon

        Args:
            x0: 原始干净样本（第0步）
            t: 扩散步数
            noise: 标准高斯噪声
        
        Returns:
            第t步的加噪样本
        """
        B, *x_shape = x0.shape
        x_t = self.sqrt_alphas_cumprod[t].reshape(B, *((1, ) * len(x_shape))) * x0 + \
            self.sqrt_one_minus_alphas_cumprod[t].reshape(B, *((1, ) * len(x_shape))) * noise

        return x_t

    def forward(self, data: Dict) -> torch.Tensor:
        """ 
        训练前向过程：反向扩散过程，基于给定条件数据进行训练。
        随机采样时间步，计算扩散损失。

        Args:
            data: 训练数据，data['x']为目标数据，data['y']为条件数据
        
        Returns:
            包含损失值的字典
        """
        B = data['x'].shape[0]

        ## 随机采样时间步
        if self.rand_t_type == 'all':
            # 均匀随机采样所有时间步 [0, T)
            ts = torch.randint(0, self.timesteps, (B, ), device=self.device).long()
        elif self.rand_t_type == 'half':
            # 对称采样策略：采样一半，另一半为对称时间步（用于平衡训练）
            ts = torch.randint(0, self.timesteps, ((B + 1) // 2, ), device=self.device)
            if B % 2 == 1:
                ts = torch.cat([ts, self.timesteps - ts[:-1] - 1], dim=0).long()
            else:
                ts = torch.cat([ts, self.timesteps - ts - 1], dim=0).long()
        else:
            raise Exception('Unsupported rand ts type.')
        
        ## 生成标准高斯噪声
        noise = torch.randn_like(data['x'], device=self.device)

        ## 计算第t步的加噪样本（前向扩散）
        x_t = self.q_sample(x0=data['x'], t=ts, noise=noise)
        ## 在输入eps模型前应用观察值约束
        ## 模型需要学习观察帧与其余帧之间的关系
        x_t = self.apply_observation(x_t, data)

        ## 使用eps模型预测噪声
        condtion = self.eps_model.condition(data)
        output = self.eps_model(x_t, ts, condtion)
        ## 在eps模型输出后再次应用观察值约束
        ## 此操作会截断观察token的梯度，因为其目标和输出都是常数
        output = self.apply_observation(output, data)

        ## 计算预测噪声与真实噪声之间的损失
        loss = self.criterion(output, noise)

        return {'loss': loss}
    
    def model_predict(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> Tuple:
        """ 
        获取并处理模型预测结果，根据预测噪声计算预测的x0。
        x_0 = 1/sqrt(bar_alpha_t) * (x_t - sqrt(1 - bar_alpha_t) * epsilon_t)

        Args:
            x_t: 第t步的样本
            t: 去噪时间步
            cond: 条件特征张量
        
        Returns:
            (pred_noise, pred_x0) 预测的噪声和预测的原始样本
        """
        B, *x_shape = x_t.shape

        pred_noise = self.eps_model(x_t, t, cond)
        # 根据重参数化公式从预测噪声反推预测的干净样本x0
        pred_x0 = self.sqrt_recip_alphas_cumprod[t].reshape(B, *((1, ) * len(x_shape))) * x_t - \
            self.sqrt_recipm1_alphas_cumprod[t].reshape(B, *((1, ) * len(x_shape))) * pred_noise

        return pred_noise, pred_x0
    
    def p_mean_variance(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> Tuple:
        """ 
        计算反向过程的后验分布均值和方差。
        采用公式：tilde_mu = sqrt(alpha_t)*(1-bar_alpha_{t-1})/(1-bar_alpha_t) * x_t 
                          + sqrt(bar_alpha_{t-1})*beta_t/(1-bar_alpha_t) * x_0
        或等价形式：tilde_mu = 1/sqrt(alpha_t) * (x_t - (1-alpha_t)/sqrt(1-bar_alpha_t) * epsilon_t)

        Args:
            x_t: 第t步的样本
            t: 去噪时间步
            cond: 条件特征张量
        
        Returns:
            (model_mean, posterior_variance, posterior_log_variance) 
            后验均值、后验方差、对数方差（裁剪后）
        """
        B, *x_shape = x_t.shape

        ## 使用模型p_theta预测噪声和x0
        pred_noise, pred_x0 = self.model_predict(x_t, t, cond)

        ## 计算后验分布的均值和方差
        model_mean = self.posterior_mean_coef1[t].reshape(B, *((1, ) * len(x_shape))) * pred_x0 + \
            self.posterior_mean_coef2[t].reshape(B, *((1, ) * len(x_shape))) * x_t
        posterior_variance = self.posterior_variance[t].reshape(B, *((1, ) * len(x_shape)))
        posterior_log_variance = self.posterior_log_variance_clipped[t].reshape(B, *((1, ) * len(x_shape)))  # 裁剪后的对数方差

        return model_mean, posterior_variance, posterior_log_variance
    
    def cond_fn(self, x_t, t, obj_bps, evaluator, guid_scale):
        """
        分类器引导函数，计算梯度引导项以优化采样过程。
        使用评估器（evaluator）预测成功率，并基于对数概率计算梯度。

        Args:
            x_t: 当前第t步的样本
            t: 当前时间步
            obj_bps: 物体BPS特征
            evaluator: 抓取质量评估网络
            guid_scale: 引导强度缩放因子
        
        Returns:
            对x_t的梯度，用于引导采样朝向高成功率区域
        """
        
        # x_c = x_t.clone()
        # if self.normalize_x:
        #     # 计算角度反归一化部分并存储到新变量
        #     angle_denormalized_part = angle_denormalize(joint_angle=x_t[:, 9:])
        #     # 连接未修改部分和角度反归一化部分
        #     x_t = torch.cat([x_t[:, :9], angle_denormalized_part], dim=1)

        # if self.normalize_x_trans:
        #     # 计算平移反归一化部分并存储到新变量
        #     trans_denormalized_part = trans_denormalize(global_trans=x_t[:, :3])
        #     # 将平移反归一化部分与x_t其余部分连接
        #     x_t = torch.cat([trans_denormalized_part, x_t[:, 3:]], dim=1)
        
        with torch.enable_grad():
            x_in = x_t.detach().requires_grad_(True)
            # 使用评估器预测抓取成功率
            p_success = evaluator({'x_t': x_in, 'obj_bps': obj_bps})['p_success']
            # 裁剪概率避免数值不稳定
            p_success_clip = torch.clamp(p_success, 1e-5, 1-1e-5)
            # 计算能量函数（对数成功率），随时间步增加而增强引导
            c_energy = torch.mean(torch.log(p_success_clip)) * guid_scale * np.log(self.timesteps - t + 1)
            
        # 计算能量函数对输入的梯度，用于引导采样
        return torch.autograd.grad(c_energy, x_in)[0]

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: int, data: Dict, guid_param: Dict = None) -> torch.Tensor:
        """ 
        反向扩散单步采样：从x_t采样得到x_{t-1}。
        x_{t-1} = tilde_mu + sqrt(tilde_beta) * z

        Args:
            x_t: 第t步的样本
            t: 当前去噪时间步
            data: 数据字典，包含原始数据和条件特征
            guid_param: 分类器引导参数（可选），包含evaluator和guid_scale

        Returns:
            第t-1步的预测样本
        """
        B, *_ = x_t.shape
        batch_timestep = torch.full((B, ), t, device=self.device, dtype=torch.long)

        if 'cond' in data:
            ## 使用预计算的条件特征（提高效率）
            cond = data['cond']
        else:
            ## 每步重新计算条件特征
            cond = self.eps_model.condition(data)
        
        # 计算后验分布参数
        model_mean, model_variance, model_log_variance = self.p_mean_variance(x_t, batch_timestep, cond)
        
        # t=0时不添加噪声，否则添加标准高斯噪声
        noise = torch.randn_like(x_t) if t > 0 else 0.

        # 如果提供分类器引导参数，应用梯度引导修正均值
        if guid_param is not None:
            model_mean = model_mean + self.cond_fn(x_t, t, data['obj_bps'], guid_param['evaluator'], guid_param['guid_scale']) * model_variance
        
        # 重参数化采样
        pred_x = model_mean + (0.5 * model_log_variance).exp() * noise

        return pred_x

    @torch.no_grad()
    def p_sample_loop(self, data: Dict, guid_param: Dict = None) -> torch.Tensor:
        """ 
        反向扩散循环：迭代执行去噪采样，从纯噪声逐步生成样本。

        Args:
            data: 测试数据，data['x']提供目标数据形状
            guid_param: 分类器引导参数（可选）
        
        Returns:
            采样轨迹，形状为 <B, T+1, ...>，包含从x_T到x_0的所有步骤
        """
        
        # TODO: 添加分类器，注意前向运动学和反归一化，检查梯度传递
        # 从标准高斯噪声初始化x_T
        x_t = torch.randn_like(data['x'], device=self.device)
        ## 应用观察值约束到初始噪声
        x_t = self.apply_observation(x_t, data)
        
        ## 预计算条件特征，在每次采样步骤中复用
        condition = self.eps_model.condition(data)
        data['cond'] = condition

        ## 迭代去噪采样，从T-1到0
        all_x_t = [x_t]
        for t in reversed(range(0, self.timesteps)):
            x_t = self.p_sample(x_t, t, data, guid_param)
            ## 每步应用观察值约束
            x_t = self.apply_observation(x_t, data)
            
            all_x_t.append(x_t)
        
        # 堆叠所有时间步的样本，形状: <B, T+1, ...>
        return torch.stack(all_x_t, dim=1)
    
    @torch.no_grad()
    def sample(self, data: Dict, k: int = 1, guid_param: Dict = None) -> torch.Tensor:
        """ 
        采样接口：执行反向扩散过程，支持多次采样和结果后处理。
        采样结果会被反归一化并转换为绝对表示。

        Args:
            data: 测试数据，data['x']提供目标数据形状
            k: 采样次数（生成k个样本）
            guid_param: 分类器引导参数（可选）
        
        Returns:
            采样结果，形状为 <B, k, T, ...>，B为batch size，k为采样数，T为时间步数
        """
        ksamples = []
        for _ in range(k):
            ksamples.append(self.p_sample_loop(data, guid_param))
        
        ksamples = torch.stack(ksamples, dim=1)  # 形状: <B, k, T+1, ...>
        
        ## 对序列进行反归一化和表示转换
        if 'normalizer' in data and data['normalizer'] is not None:
            O = 0
            if self.has_observation and 'start' in data:
                ## 起始观察帧在采样过程中被替换，无需反归一化
                _, O, _ = data['start'].shape
            # 对非观察部分进行反归一化
            ksamples[..., O:, :] = data['normalizer'].unnormalize(ksamples[..., O:, :])
        
        # 根据表示类型进行转换（相对坐标->绝对坐标）
        if 'repr_type' in data:
            if data['repr_type'] == 'absolute':
                pass  # 已是绝对表示
            elif data['repr_type'] == 'relative':
                # 相对坐标通过累加转换为绝对坐标
                O = 1
                if self.has_observation and 'start' in data:
                    _, O, _ = data['start'].shape
                ksamples[..., O-1:, :] = torch.cumsum(ksamples[..., O-1:, :], dim=-2)
            else:
                raise Exception('Unsupported repr type.')
        
        return ksamples