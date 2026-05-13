import os
import time
# import hydra
import torch
import random
import numpy as np
from omegaconf import DictConfig, OmegaConf
from loguru import logger
from utils.utils import load_ckpt
from utils.io import mkdir_if_not_exists
import hydra
from models import create_ddpm, create_evaluator, create_visualizer

@hydra.main(version_base=None, config_path="./configs", config_name="sample")
def main(cfg: DictConfig) -> None:
    """
    主函数：加载训练好的DDPM采样器和评估器，对给定数据集进行抓取采样和可视化。
    
    流程：
    1. 创建输出目录并设置日志
    2. 根据配置实例化DDPM模型、评估器和可视化器
    3. 加载预训练模型权重
    4. 执行采样并可视化结果
    
    Args:
        cfg (DictConfig): Hydra配置对象，包含模型路径、数据集设置、采样参数等
    """
    # 构建可视化输出目录路径：eval_dir/exp_dir/dataset_name
    vis_dir = cfg.eval_dir + '/' + cfg.exp_dir + '/' + f'{cfg.dataset_name}'
    mkdir_if_not_exists(vis_dir)  # 若目录不存在则创建

    # 配置loguru日志记录器，输出到文件
    logger.add(vis_dir + '/sample.log')  # 设置日志文件路径
    # logger.info('Configuration: \n' + OmegaConf.to_yaml(cfg))  # 可选：记录完整配置

    # 设置计算设备（GPU优先）
    if cfg.gpu is not None:
        device = f'cuda:{cfg.gpu}'  # 指定GPU设备
    else:
        device = 'cpu'  # 使用CPU
    
    ## 创建DDPM扩散模型并加载检查点
    model = create_ddpm(cfg)  # 根据配置实例化DDPM采样器
    model.to(device=device)   # 将模型移至指定设备
    model.eval()              # 设置为评估模式（关闭Dropout等训练特性）
    
    # 创建抓取评估器（用于评估采样质量）
    # pos_enc_multires: 位置编码的多分辨率参数列表，用于评估器的输入编码
    L = [10, 4, -1]  # 平移10频、旋转4频、关节-1（无编码）
    evaluator = create_evaluator(cfg, pos_enc_multires=L)
    # evaluator = create_evaluator(cfg)  # 不使用位置编码的备选方案
    evaluator.to(device=device)
    evaluator.eval()  # 评估模式
    
    ## 根据场景模型类型选择对应的采样器检查点路径
    if cfg.model.scene_model.name == 'obj_bps':
        # 使用BPS（Basis Point Set）作为场景表示
        sampler_pth = cfg.sampler_bps_ckpt_pth
    elif cfg.model.scene_model.name == 'PointNet2':
        # 使用PointNet++处理点云场景
        sampler_pth = cfg.sampler_pn2_ckpt_pth
    else:
        raise NotImplementedError(f"不支持的场景模型: {cfg.model.scene_model.name}")
    
    ## 加载预训练模型权重
    # 注意：如果模型按epoch分别保存，需手动修改路径
    print(">>> 尝试加载检查点:", sampler_pth)
    load_ckpt(model, path=sampler_pth)      # 加载DDPM采样器权重
    load_ckpt(evaluator, path=cfg.evaluator_ckpt_pth)  # 加载评估器权重

    logger.info('Start sampling grasps...') # [新增] 记录开始
    start_time = time.time() # [新增] 记录开始时间
    
    ## 创建可视化器并执行采样可视化
    visualizer = create_visualizer(cfg, scale=True)  # scale=True启用坐标缩放
    visualizer.sample_grasps(
        model,                    # DDPM采样器模型
        cfg.dataset_name,         # 数据集名称（如'ContactDB'）
        cfg.data_root,            # 数据根目录路径
        vis_dir,                  # 可视化输出目录
        cam_views=cfg.cam_views,  # 相机视角列表（如['front', 'side', 'top']）
        evaluator=evaluator,      # 抓取评估器（用于筛选高质量抓取）
        guid_scale=cfg.guid_scale,  # 分类器引导强度（CFG scale）
        num_sample=cfg.num_sample,  # 每个物体的采样数量
        vis_type=None             # 可视化类型（None使用默认）
    )
    
    end_time = time.time() # [新增] 记录结束时间
    elapsed_time = end_time - start_time # [新增] 计算耗时
    
    logger.info(f'Sampling done! Time elapsed: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)') # [修改] 将耗时写入 log
    #logger.info('done!')  # 记录完成日志

if __name__ == '__main__':
    ## 设置随机种子确保实验可复现
    seed = 0
    # 禁用CuDNN自动优化以确保确定性
    torch.backends.cudnn.benchmark = False     
    torch.backends.cudnn.deterministic = True
    # 设置各随机数生成器的种子
    random.seed(seed)           # Python内置random
    np.random.seed(seed)        # NumPy
    torch.manual_seed(seed)     # PyTorch CPU
    torch.cuda.manual_seed(seed)      # PyTorch当前GPU
    torch.cuda.manual_seed_all(seed)  # PyTorch所有GPU
    
    main()  # 执行主函数