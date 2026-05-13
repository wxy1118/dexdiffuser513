import os
import torch
from torch.utils.tensorboard import SummaryWriter
from loguru import logger

# from utils.misc import compute_model_dim
from utils.io import mkdir_if_not_exists
from utils.plot import Ploter
from utils.utils import save_ckpt, load_ckpt
import hydra
from omegaconf import DictConfig, OmegaConf
from models import create_ddpm, create_evaluator
from dataset import create_dataset_sampler, create_dataset_evaluator, collate_fn_general

from torch.utils.data.distributed import DistributedSampler


@hydra.main(version_base=None, config_path="./configs", config_name="default")
def main(cfg: DictConfig) -> None:
    """
    主训练函数：支持分布式训练DDPM采样器或评估器模型。
    
    功能：
    1. 初始化分布式训练环境（NCCL后端）
    2. 根据配置创建对应的数据集和模型（采样器/评估器）
    3. 设置优化器和TensorBoard日志记录
    4. 执行训练循环并定期保存检查点
    
    Args:
        cfg (DictConfig): Hydra配置对象，包含模型、数据、训练参数等
    """
    ## 设置本地GPU设备（分布式训练）
    cfg.gpu = int(os.environ["LOCAL_RANK"])  # 从环境变量获取当前进程对应的GPU编号
    torch.cuda.set_device(cfg.gpu)  # 设置当前进程使用的GPU
    device = torch.device('cuda', cfg.gpu)  # 创建设备对象
    torch.distributed.init_process_group(backend='nccl')  # 初始化NCCL分布式进程组（多GPU通信）

    ## 仅在主进程（rank 0）设置输出目录、TensorBoard和日志
    ## 开始训练流程
    if cfg.gpu == 0:
        mkdir_if_not_exists(cfg.tb_dir)    # TensorBoard日志目录
        mkdir_if_not_exists(cfg.vis_dir)   # 可视化输出目录
        mkdir_if_not_exists(cfg.ckpt_dir)  # 模型检查点目录

        writer = SummaryWriter(log_dir=cfg.tb_dir)  # 创建TensorBoard写入器
        Ploter.setWriter(writer)  # 设置全局Ploter写入器

        ## 记录配置信息并开始训练
        logger.info('Configuration: \n' + OmegaConf.to_yaml(cfg))
        logger.info('Begin training..')

    ## 根据数据集类型创建对应的数据集和模型
    if cfg.task.dataset.name == 'MultidexSamplerAllegro' or cfg.task.dataset.name == 'DexGraspNetSamplerAllegro':
        # 训练DDPM采样器（用于生成抓取姿态）
        datasets = {
            'train': create_dataset_sampler(cfg, 'train'),
        }
        model = create_ddpm(cfg)  # 创建去噪扩散概率模型
        if cfg.gpu == 0:
            logger.info('training sampler!!!')
        
    elif cfg.task.dataset.name == 'EvaluatorDataset':
        # 训练抓取评估器（用于预测抓取成功率）
        datasets = {
            'train': create_dataset_evaluator(cfg, 'train'),
        }
        model = create_evaluator(cfg)  # 创建评估网络
        if cfg.gpu == 0:
            logger.info('training evaluator!!!')

    
    ## 将模型移至设备并包装为分布式数据并行（DDP）模型
    model.to(device=device)
    model = torch.nn.parallel.DistributedDataParallel(
                model, 
                device_ids=[cfg.gpu],  # 当前进程使用的GPU
                output_device=cfg.gpu,  # 输出设备
                find_unused_parameters=True  # 允许部分参数不参与反向传播（用于某些分支网络）
            )
    model.train()  # 设置为训练模式（启用Dropout、BatchNorm等）

    ## 在主进程记录数据集信息
    if cfg.gpu == 0:
        for subset, dataset in datasets.items():
            logger.info(f'Load {subset} dataset size: {len(dataset)}')
    
    collate_fn = collate_fn_general  # 通用的数据批处理函数
    
    ## 创建分布式采样器（确保每个进程处理不同的数据子集）
    train_sampler = DistributedSampler(datasets['train'])
    dataloaders = {
        'train': datasets['train'].get_dataloader(
            sampler=train_sampler,  # 分布式采样器
            batch_size=cfg.task.train.batch_size,
            collate_fn=collate_fn,
            num_workers=cfg.task.train.num_workers,  # 数据加载子进程数
            pin_memory=True,  # 将数据固定在页锁定内存，加速GPU传输
        ),
    }
    
    
    ## 收集所有可训练参数并统计参数量
    params = []
    nparams = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            params.append(p)
            nparams.append(p.nelement())  # 统计该参数的元素数量
    
    ## 创建优化器（Adam）
    params_group = [
        {'params': params, 'lr': cfg.task.lr},  # 统一学习率
    ]
    optimizer = torch.optim.Adam(params_group)  # 默认使用Adam优化器

    ## 在主进程记录模型统计信息
    if cfg.gpu == 0:
        logger.info(f'{len(params)} parameters for optimization.')
        logger.info(f'total model size is {sum(nparams)}.')
    
    ## 开始训练循环
    step = 0  # 全局步数计数器（跨epoch累计）
    for epoch in range(0, cfg.task.train.num_epochs):

        for it, data in enumerate(dataloaders['train']):
            ## 将数据移至GPU
            for key in data:
                if torch.is_tensor(data[key]):
                    data[key] = data[key].to(device)

            ## 前向传播和反向传播
            optimizer.zero_grad()  # 清空梯度
            data['epoch'] = epoch  # 将当前epoch信息传入模型（可能用于学习率调整等）
            outputs = model(data)  # 前向传播
            loss = outputs['loss'].mean()  # 对多GPU的loss取平均（DDP会自动聚合梯度，但loss值需要手动平均）
            loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 更新参数
            
            ## 记录日志（仅在主进程且达到记录间隔时）
            if cfg.gpu == 0 and (step + 1) % cfg.task.train.log_step == 0:
                total_loss = loss  # 当前loss值
                log_str = f'[TRAIN] ==> Epoch: {epoch+1:3d} | Iter: {it+1:5d} | Step: {step+1:7d} | Loss: {total_loss:.3f}'
                logger.info(log_str)
                
                ## 写入TensorBoard
                for key in outputs:
                    Ploter.write({
                        f'train/{key}': {'plot': True, 'value': total_loss, 'step': step},
                        'train/epoch': {'plot': True, 'value': epoch, 'step': step},
                    })
            step += 1

        ## 定期保存模型检查点（仅在主进程）
        if cfg.gpu == 0 and (epoch + 1) % cfg.save_model_interval == 0:
            save_path = os.path.join(
                cfg.ckpt_dir, 
                f'model_{epoch + 1}.pth' if cfg.save_model_seperately else 'model.pth'
            )

            save_ckpt(
                model=model, 
                epoch=epoch+1, 
                step=step, 
                path=save_path,
                save_scene_model=True,  # 同时保存场景编码器权重
            )
        

    ## 训练结束，清理资源（仅在主进程）
    if cfg.gpu == 0:
        writer.close()  # 关闭TensorBoard写入器，刷新所有数据到磁盘
        logger.info('End training..')
        


if __name__ == '__main__':
    main()