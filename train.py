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
from models import create_ddpm, create_evaluator, create_visualizer
from dataset import create_dataset_sampler, create_dataset_evaluator, collate_fn_general


def train(cfg) -> None:
    """ 
    训练入口函数，支持两种训练模式：
    1. Sampler训练:训练DDPM扩散模型用于生成抓取姿态
    2. Evaluator训练:训练评估器模型用于预测抓取成功率

    Args:
        cfg: Hydra配置字典,包含模型、数据集、训练参数等
    """
    # 设置计算设备（GPU或CPU）
    if cfg.gpu is not None:
        device = f'cuda:{cfg.gpu}'
    else:
        device = 'cpu'

    # 根据数据集类型创建对应的数据集和模型
    if cfg.task.dataset.name == 'MultidexSamplerAllegro' or cfg.task.dataset.name == 'DexGraspNetSamplerAllegro' or cfg.task.dataset.name == 'DexGraspNetSamplerInspire':
        # 模式1：训练抓取采样器（生成模型）
        datasets = {
            'train': create_dataset_sampler(cfg, 'train'),
        }
        model = create_ddpm(cfg)   # 创建DDPM扩散模型


        logger.info('training sampler!!!')
        # 如果需要可视化，创建测试数据集
        if cfg.task.visualizer.visualize:
            datasets['test_for_vis'] = create_dataset_sampler(cfg, 'test')
        
    elif cfg.task.dataset.name == 'MultiDexEvaluatorDataset' or cfg.task.dataset.name == 'DexGraspNetEvaluatorDataset':
        # 模式2：训练抓取评估器（判别模型）
        datasets = {
            'train': create_dataset_evaluator(cfg, 'train'),
        }
        pos_enc_multires = cfg.task.pos_enc_multires  # 位置编码的多分辨率参数
        logger.info(f'pos_enc_multires: {pos_enc_multires}')
        model = create_evaluator(cfg, pos_enc_multires=pos_enc_multires)  # 创建评估器模型
        logger.info('training evaluator!!!')
    
    # 将模型移至指定设备并设置为训练模式
    model.to(device=device)
    model.train()

    # 记录各数据集大小
    for subset, dataset in datasets.items():
        logger.info(f'Load {subset} dataset size: {len(dataset)}')
    
    collate_fn = collate_fn_general  # 通用的数据批次处理函数
    
    # 创建训练数据加载器
    dataloaders = {
        'train': datasets['train'].get_dataloader(
            batch_size=cfg.task.train.batch_size,
            collate_fn=collate_fn,
            num_workers=cfg.task.train.num_workers,
            pin_memory=True,  # 使用锁页内存加速GPU数据传输
            shuffle=True,  # 训练时打乱数据
        ),
    }
    
    # 如果存在可视化测试集，创建对应的数据加载器
    if 'test_for_vis' in datasets:
        dataloaders['test_for_vis'] = datasets['test_for_vis'].get_dataloader(
            batch_size=cfg.task.test.batch_size,
            collate_fn=collate_fn,
            num_workers=cfg.task.test.num_workers,
            pin_memory=True,
            shuffle=True,
        )
    
    # 收集所有需要优化的参数
    params = []
    nparams = []  # 记录各参数的元素数量
    for n, p in model.named_parameters():
        if p.requires_grad:
            params.append(p)
            nparams.append(p.nelement())
            # logger.info(f'add {n} {p.shape} for optimization')
    
    # 创建优化器（默认使用Adam）
    params_group = [
        {'params': params, 'lr': cfg.task.lr},
    ]
    optimizer = torch.optim.Adam(params_group)
    logger.info(f'{len(params)} parameters for optimization.')
    logger.info(f'total model size is {sum(nparams)}.')

    ## 如果配置为训练过程中可视化，创建可视化器
    if cfg.task.visualizer.visualize:
        visualizer = create_visualizer(cfg)
    
    ## 开始训练循环
    step = 0  # 全局步数计数器
    for epoch in range(0, cfg.task.train.num_epochs):

        # =================== 【新增打印信息】 ===================
        # 打印 DataLoader 的大小（即一共有多少个 Batch）
        logger.info(f"Train DataLoader size (Number of Batches): {len(dataloaders['train'])}")
        # （可选）再次确认 Dataset 的总样本数，并计算 Batch Size
        logger.info(f"Total Samples: {len(datasets['train'])}, Batch Size: {cfg.task.train.batch_size}")
        # ========================================================
        # 遍历训练数据批次
        for it, data in enumerate(dataloaders['train']):
            # 将数据张量移至指定设备
            for key in data:
                if torch.is_tensor(data[key]):
                    data[key] = data[key].to(device)

            # 标准训练步骤：清零梯度 -> 前向传播 -> 反向传播 -> 更新参数
            optimizer.zero_grad()
            data['epoch'] = epoch  # 将当前epoch信息传入模型（可能用于学习率调度等）
            outputs = model(data)  # 模型前向传播
            loss = outputs['loss'].mean()  # 计算平均损失
            loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 更新模型参数
            
            ## 定期记录训练日志和TensorBoard
            if (step + 1) % cfg.task.train.log_step == 0:
                total_loss = loss
                log_str = f'[TRAIN] ==> Epoch: {epoch+1:3d} | Iter: {it+1:5d} | Step: {step+1:7d} | Loss: {total_loss:.3f}'
                logger.info(log_str)
                # 将训练指标写入TensorBoard
                for key in outputs:
                    Ploter.write({
                        f'train/{key}': {'plot': True, 'value': total_loss, 'step': step},
                        'train/epoch': {'plot': True, 'value': epoch, 'step': step},
                    })
            step += 1

        ## 定期保存模型检查点
        if (epoch + 1) % cfg.save_model_interval == 0:
            save_path = os.path.join(
                cfg.ckpt_dir, 
                f'model_{epoch + 1}.pth' if cfg.save_model_seperately else 'model.pth'
            )

            save_ckpt(
                model=model, epoch=epoch+1, step=step, path=save_path,
                save_scene_model=True,
            )
        
        ## 定期执行可视化评估
        if cfg.task.visualizer.visualize and (epoch + 1) % cfg.task.visualizer.interval == 0:
            img_list = visualizer.evaluate(model, dataloaders['test_for_vis'])
            Ploter.add_image('test/vis', img_list, step)
        



@hydra.main(version_base=None, config_path="./configs", config_name="default")
def main(cfg: DictConfig) -> None:
    """
    主入口函数，由Hydra装饰器管理配置。
    负责初始化日志、目录和TensorBoard，然后启动训练。
    """

    # 检测是否在SLURM集群环境中运行
    if os.environ.get('SLURM') is not None:
        cfg.slurm = True  # 更新配置标记
        logger.remove(handler_id=0)  # 移除默认的日志处理器
        
    # 添加日志文件输出
    logger.add(cfg.exp_dir + '/runtime.log')

    # 创建必要的输出目录
    mkdir_if_not_exists(cfg.tb_dir)      # TensorBoard日志目录
    mkdir_if_not_exists(cfg.vis_dir)     # 可视化结果目录
    mkdir_if_not_exists(cfg.ckpt_dir)    # 模型检查点目录

    # 初始化TensorBoard写入器
    writer = SummaryWriter(log_dir=cfg.tb_dir)
    Ploter.setWriter(writer)

    ## 开始训练流程
    logger.info('Configuration: \n' + OmegaConf.to_yaml(cfg))
    logger.info('Begin training..')

    train(cfg)  # 调用训练函数

    ## 训练结束，清理资源
    writer.close()  # 关闭TensorBoard写入器，确保数据写入磁盘
    logger.info('End training..')

if __name__ == '__main__':
    main()