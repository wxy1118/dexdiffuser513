import os
import sys
import time

# 将当前工作目录加入Python路径，确保模块导入正确
sys.path.append(os.getcwd())

import gc
import yaml
import pickle
import argparse
from loguru import logger

from isaacgym import gymapi, gymutil, gymtorch
import torch
import random
import numpy as np
import pickle as pkl

from tqdm import tqdm

# 导入Inspire手的抓取测试环境（支持力扰动测试）
from envs.tasks.grasp_test_force_inspire import IsaacGraspTestForce_inspire as IsaacGraspTestForce


def set_global_seed(seed: int) -> None:
    """
    设置全局随机种子，确保实验可复现。
    
    配置包括：
    - PyTorch CuDNN后端（禁用benchmark，启用确定性模式）
    - Python random模块
    - NumPy随机数生成器
    - PyTorch CPU和GPU随机数生成器
    
    Args:
        seed (int): 随机种子值
    """
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。
    
    Returns:
        argparse.Namespace: 解析后的参数对象
    """
    parser = argparse.ArgumentParser(description='Test Scripts of Grasp Generation')
    parser.add_argument('--stability_config', type=str,
                        default='envs/tasks/grasp_test_force.yaml',
                        help='stability config file path (YAML format)')
    parser.add_argument('--eval_dir', type=str, required=True,
                        help='evaluation directory path for saving results')
    parser.add_argument('--seed', type=int, default=42,
                        help='random seed for reproducibility')
    parser.add_argument('--device', type=str, default='cuda',
                        help='device to run on (cuda/cpu)')
    parser.add_argument('--onscreen', action='store_true', default=False,
                        help='run simulator with visualization (onscreen rendering)')
    
    return parser.parse_args()



def get_sim_param():
    """
    获取Isaac Gym仿真参数配置。
    
    配置包括物理引擎参数（PhysX）、GPU加速设置、求解器迭代次数等。
    
    Returns:
        gymapi.SimParams: 配置好的仿真参数对象
    """
    # 初始化仿真参数
    sim_params = gymapi.SimParams()
    sim_params.dt = 1. / 60.                    # 仿真时间步长（60Hz）
    sim_params.num_client_threads = 0           # 客户端线程数（0表示自动）
    sim_params.physx.solver_type = 1            # 求解器类型（1 = TGS）
    sim_params.physx.num_position_iterations = 4    # 位置求解迭代次数
    sim_params.physx.num_velocity_iterations = 0    # 速度求解迭代次数
    sim_params.physx.num_threads = 4            # CPU物理线程数
    sim_params.physx.use_gpu = True             # 使用GPU进行物理计算
    sim_params.physx.num_subscenes = 0          # 子场景数量（用于并行）
    sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024  # 最大GPU接触对数
    sim_params.use_gpu_pipeline = True          # 使用GPU管道
    sim_params.physx.use_gpu = True             # PhysX使用GPU
    sim_params.physx.num_threads = 0            # 重置为0（GPU模式不需要）
    return sim_params


def stability_tester(args: argparse.Namespace) -> dict:
    """
    执行抓取稳定性测试（六方向力扰动测试）——Inspire手版本。
    
    与Allegro版本的主要区别：
    1. 使用IsaacGraspTestForce_inspire环境
    2. 修复了原作者的尺度错位Bug（scale_list处理）
    3. 使用Inspire手（12关节）而非Allegro手（16关节）
    4. 物体网格路径固定为meshdata目录
    
    流程：
    1. 加载稳定性测试配置和生成的抓取姿态
    2. 修复尺度列表（如果存在），确保与抓取数量匹配
    3. 为每个物体创建Isaac Gym仿真环境
    4. 执行力扰动测试，统计成功率
    5. 清理资源并保存结果
    
    Args:
        args (argparse.Namespace): 命令行参数
    
    Returns:
        results (dict): 每个物体的测试结果字典 {object_code: [success_list]}
    """
    # 加载稳定性测试YAML配置
    with open(args.stability_config) as f:
        stability_config = yaml.safe_load(f)
    
    sim_params = get_sim_param()
    sim_headless = not args.onscreen  # 是否无头模式（反向解析）

    # 加载生成的抓取结果（pickle格式）
    grasps = pickle.load(open(os.path.join(args.eval_dir, 'res_diffuser.pkl'), 'rb'))

    isaac_env = None  # 仿真环境对象（循环外声明，便于清理）
    results = {}      # 存储测试结果
    across_all_cases = 0   # 总测试案例数
    across_all_succ = 0    # 总成功案例数
    
    # 处理物体缩放比例列表
    # if 'scale_list' in grasps.keys():
    #     # --- 修复原作者的 Scale 错位 Bug ---
    #     # 原Bug：直接使用grasps['scale_list']，但列表长度与抓取数量不匹配
    #     # 修复：根据实际抓取数量重新生成正确的尺度列表
    #     obj_example = list(grasps['sample_qpos'].values())[0]
    #     num_grasps = len(obj_example)  # 通常是 200（10视角 x 20抓取）
    #     grasps_per_scale = num_grasps // 5  # 5个尺度，每个尺度均分
    #     object_scales = []
    #     # 生成与抓取数量匹配的尺度列表（每个尺度重复grasps_per_scale次）
    #     for s in [0.06, 0.08, 0.1, 0.12, 0.15]:
    #         object_scales.extend([s] * grasps_per_scale)
    #     # ----------------------------------
    if 'scale_list' in grasps.keys():
        # 【修改】：抛弃原作者的 5 尺度均分逻辑，统一使用 1.0 的真实物理尺度
        obj_example = list(grasps['sample_qpos'].values())[0]
        num_grasps = len(obj_example)  
        object_scales = [1.0] * num_grasps
        
    else:
        # 如果没有提供缩放列表，默认使用1.0
        obj_example, grasps_example = next(iter(grasps['sample_qpos'].items()))
        object_scales = [1. for _ in range(len(grasps_example))]
    
    # 遍历所有物体进行稳定性测试
    for object_code in tqdm(list(grasps['sample_qpos'].keys())):
        logger.info(f'Stability test for [{object_code}]')
        
        # 获取当前物体的生成抓取姿态
        q_generated = grasps['sample_qpos'][object_code]
        q_generated = torch.tensor(q_generated, device=args.device).to(torch.float32)

        # 创建Isaac Gym仿真环境（Inspire手版本）
        isaac_env = IsaacGraspTestForce(
            stability_config,           # 环境配置
            sim_params,                 # 仿真参数
            gymapi.SIM_PHYSX,           # 物理引擎（PhysX）
            args.device,                # 计算设备
            0,                          # GPU设备ID
            headless=sim_headless,      # 是否无头模式
            init_opt_q=q_generated,     # 初始抓取姿态（优化空间，12关节）
            object_name=object_code,    # 物体名称
            object_scales=object_scales,  # 修复后的物体缩放比例列表
            fix_object=False,           # 不固定物体（允许运动）
            robot='inspire_hand',       # 使用Inspire灵巧手（12关节）
            mesh_path='/home/shu5/wxy/DexDiffuser_inspire5/data/meshdata'  # 物体网格路径
        )
        
        # 执行力扰动测试，返回每个抓取是否成功的布尔数组
        succ_grasp_object = isaac_env.push_object().detach().cpu().numpy()
        results[object_code] = succ_grasp_object.tolist()
        
        # 记录当前物体的成功率
        logger.info(
            f'Success rate of [{object_code}]: {int(succ_grasp_object.sum())} / {int(succ_grasp_object.shape[0])}')
        
        # 累加统计信息
        across_all_succ += int(succ_grasp_object.sum())
        across_all_cases += int(succ_grasp_object.shape[0])
        
        # 清理仿真环境资源（防止内存泄漏）
        if isaac_env is not None:
            del isaac_env
            gc.collect()  # 强制垃圾回收

    # 记录总体成功率
    logger.info(f'**Success Rate** across all objects: {across_all_succ} / {across_all_cases}, '
                f'succ rate: {across_all_succ / across_all_cases}')
    
    # 保存测试结果到pickle文件
    with open(f'{args.eval_dir}/succ.pickle', 'wb') as f:
        pickle.dump(results, f)

    return results


def main() -> None:
    """
    主函数：执行Inspire手抓取稳定性评估流程。
    """
    args = parse_args()
    set_global_seed(args.seed)

    # 额外设置NumPy随机种子（用于某些特定操作）
    np.random.seed(10)

    # 配置日志记录器
    logger.add(args.eval_dir + '/evaluation_right.log')
    logger.info(f'Evaluation directory: {args.eval_dir}')

    logger.info('Start evaluating..')

    start_time = time.time()  # [新增] 记录仿真开始时间

    # 执行稳定性测试
    stability_results = stability_tester(args)

    end_time = time.time()    # [新增] 记录仿真结束时间
    elapsed_time = end_time - start_time  # [新增] 计算耗时

    logger.info('End evaluating..')
    # [新增] 将仿真耗时写入 log
    logger.info(f'Evaluation total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)')


if __name__ == '__main__':
    main()