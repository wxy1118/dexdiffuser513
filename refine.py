import os
import sys
import time

# 将当前工作目录加入Python路径，确保模块导入正确
sys.path.append(os.getcwd())

import pickle
from loguru import logger

import torch
import numpy as np

from models import create_ddpm, create_evaluator
import copy
import argparse
from bps_torch.bps import bps_torch
from utils.utils import load_ckpt
from utils.io import mkdir_if_not_exists
from tqdm import tqdm
from utils.handmodel import angle_denormalize, angle_normalize


class RefineNN:
    '''
    基于采样策略的抓取姿态优化器，使用欧拉角表示而非四元数表示。
    
    核心思想：通过随机扰动+评估器筛选，迭代优化抓取姿态，使其成功率最大化。
    支持三种优化模式：全局优化、局部优化、混合优化。
    
    Attributes:
        grasp_scoring_network: 抓取评估网络（预测成功率）
        batch_max_size: 最大批处理大小
        device: 计算设备（默认cuda:0）
    '''
    
    def __init__(self, grasp_scoring_network, batch_max_size=20):
        """初始化优化器"""
        self.grasp_scoring_network = grasp_scoring_network
        self.batch_max_size = batch_max_size
        self.pc = None
        self.device = torch.device('cuda:0')

    def improve_grasps_sampling_based(self,
                                      pc_with_grasp,
                                      num_refine_steps, 
                                      delta_translation=0.02):
        """
        基于采样的抓取优化（全局+局部联合优化）。
        
        算法流程：
        1. 对当前抓取添加随机扰动（平移+旋转+关节）
        2. 使用评估器计算扰动后的成功率
        3. 根据Metropolis准则接受/拒绝扰动（成功率提升则接受，否则概率接受）
        4. 迭代多次，保留历史最优解
        
        Args:
            pc_with_grasp (dict): 包含物体BPS特征和当前抓取姿态的字典
                - 'x_t': [B, 21] 抓取参数（平移3 + 旋转6D + 关节12）
                - 'obj_bps': [B, 4096] 物体BPS特征
            num_refine_steps (int): 优化迭代次数
            delta_translation (float): 扰动幅度（控制搜索范围）
        
        Returns:
            grasps (np.ndarray): 优化后的抓取姿态 [B, 21]
            last_success (np.ndarray): 最终成功率 [B, 1]
        """
        with torch.no_grad():  # 禁用梯度计算，节省显存
            grasp_seq = []  # 存储每步的抓取姿态历史
            score_seq = []  # 存储每步的成功率历史
            grasps = pc_with_grasp['x_t']  # 当前抓取姿态

            # 评估初始抓取成功率
            last_success = self.grasp_scoring_network(pc_with_grasp)['p_success']

            grasp_seq.append(grasps.cpu().numpy())
            score_seq.append(last_success.cpu().numpy())
            pc_with_newgrasp = copy.deepcopy(pc_with_grasp)  # 深拷贝避免修改原数据

            for _ in range(num_refine_steps):
                # 生成随机扰动：均匀分布在[-delta/2, delta/2]区间
                # 平移扰动（3D）
                delta_t = torch.rand(grasps.shape[0], 3).to(self.device) * delta_translation - delta_translation / 2.
                # 旋转扰动（6D表示）
                delta_r = torch.rand(grasps.shape[0], 6).to(self.device) * delta_translation - delta_translation / 2.
                # 关节扰动（12D，注意：代码中注释写的是16但实际用12）
                delta_theta = torch.rand(grasps.shape[0], 12).to(self.device) * delta_translation - delta_translation / 2.

                # 拼接扰动并应用到当前抓取
                delta = torch.hstack([delta_t, delta_r, delta_theta])
                perturbed_grasp = grasps + delta
                pc_with_newgrasp['x_t'] = perturbed_grasp
                
                # 评估扰动后的抓取
                perturbed_success = self.grasp_scoring_network(pc_with_newgrasp)['p_success']
                
                # Metropolis接受准则：计算成功率提升比例
                ratio = perturbed_success / torch.max(
                    last_success,
                    torch.tensor(0.0001).to(self.device))  # 避免除零
                # 以ratio概率接受新解（若ratio>1则必然接受）
                mask = torch.rand(ratio.shape).to(self.device) <= ratio

                # 更新被接受的样本
                ind = torch.where(mask)[0]
                last_success[ind] = perturbed_success[ind]
                grasps[ind] = perturbed_grasp.data[ind]

                grasp_seq.append(grasps.cpu().numpy())
                score_seq.append(last_success.cpu().numpy())

            # 转换为数组便于后续处理
            grasp_seq = np.array(grasp_seq)
            score_seq = np.array(score_seq)

            # 对每个样本，在历史序列中选择成功率最高的姿态
            ind_list = np.argmax(score_seq, axis=0)
            rows, cols = np.indices(ind_list.shape)
            last_success = score_seq[ind_list, rows, cols]
            grasps = grasp_seq[ind_list, rows].squeeze(axis=1)
            return grasps, last_success

    def improve_grasps_sampling_based_global(self,
                                      pc_with_grasp,
                                      num_refine_steps, delta_translation=0.02):
        """
        全局优化模式：仅优化位姿（平移+旋转），固定关节角度。
        
        适用于粗调阶段，快速搜索最佳的手掌位置和朝向。
        
        Args:
            pc_with_grasp (dict): 输入数据字典
            num_refine_steps (int): 优化迭代次数
            delta_translation (float): 位姿扰动幅度
        
        Returns:
            grasps (np.ndarray): 优化后的抓取姿态 [B, 21]
            last_success (np.ndarray): 最终成功率 [B, 1]
        """
        with torch.no_grad():
            grasp_seq = []
            score_seq = []
            grasps = pc_with_grasp['x_t']

            last_success = self.grasp_scoring_network(pc_with_grasp)['p_success']

            grasp_seq.append(grasps.cpu().numpy())
            score_seq.append(last_success.cpu().numpy())
            pc_with_newgrasp = copy.deepcopy(pc_with_grasp)

            for _ in range(num_refine_steps):
                # 仅对平移和旋转添加扰动，关节保持为零扰动
                delta_t = torch.rand(grasps.shape[0], 3).to(self.device) * delta_translation - delta_translation / 2.
                delta_r = torch.rand(grasps.shape[0], 6).to(self.device) * delta_translation - delta_translation / 2.
                delta_theta = torch.zeros(grasps.shape[0], 12).to(self.device)  # 关节固定

                delta = torch.hstack([delta_t, delta_r, delta_theta])
                perturbed_grasp = grasps + delta
                pc_with_newgrasp['x_t'] = perturbed_grasp
                perturbed_success = self.grasp_scoring_network(pc_with_newgrasp)['p_success']
                ratio = perturbed_success / torch.max(
                    last_success,
                    torch.tensor(0.0001).to(self.device))
                mask = torch.rand(ratio.shape).to(self.device) <= ratio

                ind = torch.where(mask)[0]
                last_success[ind] = perturbed_success[ind]
                grasps[ind] = perturbed_grasp.data[ind]

                grasp_seq.append(grasps.cpu().numpy())
                score_seq.append(last_success.cpu().numpy())

            grasp_seq = np.array(grasp_seq)
            score_seq = np.array(score_seq)

            ind_list = np.argmax(score_seq, axis=0)

            rows, cols = np.indices(ind_list.shape)
            last_success = score_seq[ind_list, rows, cols]
            grasps = grasp_seq[ind_list, rows].squeeze(axis=1)
            return grasps, last_success

    def improve_grasps_sampling_based_local(self,
                                      pc_with_grasp,
                                      num_refine_steps, delta_translation=0.02):
        """
        局部优化模式：仅优化关节角度，固定位姿（平移+旋转）。
        
        适用于精调阶段，在确定位姿后优化手指配置。
        
        Args:
            pc_with_grasp (dict): 输入数据字典
            num_refine_steps (int): 优化迭代次数
            delta_translation (float): 关节扰动幅度
        
        Returns:
            grasps (np.ndarray): 优化后的抓取姿态 [B, 21]
            last_success (np.ndarray): 最终成功率 [B, 1]
        """
        with torch.no_grad():
            grasp_seq = []
            score_seq = []
            grasps = pc_with_grasp['x_t']

            last_success = self.grasp_scoring_network(pc_with_grasp)['p_success']

            grasp_seq.append(grasps.cpu().numpy())
            score_seq.append(last_success.cpu().numpy())
            pc_with_newgrasp = copy.deepcopy(pc_with_grasp)

            for _ in range(num_refine_steps):
                # 位姿固定，仅关节添加扰动
                delta_t = torch.zeros(grasps.shape[0], 3).to(self.device)
                delta_r = torch.zeros(grasps.shape[0], 6).to(self.device)
                delta_theta = torch.rand(grasps.shape[0], 12).to(self.device) * delta_translation - delta_translation / 2.

                delta = torch.hstack([delta_t, delta_r, delta_theta])
                perturbed_grasp = grasps + delta
                pc_with_newgrasp['x_t'] = perturbed_grasp
                perturbed_success = self.grasp_scoring_network(pc_with_newgrasp)['p_success']
                ratio = perturbed_success / torch.max(
                    last_success,
                    torch.tensor(0.0001).to(self.device))
                mask = torch.rand(ratio.shape).to(self.device) <= ratio

                ind = torch.where(mask)[0]
                last_success[ind] = perturbed_success[ind]
                grasps[ind] = perturbed_grasp.data[ind]

                grasp_seq.append(grasps.cpu().numpy())
                score_seq.append(last_success.cpu().numpy())

            grasp_seq = np.array(grasp_seq)
            score_seq = np.array(score_seq)

            ind_list = np.argmax(score_seq, axis=0)

            rows, cols = np.indices(ind_list.shape)
            last_success = score_seq[ind_list, rows, cols]
            grasps = grasp_seq[ind_list, rows].squeeze(axis=1)
            return grasps, last_success


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。
    
    Returns:
        argparse.Namespace: 解析后的参数对象
    """
    parser = argparse.ArgumentParser(description='Test Scripts of Grasp Generation')
    parser.add_argument('--eval_dir', type=str, required=True,
                        help='evaluation directory path for saving results')
    parser.add_argument('--ckpt_evaluator', type=str, default='/home/shu5/wxy/DexDiffuser_inspire5/ckpts/evaluator/model_200.pth',
                        help='path to evaluator checkpoint')
    parser.add_argument('--data_dir', type=str, default='/home/shu5/wxy/DexDiffuser_inspire5/data',
                        help='data directory path')
    parser.add_argument('--seed', type=int, default=42,
                        help='random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='run all on cuda')
    parser.add_argument('--two_stage_refinement', action='store_true', default=False,
                        help='use two-stage refinement (global then local)')
    parser.add_argument('--dataset_name', type=str, default='multidex',
                        help='dataset name (e.g., multidex, dexgraspnet)')
    parser.add_argument('--num_refinement', type=int, default=100,
                        help='number of refinement steps')
    parser.add_argument('--grasp_number_per_object', type=int, default=20,
                        help='number of grasps per object')
    parser.add_argument('--delta_translation', type=float, default=0.001,
                        help='delta for translation/rotation/theta perturbation')

    return parser.parse_args()


def refine_grasp_dexgn(args):
    """
    针对DexGraspNet数据集的抓取优化流程。
    
    特点：使用预计算的BPS特征（按物体名称和尺度组织），支持多尺度评估。
    
    Args:
        args (argparse.Namespace): 命令行参数
    """
    #`args = parse_args()

    # 创建评估器并加载权重
    evaluator = create_evaluator(pos_enc_multires=[10, 4, -1])  # 位置编码：平移10频、旋转4频、关节无
    device = 'cuda:0'
    evaluator.to(device=device)
    evaluator.eval()
    load_ckpt(evaluator, path=args.ckpt_evaluator)

    # 配置参数
    cam_number = 2  # 每个物体的相机视角数
    grasp_number_per_object = args.grasp_number_per_object  # 每视角抓取数
    two_stage_refinement = args.two_stage_refinement  # 是否使用两阶段优化
    num_refinement = args.num_refinement  # 优化步数
    delta_translation = args.delta_translation  # 扰动幅度

    # 输入输出路径设置
    grasp_ori = os.path.join(args.eval_dir, args.dataset_name, 'res_diffuser.pkl')
    grasp_refinement_dir = os.path.join(args.eval_dir, args.dataset_name + f'twostage{two_stage_refinement}_{num_refinement}steps_delta_translation{delta_translation}')
    grasp_refinement_target = os.path.join(grasp_refinement_dir, 'res_diffuser.pkl')
    mkdir_if_not_exists(grasp_refinement_dir)

    # [新增] 将 log 输出到对应的 refine_dir 中
    logger.add(os.path.join(grasp_refinement_dir, 'refine.log'))
    logger.info("Start refinement process...")
    start_time = time.time() # [新增] 记录开始时间

    # 初始化优化器
    refineNN = RefineNN(grasp_scoring_network=evaluator)
    # 加载预计算的物体BPS特征字典（按物体名称->尺度->相机索引组织）
    obj_bps_dict = torch.load(os.path.join(args.data_dir, 'obj_bps_dist_full_mca.pt'))

    # 加载原始抓取结果
    grasp_ori_pkl_all = pickle.load(open(grasp_ori, "rb"))
    grasp_ori_pkl = grasp_ori_pkl_all['sample_qpos']
    object_scale_list = ['1.0']  # 物体尺度列表
    
    
    # 遍历所有物体进行优化
    for object_name in tqdm(grasp_ori_pkl.keys()):
        grasp_grasp_ori = grasp_ori_pkl[object_name]
        
        # 遍历不同尺度
        for i, object_scale in enumerate(object_scale_list):
            for j in range(cam_number):
                pointcloud_id = i * cam_number + j  # 计算全局视角ID
                # 提取当前视角的抓取批次
                grasp_grasp_ori_i = grasp_grasp_ori[pointcloud_id * grasp_number_per_object:(pointcloud_id + 1) * grasp_number_per_object]
                grasp_grasp_ori_i_torch = torch.Tensor(grasp_grasp_ori_i).contiguous().to(device)
                
                # 获取对应物体的BPS特征并复制到批次大小
                obj_bps_i = obj_bps_dict[object_name][object_scale][cam_number]
                obj_bps_i_torch = obj_bps_i.repeat([grasp_number_per_object, 1]).to(device)

                # 数据预处理：对关节角度进行归一化（评估器需要归一化输入）
                angle_norm = angle_normalize(joint_angle=grasp_grasp_ori_i_torch[:, 9:])
                grasp_grasp_ori_i_torch = torch.cat([grasp_grasp_ori_i_torch[:, :9], angle_norm], dim=1)

                # 构建输入数据字典
                data = {'x_t': grasp_grasp_ori_i_torch,
                        'obj_bps': obj_bps_i_torch}
            
                # 执行优化（单阶段或两阶段）
                if not two_stage_refinement:
                    # 单阶段：同时优化位姿和关节
                    grasp_refine, output_succ = refineNN.improve_grasps_sampling_based(data, num_refine_steps=num_refinement, delta_translation=delta_translation)
                else:
                    # 两阶段：先全局优化位姿，再局部优化关节
                    grasp_refine_global, output_succ = refineNN.improve_grasps_sampling_based_global(data, num_refine_steps=num_refinement, delta_translation=delta_translation)
                    data['x_t'] = torch.tensor(grasp_refine_global).cuda()
                    grasp_refine, output_succ = refineNN.improve_grasps_sampling_based_local(data, num_refine_steps=num_refinement, delta_translation=delta_translation)

                # 后处理：反归一化关节角度，恢复原始尺度
                grasp_refine = torch.from_numpy(grasp_refine).cuda()
                angle_denorm = angle_denormalize(joint_angle=grasp_refine[:, 9:])
                grasp_refine = torch.cat([grasp_refine[:, :9], angle_denorm], dim=1)
                grasp_refine = grasp_refine.cpu().numpy()

                # 更新结果字典
                grasp_ori_pkl_all['sample_qpos'][object_name][pointcloud_id * grasp_number_per_object:(pointcloud_id + 1) * grasp_number_per_object] = grasp_refine

    # 保存优化后的结果
    with open(grasp_refinement_target, 'wb') as f:
        pickle.dump(grasp_ori_pkl_all, f, pickle.HIGHEST_PROTOCOL)

        end_time = time.time() # [新增] 记录结束时间
    elapsed_time = end_time - start_time # [新增]
    
    logger.info(f"Done! Refinement results are saved at {grasp_refinement_target}")
    logger.info(f"Refinement total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)") # [新增] 将耗时写入 log



def refine_grasp_else(args):
    """
    针对其他数据集（非DexGraspNet）的抓取优化流程。
    
    特点：实时计算BPS编码，从点云数据生成场景特征。
    
    Args:
        args (argparse.Namespace): 命令行参数
    """
    # 初始化评估器
    evaluator = create_evaluator(pos_enc_multires=[10, 4, -1])
    device = 'cuda:0'
    evaluator.to(device=device)
    evaluator.eval()
    load_ckpt(evaluator, path=args.ckpt_evaluator)

    # 配置参数
    cam_number = 10  # 更多视角（与DexGraspNet不同）
    grasp_number_per_object = args.grasp_number_per_object
    two_stage_refinement = args.two_stage_refinement
    num_refinement = args.num_refinement
    delta_translation = args.delta_translation

    # 路径设置
    grasp_ori = os.path.join(args.eval_dir, args.dataset_name, 'res_diffuser.pkl')
    grasp_refinement_dir = os.path.join(args.eval_dir, args.dataset_name + f'_twostage{two_stage_refinement}_{num_refinement}steps_dt{delta_translation}')
    grasp_refinement_target = os.path.join(grasp_refinement_dir, 'res_diffuser.pkl')
    mkdir_if_not_exists(grasp_refinement_dir)

    # [新增] 配置 logger 文件并记录时间
    logger.add(os.path.join(grasp_refinement_dir, 'refine.log'))
    logger.info("Start refinement process...")
    start_time = time.time() # [新增] 

    # 初始化优化器
    refineNN = RefineNN(grasp_scoring_network=evaluator)
    
    # 加载场景点云数据（部分点云）
    scene_pcds = pickle.load(open(os.path.join(args.data_dir, f'pc_data_{args.dataset_name}.pickle'), 'rb'))['partial_pcs']
    
    # 初始化BPS编码器（使用预定义的基准点集）
    basis_bps_set = np.load('./models/basis_point_set.npy')
    bps = bps_torch(n_bps_points=4096,
                    n_dims=3,
                    custom_basis=basis_bps_set)

    # 加载原始抓取结果
    grasp_ori_pkl_all = pickle.load(open(grasp_ori, "rb"))
    grasp_ori_pkl = grasp_ori_pkl_all['sample_qpos']
    
    # 遍历所有物体进行优化
    for object_name in grasp_ori_pkl.keys():
        grasp_grasp_ori = grasp_ori_pkl[object_name]

        # 遍历所有相机视角
        for pointcloud_id in range(cam_number):
            # 实时编码：从点云计算BPS特征
            obj_pc_i = scene_pcds[object_name][pointcloud_id]
            obj_bps_i = bps.encode(torch.from_numpy(obj_pc_i).unsqueeze(0).to(device), feature_type=['dists'])['dists']

            # 提取当前视角的抓取批次
            grasp_grasp_ori_i = grasp_grasp_ori[pointcloud_id * grasp_number_per_object:(pointcloud_id + 1) * grasp_number_per_object]
            grasp_grasp_ori_i_torch = torch.Tensor(grasp_grasp_ori_i).contiguous().to(device)
            obj_bps_i_torch = obj_bps_i.repeat([grasp_number_per_object, 1]).to(device)

            # 关节角度归一化
            angle_norm = angle_normalize(joint_angle=grasp_grasp_ori_i_torch[:, 9:])
            grasp_grasp_ori_i_torch = torch.cat([grasp_grasp_ori_i_torch[:, :9], angle_norm], dim=1)
            
            # 构建输入数据
            data = {'x_t': grasp_grasp_ori_i_torch,
                    'obj_bps': obj_bps_i_torch}
        
            # 执行优化（单阶段或两阶段）
            if not two_stage_refinement:
                grasp_refine, output_succ = refineNN.improve_grasps_sampling_based(data, num_refine_steps=num_refinement, delta_translation=delta_translation)
            else:
                grasp_refine_global, output_succ = refineNN.improve_grasps_sampling_based_global(data, num_refine_steps=num_refinement, delta_translation=delta_translation)
                data['x_t'] = torch.tensor(grasp_refine_global).cuda()
                grasp_refine, output_succ = refineNN.improve_grasps_sampling_based_local(data, num_refine_steps=num_refinement, delta_translation=delta_translation)

            # 反归一化并保存结果
            grasp_refine = torch.from_numpy(grasp_refine).cuda()
            angle_denorm = angle_denormalize(joint_angle=grasp_refine[:, 9:])
            grasp_refine = torch.cat([grasp_refine[:, :9], angle_denorm], dim=1)
            grasp_refine = grasp_refine.cpu().numpy()

            # 更新结果字典
            grasp_ori_pkl_all['sample_qpos'][object_name][pointcloud_id * grasp_number_per_object:(pointcloud_id + 1) * grasp_number_per_object] = grasp_refine

    # 保存结果
    with open(grasp_refinement_target, 'wb') as f:
        pickle.dump(grasp_ori_pkl_all, f, pickle.HIGHEST_PROTOCOL)

    end_time = time.time() # [新增]
    elapsed_time = end_time - start_time # [新增]
    
    logger.info(f"Done! Refinement results are saved at {grasp_refinement_target}")
    logger.info(f"Refinement total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)") # [新增] 写入耗时
    


def main():
    """
    主函数：根据数据集名称选择对应的优化流程。
    """
    args = parse_args()
    if args.dataset_name == 'dexgraspnet':
        refine_grasp_dexgn(args)  # DexGraspNet数据集（预计算BPS）
    else:
        refine_grasp_else(args)  # 其他数据集（实时BPS编码）


if __name__ == "__main__":
    main()