import os
import torch
import torch.nn as nn
import numpy as np
import trimesh
import pickle
from omegaconf import DictConfig
from plotly import graph_objects as go
from typing import Any
from random import randint

from utils.handmodel import get_handmodel, angle_denormalize, trans_denormalize
from utils.plotly_utils import plot_mesh, plot_point_cloud
from utils.rot6d import rot_to_orthod6d, robust_compute_rotation_matrix_from_ortho6d, random_rot, identity_rot
from tqdm import tqdm
from bps_torch.bps import bps_torch
import numpy as np
import io
from PIL import Image
from loguru import logger

# 加载DexGraspNet测试集物体列表（从文件读取）
with open('dataset/test_split.txt', 'r') as file:
    # Read all lines from the file and store them in a list
    dexgraspnet_test = [line.strip() for line in file]

# 不同数据集支持的物体名称字典
object_name_dict = \
    {
        'multidex':['contactdb+cube_medium', 'contactdb+cell_phone', 'contactdb+rubber_duck',
                    'contactdb+mouse', 'contactdb+piggy_bank', 'contactdb+pyramid_large',
                    'contactdb+camera', 'contactdb+binoculars', 'contactdb+pyramid_small',
                    'contactdb+cube_large', 'contactdb+pyramid_medium', 'contactdb+banana',
                    'contactdb+hammer', 'contactdb+ps_controller', 'contactdb+apple', 'contactdb+alarm_clock'],
        
        'egad':['egad+A0', 'egad+A1', 'egad+A2', 'egad+A3', 'egad+A4', 'egad+A5', 'egad+A6',
                'egad+B0', 'egad+B1', 'egad+B2', 'egad+B3', 'egad+B4', 'egad+B5', 'egad+B6',
                'egad+C0', 'egad+C1', 'egad+C2', 'egad+C3', 'egad+C4', 'egad+C5', 'egad+C6',
                'egad+D0', 'egad+D1', 'egad+D2', 'egad+D3', 'egad+D4', 'egad+D5', 'egad+D6',
                'egad+E0', 'egad+E1', 'egad+E2', 'egad+E3', 'egad+E4', 'egad+E5', 'egad+E6',
                'egad+F0', 'egad+F1', 'egad+F2', 'egad+F3', 'egad+F4', 'egad+F5', 'egad+F6',
                'egad+G0', 'egad+G1', 'egad+G2', 'egad+G3', 'egad+G4', 'egad+G5', 'egad+G6'],

        'dexgraspnet':dexgraspnet_test  # 从文件加载的测试集列表
    }

@torch.no_grad()
class GraspGenURVisualizer():
    """
    抓取生成可视化器：用于DDPM采样、可视化和保存结果。
    
    功能：
    1. 从DDPM模型采样抓取姿态
    2. 支持多种数据集（egad, multidex, dexgraspnet）
    3. 可视化抓取结果（HTML/PNG格式）
    4. 评估采样质量（使用评估器网络）
    5. 保存采样结果到pickle文件
    
    坐标表示：
    - 输出维度21 = 平移3 + 6D旋转6 + 关节角度12
    """
    
    def __init__(self, cfg:DictConfig) -> None:
        """ 
        初始化可视化器。
        
        Args:
            cfg (DictConfig): 可视化器配置，包含：
                - ksample: 采样参数
                - urdf_root: 手部URDF路径
                - robot_name: 机器人类型
                - normalize_x: 是否归一化关节角度
                - normalize_x_trans: 是否归一化平移
        """
        self.cfg = cfg
        self.ksample = cfg.task.visualizer.ksample  # 采样参数k
        
        # 初始化手部模型（用于可视化和反归一化）
        self.hand_model = get_handmodel(batch_size=1, device='cuda', 
                                        urdf_path=cfg.task.dataset.urdf_root, 
                                        robot=cfg.task.dataset.robot_name)

        # 初始化BPS编码器（用于非DexGraspNet数据集的场景编码）
        basis_bps_set = np.load('./models/basis_point_set.npy')
        self.bps = bps_torch(n_bps_points=4096,
                            n_dims=3,
                            custom_basis=basis_bps_set)
        
    def save_res(self, 
                       vis_type, 
                       scene_id, 
                       save_dir, 
                       outputs, 
                       obj_pcd_can, 
                       n_vis,
                       datasetname,
                       cam_view="0"):
        """
        保存可视化结果（HTML或PNG格式）。
        
        Args:
            vis_type (str): 可视化类型 ('html' 或 'png')
            scene_id (str): 场景/物体ID
            save_dir (str): 保存目录
            outputs (tensor): 抓取参数 [N, 21]
            obj_pcd_can (tensor): 物体点云（可选）
            n_vis (int): 可视化样本数量
            datasetname (str): 数据集名称
        """
        if vis_type is not None:
            # 解析场景ID
            scene_dataset, scene_object = scene_id.split('+')
            
            # 加载物体网格（非DexGraspNet数据集）
            if datasetname != 'dexgraspnet':
                mesh_dir = self.cfg.task.dataset.object_root
                mesh_path = os.path.join(mesh_dir, scene_dataset, scene_object, f'{scene_object}.stl')
                obj_mesh = trimesh.load(mesh_path)
            else:
                # DexGraspNet数据集不加载网格（使用BPS特征）
                pass

            # 为每个样本生成可视化
            for i in range(n_vis):
                # 更新手部运动学
                self.hand_model.update_kinematics(q=outputs[i:i + 1, :])
                
                # 构建可视化数据：物体网格 + 手部网格
                vis_data = [plot_mesh(obj_mesh, color='lightblue', opacity=0.5)]
                vis_data += self.hand_model.get_plotly_data(opacity=1.0, color='pink')
                
                # 可选：添加物体点云
                if obj_pcd_can is not None:
                    vis_data += [plot_point_cloud(obj_pcd_can[i].cpu(), color='red')]
                
                # 保存文件
                save_path = os.path.join(save_dir, vis_type, f'{scene_id}+cam{cam_view}+sample-{i}.{vis_type}')
                fig = go.Figure(data=vis_data)
                
                # 可选：隐藏坐标轴
                # fig.update_layout(
                #                 scene = dict(
                #                 xaxis = dict(visible=False),
                #                 yaxis = dict(visible=False),
                #                 zaxis =dict(visible=False)
                #                 )
                #                 )
                
                if vis_type == 'png':
                    fig.write_image(save_path)
                elif vis_type == 'html':
                    fig.write_html(save_path)
    
    @torch.no_grad()
    def sample_grasps(
            self,
            model: torch.nn.Module,
            datasetname: str,  # ['egad', 'contactdb', 'multidex', 'dexgraspnet']
            data_root: str,
            save_dir: str,
            cam_views: list = [0],  # 相机视角列表
            guid_scale: float = None,  # 分类器引导强度（CFG）
            evaluator: torch.nn.Module=None,  # 抓取评估器（可选）
            device: str = 'cuda',
            num_sample:int = 1,  # 每个视角的采样数量
            vis_type:str = 'html'  # 可视化类型
    ) -> None:
        """ 
        主采样方法：从DDPM模型生成抓取姿态并保存结果。
        
        支持两种数据加载模式：
        1. 非DexGraspNet：从pickle加载点云，实时编码BPS
        2. DexGraspNet：从pt文件加载预计算BPS特征，支持多尺度
        
        Args:
            model: DDPM扩散模型
            datasetname: 数据集名称
            data_root: 数据根目录
            save_dir: 结果保存目录
            cam_views: 相机视角索引列表
            guid_scale: 分类器引导尺度（None表示无引导）
            evaluator: 抓取评估器（用于筛选高质量样本）
            device: 计算设备
            num_sample: 每个视角的采样数量
            vis_type: 可视化输出格式（'html', 'png', 或None）
        """
        model.eval()        
        os.makedirs(os.path.join(save_dir, 'html'), exist_ok=True)

        # 加载场景数据
        if datasetname != 'dexgraspnet':
            # 非DexGraspNet：从pickle加载点云数据
            scene_pcds = pickle.load(open(os.path.join(data_root, f'pc_data_{datasetname}.pickle'), 'rb'))
        else:
            # DexGraspNet：从pt文件加载预计算BPS特征
            obj_bps_all = torch.load(f"{data_root}/obj_bps_dist_full_mca.pt")
        
        # 获取物体列表
        n_list = len(object_name_dict[datasetname])
        object_name_list = object_name_dict[datasetname]

        # 初始化结果字典
        res = {'method': 'DexDiffuser',
               'desc': 'grasp generation using DexSampler',
               'sample_qpos': {},
               }
            
        # 配置引导采样参数
        if guid_scale is not None:
            guid_param = {'evaluator': evaluator,
                          'guid_scale': guid_scale}
            logger.info("using guided sampling")
        else:
            guid_param = None
            logger.info("using non-guided sampling")
        
        # ==================== DexGraspNet数据集处理 ====================
        if datasetname == 'dexgraspnet':
            # 验证相机视角数量可被5整除（5个尺度）
            assert abs(len(cam_views)%5)<1e-6  # divisible by 5!
            
            # 计算每个尺度的抓取数量
            num_grasp_per_scale = num_sample * len(cam_views)
            
            # 生成尺度列表（5个尺度，每个重复num_grasp_per_scale次）
            object_scale_grasp = [0.06] * num_grasp_per_scale + \
                                 [0.08] * num_grasp_per_scale + \
                                 [0.1] * num_grasp_per_scale + \
                                 [0.12] * num_grasp_per_scale + \
                                 [0.15] * num_grasp_per_scale
            res['scale_list'] = object_scale_grasp
            object_scale_list = ['0.06', '0.08', '0.1', '0.12', '0.15']
            
            p_success_list = []  # 存储成功率
            
            # 遍历所有物体
            for object_name in tqdm(object_name_list):
                grasp_list = []
                
                # 遍历5个尺度
                for object_scale in object_scale_list:
                    # 每个尺度的相机视角（均分）
                    for cam_view in cam_views[:len(cam_views)//5]:
                        # 加载预计算BPS特征并复制到batch大小
                        obj_bps = obj_bps_all[object_name][object_scale][cam_view].repeat(num_sample, 1)
                        
                        # 构建输入数据
                        data = {'x': torch.randn(num_sample, self.cfg.model.d_x, device=device),  # 噪声输入
                                'obj_bps': obj_bps.to(device),
                                'scene_id': [object_name for i in range(num_sample)],
                        }
                        
                        # 可选：添加点云位置（用于某些模型变体）
                        # if True:
                        #     data['pos'] = scene_pcds[object_name][object_scale][cam_view].unsqueeze(0).repeat(num_sample,1, 1).to(device)
                    
                        # DDPM采样
                        outputs = model.sample(data, k=1, guid_param=guid_param).squeeze(1)[:, -1, :].to(torch.float32)
                        
                        ## 反归一化（将网络输出转换到实际关节角度）
                        if self.cfg.task.dataset.normalize_x:
                            outputs[:, 9:] = angle_denormalize(joint_angle=outputs[:, 9:].to(torch.float32).cpu()).cuda()
                        if self.cfg.task.dataset.normalize_x_trans:
                            outputs[:, :3] = trans_denormalize(global_trans=outputs[:, :3].cpu()).cuda()

                        ## 保存可视化
                        if vis_type is not None:
                            self.save_res(vis_type, object_name, save_dir, outputs, None, num_sample, datasetname)
                        
                        ## 评估成功率（如果提供评估器）
                        if evaluator is not None:
                            data['x_t'] = outputs
                            p_success = evaluator(data)['p_success']
                            p_success_list.append(p_success.detach().cpu().numpy())
                        
                        # 收集结果
                        grasp_list.append(outputs.cpu().detach().numpy())

                # 保存该物体的所有抓取（200个 = 5尺度 x 4视角 x 10采样）
                res['sample_qpos'][object_name] = np.concatenate(grasp_list)
                    
            # 保存所有结果到pickle文件
            pickle.dump(res, open(os.path.join(save_dir, 'res_diffuser.pkl'), 'wb'))


        # ==================== 非DexGraspNet数据集处理 ====================
        else:
            p_success_list = []
            
            # 遍历所有物体
            for object_name in tqdm(object_name_list):
                grasp_list = []
                
                # 遍历所有相机视角
                for cam_view in cam_views:
                    # 加载点云并复制到batch大小
                    obj_pcd_can = torch.from_numpy(scene_pcds['partial_pcs'][object_name][cam_view]).unsqueeze(0).repeat(num_sample, 1, 1)
                    
                    # 构建输入数据
                    # x 是抓取姿态。最开始它是 torch.randn 纯随机生成的噪音（瞎抓）。
                    # d_x 是维度，比如 3平移 + 6旋转 + 16指关节 = 25维。
                    data = {'x': torch.randn(num_sample, self.cfg.model.d_x, device=device),
                            'pos': obj_pcd_can.to(device),  # 点云位置
                            'scene_id': [object_name for i in range(num_sample)],
                            'cam_trans': [None for i in range(num_sample)]}
                    
                    # 实时编码BPS特征
                    data['obj_bps'] = self.bps.encode(obj_pcd_can, feature_type=['dists'])['dists']
                    
                    # DDPM采样  启动了扩散模型的去噪过程
                    outputs = model.sample(data, k=1, guid_param=guid_param).squeeze(1)[:, -1, :].to(torch.float32)
                    
                    ## 反归一化
                    if self.cfg.task.dataset.normalize_x:
                        outputs[:, 9:] = angle_denormalize(joint_angle=outputs[:, 9:].to(torch.float32).cpu()).cuda()
                    if self.cfg.task.dataset.normalize_x_trans:
                        outputs[:, :3] = trans_denormalize(global_trans=outputs[:, :3].cpu()).cuda()

                    ## 保存可视化
                    if vis_type is not None:
                        self.save_res(vis_type, object_name, save_dir, outputs, obj_pcd_can, num_sample, datasetname, cam_view=cam_view)
                    
                    ## 评估成功率  让评估器 evaluator 对刚生成出来的抓取打个分（成功率 p_success）
                    if evaluator is not None:
                        data['x_t'] = outputs
                        p_success = evaluator(data)['p_success']
                        p_success_list.append(p_success.detach().cpu().numpy())
                    
                    # 收集结果
                    grasp_list.append(outputs.cpu().detach().numpy())

                # 保存该物体的所有抓取
                res['sample_qpos'][object_name] = np.concatenate(grasp_list)
            
            # 保存所有结果
            pickle.dump(res, open(os.path.join(save_dir, 'res_diffuser.pkl'), 'wb'))