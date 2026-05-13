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
    抓取生成可视化器（MCA 工业零件版）：用于 DDPM 采样、可视化和保存结果。
    
    修改说明：
    1. 取消了对 5 个尺度的断言限制。
    2. 统一使用 1 比例，不再进行多尺度采样。
    3. 修复了单尺度下的相机视角分配 Bug。
    """
    
    def __init__(self, cfg:DictConfig) -> None:
        self.cfg = cfg
        self.ksample = cfg.task.visualizer.ksample
        
        # 初始化手部模型
        self.hand_model = get_handmodel(batch_size=1, device='cuda', 
                                        urdf_path=cfg.task.dataset.urdf_root, 
                                        robot=cfg.task.dataset.robot_name)

        # 初始化 BPS 编码器
        basis_bps_set = np.load('./models/basis_point_set.npy')
        self.bps = bps_torch(n_bps_points=4096,
                            n_dims=3,
                            custom_basis=basis_bps_set)
        
    def save_res(self, vis_type, scene_id, save_dir, outputs, obj_pcd_can, n_vis, datasetname, cam_view="0"):
        if vis_type is not None:
            scene_dataset, scene_object = scene_id.split('+')
            
            if datasetname != 'dexgraspnet':
                mesh_dir = self.cfg.task.dataset.object_root
                mesh_path = os.path.join(mesh_dir, scene_dataset, scene_object, f'{scene_object}.stl')
                obj_mesh = trimesh.load(mesh_path)
            else:
                # DexGraspNet/MCA 使用预计算特征，此处跳过网格加载逻辑
                pass

            for i in range(n_vis):
                self.hand_model.update_kinematics(q=outputs[i:i + 1, :])
                vis_data = [] # 默认不加载网格，如果需要请在此处添加逻辑
                vis_data += self.hand_model.get_plotly_data(opacity=1.0, color='pink')
                
                if obj_pcd_can is not None:
                    vis_data += [plot_point_cloud(obj_pcd_can[i].cpu(), color='red')]
                
                save_path = os.path.join(save_dir, vis_type, f'{scene_id}+cam{cam_view}+sample-{i}.{vis_type}')
                fig = go.Figure(data=vis_data)
                
                if vis_type == 'png':
                    fig.write_image(save_path)
                elif vis_type == 'html':
                    fig.write_html(save_path)
    
    @torch.no_grad()
    def sample_grasps(self, model, datasetname, data_root, save_dir, cam_views=[0], guid_scale=None, evaluator=None, device='cuda', num_sample=1, vis_type='html') -> None:
        model.eval()        
        os.makedirs(os.path.join(save_dir, 'html'), exist_ok=True)

        if datasetname != 'dexgraspnet':
            scene_pcds = pickle.load(open(os.path.join(data_root, f'pc_data_{datasetname}.pickle'), 'rb'))
        else:
            # 这里的加载路径请确保与你生成 BPS 特征时的文件名一致
            obj_bps_all = torch.load(f"{data_root}/obj_bps_dist_full_mca.pt")
        
        object_name_list = object_name_dict[datasetname]

        res = {'method': 'DexDiffuser',
               'desc': 'grasp generation using DexSampler',
               'sample_qpos': {},
               }
            
        if guid_scale is not None:
            guid_param = {'evaluator': evaluator, 'guid_scale': guid_scale}
            logger.info("using guided sampling")
        else:
            guid_param = None
            logger.info("using non-guided sampling")
        
        # ==================== DexGraspNet/MCA 数据集处理 ====================
        if datasetname == 'dexgraspnet':
            # 【修改 1】：删除了原来的 assert abs(len(cam_views)%5)<1e-6 行
            
            num_grasp_per_scale = num_sample * len(cam_views)
            
            # 【修改 2】：由原来的 5 尺度缩减为单一的 1.0 尺度
            object_scale_grasp = [1.0] * num_grasp_per_scale 
            res['scale_list'] = object_scale_grasp
            
            # 【修改 3】：由原来的 ['0.06', '0.08', '0.1', '0.12', '0.15'] 修改为 ['1.0']
            object_scale_list = ['1.0']
            
            p_success_list = []
            
            for object_name in tqdm(object_name_list):
                grasp_list = []
                for object_scale in object_scale_list:
                    # 【修改 4】：去掉了对视角切分 ([:len(cam_views)//5]) 的限制，直接遍历所有传入视角
                    for cam_view in cam_views:
                        obj_bps = obj_bps_all[object_name][object_scale][cam_view].repeat(num_sample, 1)
                        
                        data = {'x': torch.randn(num_sample, self.cfg.model.d_x, device=device),
                                'obj_bps': obj_bps.to(device),
                                'scene_id': [object_name for i in range(num_sample)],
                        }
                    
                        outputs = model.sample(data, k=1, guid_param=guid_param).squeeze(1)[:, -1, :].to(torch.float32)
                        
                        if self.cfg.task.dataset.normalize_x:
                            outputs[:, 9:] = angle_denormalize(joint_angle=outputs[:, 9:].to(torch.float32).cpu()).cuda()
                        if self.cfg.task.dataset.normalize_x_trans:
                            outputs[:, :3] = trans_denormalize(global_trans=outputs[:, :3].cpu()).cuda()

                        if vis_type is not None:
                            self.save_res(vis_type, object_name, save_dir, outputs, None, num_sample, datasetname, cam_view=cam_view)
                        
                        if evaluator is not None:
                            data['x_t'] = outputs
                            p_success = evaluator(data)['p_success']
                            p_success_list.append(p_success.detach().cpu().numpy())
                        
                        grasp_list.append(outputs.cpu().detach().numpy())

                res['sample_qpos'][object_name] = np.concatenate(grasp_list)
                    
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