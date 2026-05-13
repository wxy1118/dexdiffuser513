# ==========================================================
# 【极其重要】Isaac Gym 必须在 torch 之前导入！
# 否则会导致底层的 CUDA 上下文冲突，引发难以排查的段错误。
# ==========================================================
from isaacgym import gymapi

import os
import sys
import pickle
import yaml
import torch
import numpy as np
import trimesh
from loguru import logger
from hydra import compose, initialize_config_dir

# 将当前工作目录加入系统路径，确保能正确导入自定义模块
sys.path.append(os.getcwd())
import coacd # 导入近似凸分解库 

# 导入 DexDiffuser 相关的深度学习模块
from models import create_ddpm, create_evaluator
from utils.utils import load_ckpt
from refine import RefineNN
from utils.handmodel import angle_denormalize, angle_normalize
from bps_torch.bps import bps_torch

# 导入 Isaac Gym 物理仿真测试环境
from envs.tasks.grasp_test_force_inspire import IsaacGraspTestForce_inspire as IsaacGraspTestForce
from isaac_test_right import get_sim_param

class DexRealSimPipeline:
    """
    实物灵巧手端到端抓取生成与仿真验证流水线 (1.0 真实物理比例专版)
    功能：输入真实扫描的未知物体 3D 模型，输出经过物理引擎验证的高成功率抓取位姿。
    """
    def __init__(self, 
                 base_path="/home/shu5/wxy/DexDiffuser_inspire5",
                 object_folder="live_scan", # 默认接收实时扫描文件夹
                 mesh_scale=1.0,  # 废弃缩放，锁死 1.0 真实比例！
                 num_grasps=200):
        # --- 基础参数配置 ---
        self.base_path = base_path
        self.object_name = object_folder
        self.dataset_name = "real_object"
        self.mesh_scale = mesh_scale # 永远为 1.0
        self.num_grasps = num_grasps # 并行生成的候选抓取数量
        self.device = 'cuda:0'       # 默认使用第一块 GPU
        
        # --- 目录与路径规划 ---
        self.real_object_dir = os.path.join(base_path, "data", self.dataset_name)
        self.coacd_dir = os.path.join(self.real_object_dir, self.object_name, "coacd")
        os.makedirs(self.coacd_dir, exist_ok=True)
        
        # 统一使用 coacd 目录下的 decomposed.obj 作为系统的统一输入
        self.obj_path = os.path.join(self.real_object_dir, self.object_name, "decomposed.obj")
        
        self.eval_dir = os.path.join(base_path, "outputs", "real_test")
        os.makedirs(self.eval_dir, exist_ok=True)
        
        # --- 模型配置与权重加载 (Hydra 动态配置) ---
        config_dir = os.path.join(base_path, 'configs')
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            self.cfg = compose(config_name="default", overrides=[
                "diffuser=ddpm",
                "diffuser.steps=100",
                "model=unet_grasp_bps",
                "task=grasp_gen_ur_dexgn_slurm"
            ])
            
        # 请确认你的实际权重文件名，这里暂时写的是之前你提到的名称
        self.sampler_ckpt = os.path.join(base_path, 'ckpts/sampler/model_1500.pth')   
        self.evaluator_ckpt = os.path.join(base_path, 'ckpts/evaluator/model_200.pth') 

    def step0_process_and_decompose(self):
        """
        步骤 0：几何预处理与物理建模
        包含：去中心化、凸分解 (解决穿模)、动态 URDF 生成 (解决质量与外力失配)
        """
        mesh = trimesh.load(self.obj_path, force='mesh')
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate([g for g in mesh.geometry.values()])
            
        # 1. 计算原始中心，在 1.0 比例下将其移到原点 (去中心化)
        points_original = mesh.sample(4096)
        center_1_0 = points_original.mean(axis=0)
        mesh.vertices -= center_1_0
        
        # 覆写保存居中后的整体模型
        mesh.export(os.path.join(self.coacd_dir, "decomposed.obj"))
        logger.info(f"    -> 原始模型已居中。真实偏移量: {center_1_0}")

        # 2. 动态 CoACD 凸分解
        logger.info("    -> 正在进行精细的动态 CoACD 凸分解...")
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.02) 
        
        # =========================================================
        # 【核心物理修复】：严格模拟多 Link + Fixed Joint 焊接结构
        # =========================================================
        urdf_links = ""
        urdf_joints = ""
        
        for i, (vertices, faces) in enumerate(parts):
            piece_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            piece_filename = f"coacd_convex_piece_{i}.obj"
            piece_mesh.export(os.path.join(self.coacd_dir, piece_filename))
            
            # 【终极修复】：使用 trimesh 原生物理引擎计算真实的质量和惯性！
            # 赋予真实的工业钢材密度 (8000 kg/m³)
            piece_mesh.density = 1000.0 
            
            # 获取计算好的真实质量（设置下限 10 克，防止微小碎片的浮点误差）
            piece_mass = max(piece_mesh.mass, 0.01) 
            
            # 提取真实的质心 (Center of Mass)
            com = piece_mesh.center_mass
            
            # 提取围绕质心的真实惯性张量对角线
            inertia = piece_mesh.moment_inertia
            ixx = max(abs(inertia[0, 0]), 1e-6)
            iyy = max(abs(inertia[1, 1]), 1e-6)
            izz = max(abs(inertia[2, 2]), 1e-6)
            
            link_name = f"link_coacd_convex_piece_{i}"
            urdf_links += f"""
  <link name="{link_name}">
    <inertial>
      <origin xyz="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" rpy="0 0 0"/>
      <mass value="{piece_mass:.5f}"/>
      <inertia ixx="{ixx:.6f}" ixy="0" ixz="0" iyy="{iyy:.6f}" iyz="0" izz="{izz:.6f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{piece_filename}" scale="1.0 1.0 1.0"/></geometry>
      <material name=""><color rgba="0.75 0.75 0.75 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{piece_filename}" scale="1.0 1.0 1.0"/></geometry>
    </collision>
  </link>"""
            
            # 使用固定关节将所有碎片“焊”在第 0 个碎片上，维持整体物理形态
            if i > 0:
                urdf_joints += f"""
  <joint name="joint_piece_{i}" type="fixed">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="link_coacd_convex_piece_0"/>
    <child link="{link_name}"/>
  </joint>"""

        urdf_content = f"""<?xml version="1.0"?>\n<robot name="dynamic_object">\n{urdf_links}\n{urdf_joints}\n</robot>"""
        with open(os.path.join(self.coacd_dir, "coacd.urdf"), "w") as f:
            f.write(urdf_content)
        logger.info(f"    -> 凸分解完成！共切分 {len(parts)} 个独立刚体碎片。")

        # 3. 提取 BPS (Basis Point Set) 特征
        points_torch = torch.from_numpy(mesh.sample(4096)).float().unsqueeze(0).to(self.device)
        basis_bps_set = np.load(os.path.join(self.base_path, 'models/basis_point_set.npy'))
        bps = bps_torch(n_bps_points=4096, n_dims=3, custom_basis=basis_bps_set)
        obj_bps = bps.encode(points_torch, feature_type=['dists'])['dists']
        obj_bps_batch = obj_bps.repeat([self.num_grasps, 1]) 
        
        return center_1_0, obj_bps_batch

    def step1_generate(self, obj_bps_batch):
        """
        步骤 1：使用 DDPM 扩散模型生成初始抓取
        """
        sampler = create_ddpm(self.cfg)
        sampler.to(self.device).eval()
        load_ckpt(sampler, path=self.sampler_ckpt)
        
        with torch.no_grad():
            data = {
                'x': torch.randn(self.num_grasps, self.cfg.model.d_x, device=self.device),
                'obj_bps': obj_bps_batch.to(self.device),
                'scene_id': [self.object_name for _ in range(self.num_grasps)]
            }
            outputs = sampler.sample(data, k=1, guid_param=None)
            
            grasps_ori = outputs.squeeze(1)[:, -1, :].to(torch.float32)
            angle_norm = angle_normalize(joint_angle=grasps_ori[:, 9:])
            grasps_ori_torch = torch.cat([grasps_ori[:, :9], angle_norm], dim=1)
            
        return grasps_ori_torch

    def step2_refine(self, grasps_ori_torch, obj_bps_batch):
        """
        步骤 2：使用 Evaluator 网络对姿态进行评分与微调优化
        """
        evaluator = create_evaluator(self.cfg, pos_enc_multires=[10, 4, -1])
        evaluator.to(self.device).eval()
        load_ckpt(evaluator, path=self.evaluator_ckpt)
        
        refineNN = RefineNN(grasp_scoring_network=evaluator)
        data_for_refine = {'x_t': grasps_ori_torch, 'obj_bps': obj_bps_batch}
        
        grasps_refine_np, _ = refineNN.improve_grasps_sampling_based(
            data_for_refine, num_refine_steps=100, delta_translation=0.001
        )
        
        grasps_refine = torch.from_numpy(grasps_refine_np).to(self.device)
        angle_denorm = angle_denormalize(joint_angle=grasps_refine[:, 9:])
        grasps_refine_torch = torch.cat([grasps_refine[:, :9], angle_denorm], dim=1)
        
        return grasps_refine_torch

    def step3_validate(self, grasps_tensor, center_offset):
        """
        步骤 3：Isaac Gym 物理仿真严苛验证与现实坐标轴还原
        """
        with open(os.path.join(self.base_path, 'envs/tasks/grasp_test_force.yaml')) as f:
            stability_config = yaml.safe_load(f)
        sim_params = get_sim_param()

        isaac_env = IsaacGraspTestForce(
            stability_config, sim_params, gymapi.SIM_PHYSX, self.device, 0, 
            headless=False,
            init_opt_q=grasps_tensor, 
            object_name=self.object_name, 
            object_scales=[1.0] * self.num_grasps, # <--- 锁死 1.0
            fix_object=False, robot='inspire_hand', mesh_path=self.real_object_dir 
        )

        succ_grasp_np = isaac_env.push_object().detach().cpu().numpy()
        success_rate = int(succ_grasp_np.sum())
        logger.info(f"    -> 物理引擎仿真测试完成。抓取成功率: {success_rate} / {self.num_grasps}")

        successful_grasps = grasps_tensor.cpu().numpy()[succ_grasp_np == 1]
        
        if len(successful_grasps) > 0:
            # 还原坐标系
            successful_grasps[:, :3] = successful_grasps[:, :3] + center_offset.tolist()
            logger.info("    -> 已将存活抓取的平移坐标还原至实物相机原始坐标系。")

        output_file = os.path.join(self.eval_dir, f'sim_validated_grasps_{self.object_name}.pkl')
        with open(output_file, 'wb') as f:
            pickle.dump({
                'object_name': self.object_name,
                'mesh_scale': 1.0,
                'center_offset': center_offset.tolist(),
                'successful_grasps': successful_grasps
            }, f)
            
        return output_file, success_rate

    def run(self):
        logger.info(f"🚀 [START] 全自动实物部署抓取流水线启动 (正在处理: {self.object_name})")
        center_offset, obj_bps_batch = self.step0_process_and_decompose()
        grasps_ori_torch = self.step1_generate(obj_bps_batch)
        grasps_refine_torch = self.step2_refine(grasps_ori_torch, obj_bps_batch)
        out_file, success = self.step3_validate(grasps_refine_torch, center_offset)
        logger.success(f"🏁 流水线完美收官！获得 {success} 个物理稳定抓取。真机部署数据保存在: {out_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, default="live_scan", help="要处理的物体文件夹名")
    args = parser.parse_args()
    
    pipeline = DexRealSimPipeline(object_folder=args.folder, num_grasps=200)
    pipeline.run()