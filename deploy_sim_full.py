# ==========================================================
# 【极其重要】Isaac Gym 必须在 torch 之前导入！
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

sys.path.append(os.getcwd())
import coacd # 导入凸分解库

# 导入 DexDiffuser 相关模块
from models import create_ddpm, create_evaluator
from utils.utils import load_ckpt
from refine import RefineNN
from utils.handmodel import angle_denormalize, angle_normalize
from bps_torch.bps import bps_torch
from envs.tasks.grasp_test_force_inspire import IsaacGraspTestForce_inspire as IsaacGraspTestForce
from isaac_test_right import get_sim_param

class DexRealSimPipeline:
    def __init__(self, 
                 base_path="/home/shu5/wxy/DexDiffuser_inspire5", 
                 object_folder="mujoco-5_HTP",
                 mesh_scale=0.06,  
                 num_grasps=200):
        self.base_path = base_path
        self.object_name = object_folder
        self.dataset_name = "real_object"
        self.mesh_scale = mesh_scale
        self.num_grasps = num_grasps
        self.device = 'cuda:0'
        
        self.real_object_dir = os.path.join(base_path, "data", self.dataset_name)
        self.coacd_dir = os.path.join(self.real_object_dir, self.object_name, "coacd")
        os.makedirs(self.coacd_dir, exist_ok=True)
        # 读取根目录下的原始文件
        self.obj_path = os.path.join(self.real_object_dir, self.object_name, "decomposed.obj")
        
        self.eval_dir = os.path.join(base_path, "outputs", "real_test")
        os.makedirs(self.eval_dir, exist_ok=True)
        
        config_dir = os.path.join(base_path, 'configs')
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            self.cfg = compose(config_name="default", overrides=[
                "diffuser=ddpm",
                "diffuser.steps=100",
                "model=unet_grasp_bps",
                "task=grasp_gen_ur_dexgn_slurm"
            ])
            
        self.sampler_ckpt = os.path.join(base_path, 'ckpts/sampler/model_1500.pth')      
        self.evaluator_ckpt = os.path.join(base_path, 'ckpts/evaluator/model_200.pth') 

    def step0_process_and_decompose(self):
        mesh = trimesh.load(self.obj_path)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
            
        # 1. 计算原始中心，在 1.0 比例下将其移到原点
        points_original = mesh.sample(4096)
        center_1_0 = points_original.mean(axis=0)
        mesh.vertices -= center_1_0
        
        # 覆写保存居中后的整体模型
        mesh.export(os.path.join(self.coacd_dir, "decomposed.obj"))
        logger.info(f"    -> 原始模型已居中。真实偏移量: {center_1_0}")

        # 2. 动态凸分解
        logger.info("    -> 正在进行精细的动态 CoACD 凸分解...")
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.02) 
        
        # =========================================================
        # 【核心修复】：严格模拟官方的多 Link + Fixed Joint 焊接结构
        # =========================================================
        urdf_links = ""
        urdf_joints = ""
        mass_per_piece =3000 / max(1, len(parts)) # 将 0.1kg 的总质量均分给各个碎片
        
        for i, (vertices, faces) in enumerate(parts):
                piece_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
                piece_filename = f"coacd_convex_piece_{i}.obj"
                piece_mesh.export(os.path.join(self.coacd_dir, piece_filename))
                
                # 动态计算每个碎片的体积，并乘以默认密度(1000 kg/m³)。如果出现负体积取绝对值。
                # 这完美复原了原版 URDF 缺少 mass 标签时 Isaac Gym 的隐式计算结果
                piece_mass = max(abs(piece_mesh.volume) * 1000.0, 1.0)
                
                link_name = f"link_coacd_convex_piece_{i}"
                urdf_links += f"""
  <link name="{link_name}">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{piece_mass:.5f}"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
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
        logger.info(f"    -> 凸分解完成！共切分 {len(parts)} 个独立刚体碎片，焊接 URDF 已生成。")

        # 3. 内存中对点云应用 mesh_scale，提取 AI 需要的特征
        points_centered = mesh.sample(4096)
        points_scaled = points_centered * self.mesh_scale 
        
        points_torch = torch.from_numpy(points_scaled).float().unsqueeze(0).to(self.device)
        basis_bps_set = np.load(os.path.join(self.base_path, 'models/basis_point_set.npy'))
        bps = bps_torch(n_bps_points=4096, n_dims=3, custom_basis=basis_bps_set)
        obj_bps = bps.encode(points_torch, feature_type=['dists'])['dists']
        obj_bps_batch = obj_bps.repeat([self.num_grasps, 1])
        
        return center_1_0, obj_bps_batch

    def step1_generate(self, obj_bps_batch):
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
        evaluator = create_evaluator(self.cfg, pos_enc_multires=[10, 4, -1])
        evaluator.to(self.device).eval()
        load_ckpt(evaluator, path=self.evaluator_ckpt)
        refineNN = RefineNN(grasp_scoring_network=evaluator)
        data_for_refine = {'x_t': grasps_ori_torch, 'obj_bps': obj_bps_batch}
        grasps_refine_np, _ = refineNN.improve_grasps_sampling_based(data_for_refine, num_refine_steps=100, delta_translation=0.001)
        grasps_refine = torch.from_numpy(grasps_refine_np).to(self.device)
        angle_denorm = angle_denormalize(joint_angle=grasps_refine[:, 9:])
        grasps_refine_torch = torch.cat([grasps_refine[:, :9], angle_denorm], dim=1)
        return grasps_refine_torch

    def step3_validate(self, grasps_tensor, center_offset):
        with open(os.path.join(self.base_path, 'envs/tasks/grasp_test_force.yaml')) as f:
            stability_config = yaml.safe_load(f)
        sim_params = get_sim_param()

        # 将 object_scales 正确传给 IsaacGym，让引擎去处理容差
        isaac_env = IsaacGraspTestForce(
            stability_config, sim_params, gymapi.SIM_PHYSX, self.device, 0, 
            headless=False,
            init_opt_q=grasps_tensor, 
            object_name=self.object_name, 
            object_scales=[self.mesh_scale] * self.num_grasps, # <--- 核心修复
            fix_object=False, robot='inspire_hand', mesh_path=self.real_object_dir 
        )

        succ_grasp_np = isaac_env.push_object().detach().cpu().numpy()
        success_rate = int(succ_grasp_np.sum())
        logger.info(f"    -> 物理引擎仿真测试完成。抓取成功率: {success_rate} / {self.num_grasps}")

        successful_grasps = grasps_tensor.cpu().numpy()[succ_grasp_np == 1]
        
        # ==========================================
        # 极度实用的工程优化：将坐标逆推回真实世界尺度
        # ==========================================
        if len(successful_grasps) > 0:
            # 1. 除以 mesh_scale 撤销网络缩放； 2. 加回中心偏移量
            # 这样输出的文件，直接对应你的实物相机原始坐标系！
            successful_grasps[:, :3] = (successful_grasps[:, :3] / self.mesh_scale) + center_offset.tolist()
            logger.info("    -> 已将存活抓取的坐标转换回真实世界原始相机坐标系。")

        output_file = os.path.join(self.eval_dir, 'sim_validated_grasps.pkl')
        with open(output_file, 'wb') as f:
            pickle.dump({
                'object_name': self.object_name,
                'mesh_scale': self.mesh_scale,
                'center_offset': center_offset.tolist(),
                'successful_grasps': successful_grasps
            }, f)
        return output_file, success_rate

    def run(self):
        logger.info("🚀 [START] 全自动仿真验证流水线启动 (动态 CoACD 模式)")
        center_offset, obj_bps_batch = self.step0_process_and_decompose()
        grasps_ori_torch = self.step1_generate(obj_bps_batch)
        grasps_refine_torch = self.step2_refine(grasps_ori_torch, obj_bps_batch)
        out_file, success = self.step3_validate(grasps_refine_torch, center_offset)
        logger.success(f"🏁 流水线完美收官！获得 {success} 个物理稳定抓取。结果保存在: {out_file}")

if __name__ == "__main__":
    pipeline = DexRealSimPipeline(mesh_scale=0.06, num_grasps=200)
    pipeline.run()