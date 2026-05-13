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

# 导入 DexDiffuser 相关模块
from models import create_ddpm, create_evaluator
from utils.utils import load_ckpt
from refine import RefineNN
from utils.handmodel import angle_denormalize, angle_normalize
from bps_torch.bps import bps_torch

# 导入 Isaac Gym 相关模块

from envs.tasks.grasp_test_force_inspire import IsaacGraspTestForce_inspire as IsaacGraspTestForce
from isaac_test_right import get_sim_param

class DexRealObjectPipeline:
    def __init__(self, 
                 base_path="/home/shu5/wxy/DexDiffuser_inspire5", # 根据你的实际路径调整
                 object_folder="mujoco-5_HTP",
                 mesh_scale=1.0,  # 极其重要：如果实物模型单位是毫米(mm)，请设为 0.001
                 num_grasps=20):
        self.base_path = base_path
        self.object_name = object_folder
        self.dataset_name = "real_object"
        self.mesh_scale = mesh_scale
        self.num_grasps = num_grasps
        self.device = 'cuda:0'
        
        # 路径配置
        self.real_object_dir = os.path.join(base_path, "data", self.dataset_name)
        self.obj_path = os.path.join(self.real_object_dir, self.object_name, "coacd","decomposed.obj")
        self.eval_dir = os.path.join(base_path, "outputs", "real_test")
        os.makedirs(self.eval_dir, exist_ok=True)
        
        # 配置系统与模型路径
        config_dir = os.path.join(base_path, 'configs')
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            self.cfg = compose(config_name="default", overrides=[
                "diffuser=ddpm",
                "diffuser.steps=100",
                "model=unet_grasp_bps",
                "task=grasp_gen_ur_dexgn_slurm"
            ])
        self.sampler_ckpt = os.path.join(base_path, 'ckpts/sampler/model_1500.pth')      # 请确保此文件存在
        self.evaluator_ckpt = os.path.join(base_path, 'ckpts/evaluator/model_200.pth') # 请确保此文件存在

    def step0_process_mesh(self):
        mesh = trimesh.load(self.obj_path)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
            
        # 1. 尺寸缩放对齐
        mesh.apply_scale(self.mesh_scale)
        logger.info(f"    -> 已应用模型缩放: x {self.mesh_scale}")

        # 2. 采样与去中心化
        points = mesh.sample(4096)
        center = points.mean(axis=0)
        points_centered = points - center # 将点云平移到原点
        logger.info(f"    -> 点云已归零。记录原始偏移量: {center}")

        points_torch = torch.from_numpy(points_centered).float().unsqueeze(0).to(self.device)

        # 3. 提取 BPS 特征
        basis_bps_set = np.load(os.path.join(self.base_path, 'models/basis_point_set.npy'))
        bps = bps_torch(n_bps_points=4096, n_dims=3, custom_basis=basis_bps_set)
        obj_bps = bps.encode(points_torch, feature_type=['dists'])['dists']
        
        # 扩展到指定的 batch size
        obj_bps_batch = obj_bps.repeat([self.num_grasps, 1])
        
        return center, obj_bps_batch

    def step1_generate(self, obj_bps_batch):
        sampler = create_ddpm(self.cfg)
        sampler.to(self.device).eval()
        
        if not os.path.exists(self.sampler_ckpt):
            raise FileNotFoundError(f"找不到 Sampler 权重: {self.sampler_ckpt}")
        load_ckpt(sampler, path=self.sampler_ckpt)

        with torch.no_grad():
            # ==========================================
            # 严格对齐原作者的输入格式: 构造 data 字典
            # ==========================================
            data = {
                'x': torch.randn(self.num_grasps, self.cfg.model.d_x, device=self.device), # 提前初始化高斯噪声
                'obj_bps': obj_bps_batch.to(self.device),
                'scene_id': [self.object_name for _ in range(self.num_grasps)]
            }
            
            # 执行采样 (k=1代表每个条件采1个样本)
            outputs = sampler.sample(data, k=1, guid_param=None)
            
            # outputs 形状为 <B, k, T+1, d_x>，我们需要 squeeze 掉 k 维度，并取最后一个时间步 [-1]
            grasps_ori = outputs.squeeze(1)[:, -1, :].to(torch.float32)
            
            # 关节角度归一化 (保持不变)
            angle_norm = angle_normalize(joint_angle=grasps_ori[:, 9:])
            grasps_ori_torch = torch.cat([grasps_ori[:, :9], angle_norm], dim=1)
            
        return grasps_ori_torch

    def step2_refine(self, grasps_ori_torch, obj_bps_batch):
        evaluator = create_evaluator(self.cfg, pos_enc_multires=[10, 4, -1])
        evaluator.to(self.device).eval()
        
        if not os.path.exists(self.evaluator_ckpt):
            raise FileNotFoundError(f"找不到 Evaluator 权重: {self.evaluator_ckpt}")
        load_ckpt(evaluator, path=self.evaluator_ckpt)

        refineNN = RefineNN(grasp_scoring_network=evaluator)
        data_for_refine = {'x_t': grasps_ori_torch, 'obj_bps': obj_bps_batch}

        grasps_refine_np, success_scores = refineNN.improve_grasps_sampling_based(
            data_for_refine, 
            num_refine_steps=100, 
            delta_translation=0.001
        )
        
        grasps_refine = torch.from_numpy(grasps_refine_np).to(self.device)
        angle_denorm = angle_denormalize(joint_angle=grasps_refine[:, 9:])
        grasps_refine_torch = torch.cat([grasps_refine[:, :9], angle_denorm], dim=1)
        
        return grasps_refine_torch

    def step3_validate(self, grasps_tensor, center_offset):
        # 【核心逻辑】：将去中心化减去的 offset 加回来，防止在物理环境抓空气
        center_tensor = torch.tensor(center_offset, dtype=torch.float32, device=self.device)
        grasps_tensor[:, :3] += center_tensor
        logger.info("    -> 已将真实物理偏移量补偿回抓取平移坐标中。")

        with open(os.path.join(self.base_path, 'envs/tasks/grasp_test_force.yaml')) as f:
            stability_config = yaml.safe_load(f)
        sim_params = get_sim_param()

        isaac_env = IsaacGraspTestForce(
            stability_config, 
            sim_params, 
            gymapi.SIM_PHYSX,
            self.device, 
            0, 
            headless=False, # 设为 True 后台运行仿真
            init_opt_q=grasps_tensor,
            object_name=self.object_name, 
            object_scales=[self.mesh_scale] * self.num_grasps,
            fix_object=False,
            robot='inspire_hand',
            mesh_path=self.real_object_dir 
        )

        succ_grasp_np = isaac_env.push_object().detach().cpu().numpy()
        success_rate = int(succ_grasp_np.sum())
        logger.info(f"    -> 仿真测试完成。该物体抓取成功率: {success_rate} / {self.num_grasps}")

        successful_grasps = grasps_tensor.cpu().numpy()[succ_grasp_np == 1]
        
        output_file = os.path.join(self.eval_dir, 'final_validated_grasps.pkl')
        with open(output_file, 'wb') as f:
            pickle.dump({
                'object_name': self.object_name,
                'mesh_scale': self.mesh_scale,
                'center_offset': center_offset.tolist(),
                'successful_grasps': successful_grasps
            }, f)
        
        return output_file, success_rate

    def run(self):
        try:
            logger.info("==================================================")
            logger.info("🚀 [START] DexDiffuser 实物端到端抓取生成流水线启动")
            logger.info("==================================================")

            # --- Step 0 ---
            logger.info("\n▶ [步骤 0] 开始：加载实物点云预处理 (缩放、去中心化、BPS特征提取)")
            center_offset, obj_bps_batch = self.step0_process_mesh()
            logger.success("✔ [步骤 0] 完成：点云与特征处理成功")

            # --- Step 1 ---
            logger.info("\n▶ [步骤 1] 开始：使用扩散模型(Sampler)生成初始抓取")
            grasps_ori_torch = self.step1_generate(obj_bps_batch)
            logger.success("✔ [步骤 1] 完成：DDPM 生成初始位姿完毕")
            
            # --- Step 2 ---
            logger.info("\n▶ [步骤 2] 开始：使用评估器(Evaluator)打分并进行100步微调优化")
            grasps_refine_torch = self.step2_refine(grasps_ori_torch, obj_bps_batch)
            logger.success("✔ [步骤 2] 完成：姿态微调优化完毕")
            
            # --- Step 3 ---
            logger.info("\n▶ [步骤 3] 开始：启动 Isaac Gym 物理仿真进行鲁棒性验证")
            out_file, success = self.step3_validate(grasps_refine_torch, center_offset)
            logger.success("✔ [步骤 3] 完成：物理验证结束")
            
            logger.info("==================================================")
            logger.success(f"🏁 流水线完美收官！共获得 {success} 个可用于实物的物理稳定抓取。")
            logger.success(f"📁 最终结果保存在: {out_file}")
            logger.info("==================================================")
            
        except Exception as e:
            logger.error(f"❌ 流水线在执行过程中发生中断: {e}")
            raise e  # 抛出具体的报错栈，方便看清是哪行代码引起

if __name__ == "__main__":
    # 使用时，直接运行 python run_full_pipeline.py 即可
    pipeline = DexRealObjectPipeline(
        object_folder="mujoco-5_HTP",
        mesh_scale=0.06,  # 如果模型本身单位是毫米，改为 0.001
        num_grasps=200
    )
    pipeline.run()