import os
from requests import get
from isaacgym import gymutil, gymtorch, gymapi
from isaacgym.torch_utils import *
import numpy as np
from random import shuffle, randint
import yaml
from envs.base_task import BaseTask
from tqdm import tqdm
# import ipdb
from scipy.spatial.transform import Rotation as R
import copy
import numpy as np
import math
import functools
from typing import Optional
from envs.tasks.utils.angle import r2euler
import torch
import transforms3d
from utils.handmodel import get_handmodel
import torch.nn.functional as F
import trimesh as tm
import time
from math import pi
import pdb



class IsaacGraspTestForce_inspire(BaseTask):
    """
    Isaac Gym仿真环境：用于测试Inspire机械手抓取稳定性（力扰动测试）。
    
    与Allegro版本的主要区别：
    1. 支持Inspire灵巧手（5指12关节：拇指4关节+四指各2关节）
    2. 关节映射关系不同（Inspire的URDF关节顺序与优化空间不同）
    3. 禁用VHACD凸分解（asset_options.vhacd_enabled = False）
    4. 使用特定的关节刚度/阻尼参数锁定关节
    
    坐标系说明：
    - 优化空间（opt）：使用6D旋转表示 + 12关节角度（AI模型输出）
    - 仿真空间（sim）：使用欧拉角 + 16关节角度（Isaac Gym内部顺序，含虚拟关节）
    """

    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless,
                 init_opt_q: torch.tensor, object_name: str, object_scales=None,
                 agent_index=[[[0, 1, 2, 3, 4, 5]], [[0, 1, 2, 3, 4, 5]]],
                 fix_object=False, robot='allegro', mesh_path='mesh_path'):
        """
        初始化Inspire手仿真环境。
        
        Args:
            cfg: 环境配置字典
            sim_params: 仿真物理参数
            physics_engine: 物理引擎类型
            device_type: 设备类型（cuda/cpu）
            device_id: GPU设备ID
            headless: 是否无头模式（不显示可视化）
            init_opt_q: [N, 21] 初始抓取参数（优化空间：平移3 + 6D旋转6 + 关节12）
            object_name: 物体名称
            object_scales: 物体缩放比例列表（支持多尺度测试）
            agent_index: 智能体索引（未使用）
            fix_object: 是否固定物体（不启用重力）
            robot: 机器人类型（支持'inspire_hand'）
            mesh_path: 物体网格文件路径
        """
        self.gym = None           # Isaac Gym API对象
        self.viewer = None        # 可视化查看器
        self.num_sim = 0          # 仿真步数计数器
        self.Kp = 1.0             # PD控制比例增益
        self.Kd = 0.1             # PD控制微分增益
        self.cfg = cfg
        self.sim_params = sim_params
        self.device = device_type
        self.init_opt_q = init_opt_q.clone()  # 优化空间初始抓取参数
        self.init_q = self.q_transfer_o2s(init_opt_q)  # 转换为仿真空间参数
        self.object_name = object_name
        self.physics_engine = physics_engine
        self.agent_index = agent_index
        self.up_axis = 'z'        # 上轴方向（Z轴向上）
        self.cfg["device_type"] = device_type
        self.cfg["device_id"] = device_id
        self.cfg["headless"] = headless
        self.device_type = device_type
        self.device_id = device_id
        self.headless = headless
        self.fix_object = fix_object  # 是否固定物体
        self.device = "cuda"
        self.robot = robot        # 机器人类型
        self.mesh_path = mesh_path  # 网格文件路径

        # 设置CUDA设备
        if self.device_type == "cuda" or self.device_type == "GPU":
            self.device = "cuda" + ":" + str(self.device_id)

        self.max_episode_length = self.cfg["env"]["maxEpisodeLength"]

        # 设置环境数量（与输入的抓取姿态数量一致）
        cfg["env"]["numTrain"] = init_opt_q.shape[0]
        self.env_num_train = cfg["env"]["numTrain"]
        self.env_num = self.env_num_train
        self.asset_root = cfg["env"]["asset"]["assetRoot"]
        self.num_train = cfg["env"]["asset"]["AssetNumTrain"]
        self.tot_num = self.num_train
        train_list_len = len(cfg["env"]["asset"]["trainObjAssets"])
        self.train_name_list = []
        self.exp_name = cfg['env']["env_name"]

        print("Simulator: number of objects", self.tot_num)
        print("Simulator: number of environments", self.env_num)

        # 设置物体缩放比例（支持多尺度测试）
        if object_scales is None:
            object_scales = [1. for _ in range(self.tot_num)]
        else:
            self.object_scales = object_scales

        # 验证环境数量设置合理性
        if self.num_train:
            assert (self.env_num_train % self.num_train == 0)

        # 使用的物体数量不能超过实际可用的物体数量
        assert (self.num_train <= train_list_len)
        # 每个物体分配相等数量的环境
        assert (self.env_num % self.tot_num == 0)
        self.env_per_object = self.env_num // self.tot_num

        # 收集训练物体名称列表
        for name in cfg["env"]["asset"]["trainObjAssets"]:
            self.train_name_list.append(
                cfg["env"]["asset"]["trainObjAssets"][name]["name"])

        self.env_ptr_list = []    # 环境指针列表
        self.obj_loaded = False   # 物体是否已加载标志
        self.dexterous_loaded = False  # 机械手是否已加载标志
        self.hand_idxs = []       # 机械手刚体索引

        # 调用基类初始化（创建仿真）
        super().__init__(cfg=self.cfg, enable_camera_sensors=cfg["env"]["enableCameraSensors"],
                         cam_pos=(0.5, 0., 0.0), cam_target=(0, 0, 0.0))

        # 获取Isaac Gym张量（用于高效数据访问）
        self.root_tensor = gymtorch.wrap_tensor(
            self.gym.acquire_actor_root_state_tensor(self.sim)).to(self.device)
        self.dof_state_tensor = gymtorch.wrap_tensor(
            self.gym.acquire_dof_state_tensor(self.sim)).to(self.device)
        self.rigid_body_tensor = gymtorch.wrap_tensor(
            self.gym.acquire_rigid_body_state_tensor(self.sim)).to(self.device).reshape(self.num_envs, -1, 13)

        # 刷新张量数据
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # 重塑张量维度 [num_envs, num_actors, 13] (13 = 位置3 + 旋转4 + 速度6)
        self.root_tensor = self.root_tensor.view(self.num_envs, -1, 13)
        self.dof_state_tensor = self.dof_state_tensor.view(
            self.num_envs, -1, 2)  # [pos, vel]
        self.initial_dof_states = self.dof_state_tensor.clone()
        self.initial_root_states = self.root_tensor.clone()
        self.initial_obj_state = self.initial_root_states[:, 1, :3]

        # 提取机械手相关张量
        self.dexterous_dof_tensor = self.dof_state_tensor[:, :self.dexterous_num_dofs, :]
        self.dexterous_root_tensor = self.root_tensor[:, 0, :]
        self.object_root_tensor = self.root_tensor[:, 1, :]

        self.dof_dim = self.dexterous_num_dofs
        self.pos_act = self.initial_dof_states[:, :self.dexterous_num_dofs, 0].clone()
        self.eff_act = torch.zeros(
            (self.num_envs, self.dof_dim), device=self.device)

        self.error_pd = torch.zeros((self.num_envs, 16)).to(self.device)
        
        # 关节映射说明（Inspire手特定）：
        # 优化空间顺序：[拇指4关节, 食指2关节, 中指2关节, 无名指2关节, 小指2关节] = 12关节
        # 仿真空间顺序（URDF）：需要根据实际URDF调整
        
        # ik parameters
        self.damping = 0.05
        self.prepare_ik()

    def __del__(self):
        """析构函数：清理仿真资源"""
        if self.gym is not None:
            self.gym.destroy_sim(self.sim)
        if self.viewer is not None:
            self.gym.destroy_viewer(self.viewer)
        del self.gym


    def _get_num_envs(self):
        return max(self.len_per_object.values())

    def is_obj_stable(self, start_pos, end_pos):
        """
        判断物体是否稳定（位移小于阈值）。
        
        Args:
            start_pos: [B, 3] 初始位置
            end_pos: [B, 3] 最终位置
        
        Returns:
            is_obj_stable: [B] bool张量，表示每个环境是否稳定
        """
        is_obj_stable = torch.ones(start_pos.shape[0]).bool().to(self.device)
        error_distance = self.cfg['eval_policy']['error']['distance']

        obj_distance = torch.norm(start_pos - end_pos, dim=1)
        is_obj_stable *= (abs(obj_distance) < error_distance)
        return is_obj_stable

    def step_sim_q(self, sim_q):
        """
        执行单步仿真（使用仿真空间参数）。
        
        Args:
            sim_q: [N, 22] 仿真空间参数 [N, :3]位置, [N, 3:6]欧拉角, [N, 6:22]关节角度
        """
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)

        # 刷新物理张量
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        self.gym.refresh_mass_matrix_tensors(self.sim)

        # 更新可视化
        self.gym.step_graphics(self.sim)
        self.gym.draw_viewer(self.viewer, self.sim, True)
        self.gym.sync_frame_time(self.sim)


    def _set_init_pose(self):
        """
        设置初始抓取姿态：通过多次仿真步使机械手达到目标构型。
        """
        for i_iter in range(self.cfg['eval_policy']['init']['steps']):
            self.step_sim_q(self.init_q.clone())

    def _set_normal_force_pose(self):
        """
        优化闭合姿态：基于接触法向调整关节角度，使手指更贴合物体表面。
        
        算法：
        1. 采样物体表面点
        2. 计算手部表面点与物体表面的距离
        3. 对接触点附近的手部点，沿法向方向推进（增加接触力）
        4. 优化关节角度以匹配目标位置
        """
        step_size = 0.2       # 沿法向推进步长
        learning_rate = 0.5   # 优化学习率
        contact_threshold = 0.005  # 接触判定阈值（米）
        num_object_pts = 2048  # 物体表面采样点数
        
        # 采样物体表面点
        object_pts = self.object_mesh.sample(num_object_pts)
        object_pts = torch.tensor(object_pts, device=self.device)

        # 分离优化变量：全局位姿固定，仅优化关节角度
        opt_q_global = self.init_opt_q[:, :9].clone().detach().to(self.device)
        opt_q_angle = self.init_opt_q[:, 9:].clone().detach().to(self.device)
        opt_q_angle.requires_grad = True
        opt_q = torch.cat([opt_q_global, opt_q_angle], dim=1)
        
        optimizer = torch.optim.Adam([opt_q_global, opt_q_angle], lr=learning_rate)
        
        # 获取手部模型用于计算表面点和法线
        hand_model = get_handmodel(robot=self.robot, batch_size=self.env_num, device=self.device, hand_scale=1.)
        surface_points, surface_normal = hand_model.get_surface_points_and_normals(q=opt_q)
        surface_points = surface_points.reshape(-1, 3)
        surface_normal = surface_normal.reshape(-1, 3)
        
        with torch.no_grad():
            # 计算手部表面点到物体表面点的距离
            surface_points_distance2mesh = surface_points.clone().reshape(-1, 1, 3).repeat(1, num_object_pts, 1)
            surface_points_distance2mesh -= object_pts
            surface_points_distance2mesh = surface_points_distance2mesh.norm(dim=2)
            surface_points_distance2mesh_values = torch.min(surface_points_distance2mesh, dim=1).values
            
            # 创建接触掩码：距离小于阈值的点为接触点
            normal_mask = torch.zeros_like(surface_points_distance2mesh_values, device=self.device)
            normal_mask[surface_points_distance2mesh_values < contact_threshold] = 1.
            normal_mask = normal_mask.reshape(-1, 1).repeat(1, 3)

        # 目标位置：接触点沿法向推进step_size
        surface_points_target = (surface_points.clone() + step_size * normal_mask * surface_normal.clone()).detach()
        
        # 优化：最小化当前位置与目标位置的差异
        loss = (surface_points - surface_points_target).norm(dim=1).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 保存优化后的闭合姿态
        self.closure_q = torch.cat([opt_q_global.clone().detach(), opt_q_angle.clone().detach()], dim=1)
        self.closure_q.requires_grad = False
        self.closure_q = self.q_transfer_o2s(opt_q)

        # 执行仿真使机械手达到闭合姿态
        for i_iter in range(self.cfg['eval_policy']['init']['steps']):
            self.step_sim_q(self.closure_q.clone())

    def push_object(self):
        """
        执行六方向力扰动测试，评估抓取稳定性。
        
        流程：
        1. 设置初始姿态
        2. 依次沿6个方向施加力（±X, ±Y, ±Z）
        3. 检查物体位移是否超过阈值
        
        Returns:
            achieve_6dir: [env_num] bool张量，表示每个环境是否通过所有方向测试
        """
        self.init_q = self.init_q.contiguous()
        self._set_init_pose()
        # self._set_normal_force_pose()
        
        achieve_6dir = torch.ones(self.num_envs).bool().to(self.device)
        self.force_num_steps = self.cfg['eval_policy']['dynamic']['num_steps']
        self.object_force_directions = self.cfg['eval_policy']['dynamic']['directions'].values()
        
        with tqdm(range(self.force_num_steps * 6), desc='Test Push Object:') as pbar:
            for i_direction in self.object_force_directions:
                i_achieve = self._push_object_with_direction(i_direction, pbar)
                achieve_6dir *= i_achieve  # 所有方向都通过才算成功
                
        self.error_pd = torch.zeros((self.num_envs, 16)).to(self.device)
        return achieve_6dir

    def _push_object_with_direction(self, i_direction, pbar):
        """
        沿指定方向施加力扰动。
        
        Args:
            i_direction: 力的方向向量 [3]
            pbar: tqdm进度条对象
        
        Returns:
            is_stable: [env_num] bool张量，表示物体是否保持稳定
        """
        # 根据物体体积计算力的大小（体积越大，力越大）
        object_force_magnitude = self.cfg['eval_policy']['dynamic']['magnitude_per_volume'] * torch.tensor(self.object_volume_list, device='cuda').reshape(-1, 1)
        object_pos_start = self.get_obj_pos()  # 记录初始位置
        
        for i_iter in range(self.force_num_steps):
            # 刷新物理张量
            self.gym.refresh_actor_root_state_tensor(self.sim)
            self.gym.refresh_dof_state_tensor(self.sim)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            self.gym.refresh_mass_matrix_tensors(self.sim)
            self.gym.refresh_jacobian_tensors(self.sim)

            # 在所有环境的物体上施加力
            force_position = self.rigid_body_tensor[:, :, :3].clone()
            object_force = torch.zeros_like(force_position, device='cuda')
            object_force[:, -1, :] = object_force_magnitude * torch.tensor(i_direction, device='cuda').unsqueeze(0)

            self.gym.apply_rigid_body_force_at_pos_tensors(self.sim, gymtorch.unwrap_tensor(object_force),
                                                           gymtorch.unwrap_tensor(force_position), gymapi.ENV_SPACE)

            # 仿真步进
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            
            # 可视化更新（非无头模式）
            if not self.headless:
                self.render()
            if self.cfg["env"]["enableCameraSensors"] is True:
                self.gym.step_graphics(self.sim)
            self.gym.draw_viewer(self.viewer, self.sim, True)
            self.gym.sync_frame_time(self.sim)
            pbar.update()
            
        object_pos_terminal = self.get_obj_pos()
        return self.is_obj_stable(object_pos_start, object_pos_terminal)

    def create_sim(self):
        """创建Isaac Gym仿真环境"""
        self.dt = self.sim_params.dt
        self.up_axis_idx = self.set_sim_params_up_axis(
            self.sim_params, self.up_axis)

        self.sim = super().create_sim(self.device_id, self.graphics_device_id,
                                      self.physics_engine, self.sim_params)
        self._create_ground_plane()
        self._place_agents(
            self.cfg["env"]["numTrain"], self.cfg["env"]["envSpacing"])

    def _load_agent(self, env_ptr, env_id):
        """
        加载Inspire机械手模型到指定环境。
        
        Args:
            env_ptr: 环境指针
            env_id: 环境ID
        """
        if self.dexterous_loaded == False:
            self.dexterous_actor_list = []
            asset_root = self.asset_root
            
            # 根据机器人类型选择URDF文件
            if self.robot == 'allegro':
                dexterous_asset_file = "movable_hand_urdf/allegro/robots/allegro_hand_description_left.urdf"
            elif self.robot == 'allegro_right':
                dexterous_asset_file = "movable_hand_urdf/allegro/robots/allegro_hand_description_right.urdf"
            elif self.robot == 'inspire_hand':  # 添加Inspire手支持
                dexterous_asset_file = "inspire_hand_description/inspire_hand_r.urdf"  # Inspire右手URDF路径
            else:
                raise NotImplementedError
            
            # 设置资源加载选项（Inspire手特定配置）
            asset_options = gymapi.AssetOptions()
            asset_options.density = self.cfg['agent']['density']
            asset_options.fix_base_link = True  # 固定基座
            asset_options.disable_gravity = True  # 禁用重力（手部悬空）
            asset_options.flip_visual_attachments = False
            asset_options.armature = 0.01
            asset_options.use_mesh_materials = True
            asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
            asset_options.override_com = True  # 重新计算质心
            asset_options.override_inertia = True  # 重新计算惯性
            #---------------------------修改：Inspire手禁用VHACD---------------------------
            # asset_options.vhacd_enabled = True  # Allegro版本启用
            asset_options.vhacd_enabled = False  # Inspire手禁用VHACD凸分解（可能因URDF结构不兼容）
            asset_options.vhacd_params = gymapi.VhacdParams()
            asset_options.vhacd_params.resolution = 3000000  # 高分辨率凸分解（未使用）

            self.dexterous_asset = self.gym.load_asset(
                self.sim, asset_root, dexterous_asset_file, asset_options)
            self.dexterous_loaded = True

        # 获取关节属性
        dexterous_dof_max_torque, self.dexterous_dof_lower_limits, self.dexterous_dof_upper_limits = self._get_dof_property(
            self.dexterous_asset)

        # 设置关节驱动模式
        dof_props = self.gym.get_asset_dof_properties(self.dexterous_asset)
        if self.cfg["env"]["driveMode"] in ["pos", "ik"]:
            # 位置控制模式
            dof_props["driveMode"][:].fill(gymapi.DOF_MODE_POS)
            dof_props["stiffness"][:].fill(self.cfg['agent']['dof_props']['stiffness'])
            dof_props["velocity"][:].fill(self.cfg['agent']['dof_props']['velocity'])
            dof_props["damping"][:].fill(self.cfg['agent']['dof_props']['damping'])
        else:  # OSC（操作空间控制）
            dof_props["driveMode"][:].fill(gymapi.DOF_MODE_EFFORT)
            dof_props["stiffness"][:].fill(0.0)
            dof_props["damping"][:].fill(0.0)

        # 设置初始位姿（从init_q提取）
        initial_dexterous_pose = gymapi.Transform()
        q = convert_euler_to_qt(self.init_q[env_id, 3:6].cpu().numpy())[0]  # 欧拉角转四元数
        tr = self.init_q[env_id, :3].cpu().numpy()  # 平移
        initial_dexterous_pose.r = gymapi.Quat(q[0], q[1], q[2], q[3])
        initial_dexterous_pose.p = gymapi.Vec3(tr[0], tr[1], tr[2])

        # 获取关节数量并设置初始状态
        self.dexterous_num_dofs = self.gym.get_asset_dof_count(self.dexterous_asset)
        dexterous_dof_state = np.zeros_like(
            dexterous_dof_max_torque, gymapi.DofState.dtype)
        
        # 初始关节角度（加上微小偏移确保接触）
        default_dof_pos = self.init_q[env_id, 6:].cpu().numpy() + 0.2

        dexterous_dof_state["pos"] = default_dof_pos

        # 创建机械手Actor
        dexterous_actor = self.gym.create_actor(
            env_ptr,
            self.dexterous_asset,
            initial_dexterous_pose,
            "dexterous",
            env_id,
            0,
            0)

        # 设置摩擦系数
        dexterous_shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, dexterous_actor)
        for shape in dexterous_shape_props:
            shape.friction = self.cfg['agent']['shape']['friction']
        self.gym.set_actor_rigid_shape_properties(env_ptr, dexterous_actor, dexterous_shape_props)
        
        # 设置关节属性
        self.gym.set_actor_dof_properties(env_ptr, dexterous_actor, dof_props)
        self.gym.set_actor_dof_states(
            env_ptr, dexterous_actor, dexterous_dof_state, gymapi.STATE_ALL)
        self.gym.set_actor_dof_position_targets(env_ptr, dexterous_actor, 
                                                    default_dof_pos)
        
        #---------------------------修改：Inspire手关节锁定参数---------------------------
        # 使用极高的刚度和阻尼锁定关节位置（防止仿真中关节漂移）
        props = self.gym.get_actor_dof_properties(env_ptr, dexterous_actor)
        props['driveMode'].fill(gymapi.DOF_MODE_POS)
        props['stiffness'].fill(1e10)  # 极大刚度（1e10 N/m）
        props['damping'].fill(1e10)    # 极大阻尼（1e10 N·s/m）
        props['effort'].fill(10)       # 力矩限制
        
        # 以下为备选参数（较软的关节锁定，用于调试）
        # props['stiffness'].fill(1000.0)  # 较小刚度
        # props['damping'].fill(100.0)     # 较小阻尼
        # props['effort'].fill(10)  
         
        self.gym.set_actor_dof_properties(env_ptr, dexterous_actor, props)

        self.dexterous_actor_list.append(dexterous_actor)
        self.dexterous_link_dict = self.gym.get_asset_rigid_body_dict(self.dexterous_asset)
        joint_name = self.gym.get_actor_joint_names(env_ptr, dexterous_actor)


    def prepare_ik(self):
        """
        准备逆运动学计算所需张量。
        """
        # 获取关节位置和速度
        self.dof_pos = self.dexterous_dof_tensor[:, :, 0].view(self.num_envs, self.dexterous_num_dofs, 1)
        self.dof_vel = self.dexterous_dof_tensor[:, :, 1].view(self.num_envs, self.dexterous_num_dofs, 1)

        # 初始化动作张量
        self.pos_action = torch.zeros_like(self.dof_pos).squeeze(-1)
        self.effort_action = torch.zeros_like(self.pos_action)

    def q_transfer_o2s(self, opt_q):
        """
        将优化空间参数转换为Inspire手仿真空间参数（关键坐标转换函数）。
        
        Inspire手关节映射（优化空间 -> 仿真空间）：
        - 优化空间顺序：[拇指4关节, 食指2关节, 中指2关节, 无名指2关节, 小指2关节] = 12关节
        - 仿真空间顺序（URDF）：需要根据实际URDF调整
        
        当前映射（基于实验调试）：
        - 优化[4:6]（食指2关节） -> 仿真[0:2]
        - 优化[6:8]（中指2关节） -> 仿真[2:4]
        - 优化[10:12]（小指2关节） -> 仿真[4:6]
        - 优化[8:10]（无名指2关节） -> 仿真[6:8]
        - 优化[0:4]（拇指4关节） -> 仿真[8:12]
        
        Args:
            opt_q: [N, 21] 优化空间参数（平移3 + 6D旋转6 + 关节12）
        
        Returns:
            pos_action: [N, 22] 仿真空间参数（平移3 + 欧拉角3 + 关节16）
        """
        opt_q = opt_q.detach().clone()
        opt_translation = opt_q[:, :3].float().clone()
        sim_translation = opt_translation.clone()
        opt_rotation = opt_q[:, 3:9].clone()
        opt_joint_angle = opt_q[:, 9:].clone()

        # 6D旋转 -> 旋转矩阵 -> 欧拉角
        rot_matrix = robust_compute_rotation_matrix_from_ortho6d(opt_rotation).cpu()
        sim_rpy = torch.zeros(rot_matrix.shape[0], 3, device=self.device)
        for i in range(rot_matrix.shape[0]):
            sim_rpy[i] = torch.tensor(r2euler(rot_matrix[i], type="XYZ"), device=self.device)
        
        #---------------------------修改：Inspire手特定关节映射---------------------------
        sim_joint_angle = torch.zeros_like(opt_joint_angle, device=self.device)
        sim_joint_angle[:, 0:2] = opt_joint_angle[:, 4:6]   # 仿真器食指 <- AI食指（2关节）
        sim_joint_angle[:, 2:4] = opt_joint_angle[:, 6:8]   # 仿真器中指 <- AI中指（2关节）
        sim_joint_angle[:, 4:6] = opt_joint_angle[:, 10:12] # 仿真器小指 <- AI小指（2关节）
        sim_joint_angle[:, 6:8] = opt_joint_angle[:, 8:10]  # 仿真器无名指 <- AI无名指（2关节）
        sim_joint_angle[:, 8:12] = opt_joint_angle[:, 0:4]  # 仿真器拇指 <- AI拇指（4关节）

        pos_action = torch.cat([sim_translation, sim_rpy, sim_joint_angle], dim=1)
        return pos_action

    def step_opt_q(self, opt_q):
        """
        使用优化空间参数执行单步仿真。
        
        Args:
            opt_q: [N, 21] 优化空间参数
        """
        opt_q = opt_q.to(self.device)
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)

        # 转换并应用关节位置目标
        self.pos_action = self.q_transfer_o2s(opt_q)
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.pos_action))
        self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.effort_action))

        # 刷新物理张量
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_jacobian_tensors(self.sim)
        self.gym.refresh_mass_matrix_tensors(self.sim)

        self.num_sim += 1
        # 更新可视化
        self.gym.step_graphics(self.sim)
        self.gym.draw_viewer(self.viewer, self.sim, True)
        self.gym.sync_frame_time(self.sim)

    def get_q_as_opt(self):
        """
        从仿真状态获取优化空间参数（仿真 -> 优化）。
        
        Returns:
            opt_q: [N, 21] 优化空间参数
        """
        sim_q_state = self.dof_state_tensor[:, :, 0].clone()
        sim_translation = sim_q_state[:, :3]
        sim_rpy = sim_q_state[:, 3:6]
        sim_q_angle = sim_q_state[:, 6:]

        opt_translation = sim_translation
        # 欧拉角 -> 6D旋转
        opt_rotation = torch.zeros(sim_q_state.shape[0], 6, device=self.device)
        for i in range(sim_q_state.shape[0]):
            opt_rotation[i, :] = torch.tensor(get_rot6d_from_rpy(sim_rpy[i, :]), device=self.device)
        
        # 关节角度重排序（仿真 -> 优化，逆映射）
        opt_q_angle = torch.zeros_like(sim_q_angle, device=self.device)
        opt_q_angle[:, 8:12] = sim_q_angle[:, :4]   # 小指位置 -> 食指
        opt_q_angle[:, 12:16] = sim_q_angle[:, 4:8] # 中指
        opt_q_angle[:, 4:8] = sim_q_angle[:, 8:12]  # 无名指
        opt_q_angle[:, 0:4] = sim_q_angle[:, 12:16] # 食指位置 -> 小指

        return torch.cat([opt_translation, opt_rotation, opt_q_angle], dim=1)

    def get_obj_pos(self):
        """获取物体位置（最后一个刚体）"""
        return self.rigid_body_tensor[:, -1, :3].detach().clone()

    def _get_dof_property(self, asset):
        """
        获取关节属性（力矩限制、位置限制）。
        
        Returns:
            dof_max_torque: 最大力矩
            dof_lower_limits: 位置下限
            dof_upper_limits: 位置上限
        """
        dof_props = self.gym.get_asset_dof_properties(asset)
        dof_num = self.gym.get_asset_dof_count(asset)
        dof_lower_limits = []
        dof_upper_limits = []
        dof_max_torque = []
        for i in range(dof_num):
            dof_max_torque.append(dof_props['effort'][i])
            dof_lower_limits.append(dof_props['lower'][i])
            dof_upper_limits.append(dof_props['upper'][i])
        dof_max_torque = np.array(dof_max_torque)
        dof_lower_limits = np.array(dof_lower_limits)
        dof_upper_limits = np.array(dof_upper_limits)
        return dof_max_torque, dof_lower_limits, dof_upper_limits

    def _load_obj_asset(self):
        """
        加载物体资源（支持EGAD/ContactDB和自定义数据集）。
        """
        self.obj_name_list = []
        self.obj_asset_list = []
        self.table_asset_list = []
        self.obj_pose_list = []
        self.table_pose_list = []
        self.obj_actor_list = []
        self.table_actor_list = []

        train_len = len(self.cfg["env"]["asset"]["trainObjAssets"].items())
        train_len = min(train_len, self.num_train)
        total_len = train_len
        used_len = min(total_len, self.tot_num)

        select_train_asset = [i for i in range(train_len)]

        with tqdm(total=used_len) as pbar:
            pbar.set_description('Loading assets:')
            cur = 0

            obj_asset_list = []
            if self.object_name is None:
                raise NotImplementedError
            else:
                # 设置物体资源选项
                object_asset_options = gymapi.AssetOptions()
                object_asset_options.density = self.cfg['object']['density']
                object_asset_options.linear_damping = self.cfg['object']['damping']['linear']
                object_asset_options.angular_damping = self.cfg['object']['damping']['angular']
                object_asset_options.override_com = True
                object_asset_options.override_inertia = True
                object_asset_options.fix_base_link = self.fix_object
                object_asset_options.use_mesh_materials = True
                object_asset_options.disable_gravity = True

                # 根据数据集类型加载物体
                if ('egad' in self.object_name) or ('contactdb' in self.object_name):
                    # EGAD或ContactDB数据集
                    dataset_name = self.object_name.split('+')[0]
                    object_name = self.object_name.split('+')[1]
                    
                    object_mesh_path = f'./data/object/{dataset_name}/{object_name}/{object_name}.stl'
                    self.object_mesh = tm.load(object_mesh_path)
                    self.object_volume = self.object_mesh.volume
                    self.object_volume_list = [self.object_volume for _ in range(self.num_envs)]

                    object_urdf_path = f'data/object/{dataset_name}/{object_name}/{object_name}.urdf'
                    obj_asset = self.gym.load_asset(
                        self.sim, './', object_urdf_path, object_asset_options)
                
                else: 
                    # 自定义数据集（使用COACD凸分解）
                    object_urdf_path = os.path.join(self.mesh_path, self.object_name, "coacd")
                    self.object_mesh = tm.load(os.path.join(self.mesh_path, self.object_name, "coacd", "decomposed.obj"), 
                                              force="mesh", process=False)
                    self.object_volume = self.object_mesh.volume 
                    self.object_volume_list = []

                    # 计算不同缩放比例下的体积
                    for scale in self.object_scales:
                        object_mesh_clone = copy.copy(self.object_mesh)
                        object_mesh_scale = object_mesh_clone.apply_scale(scale)
                        self.object_volume_list.append(object_mesh_scale.volume * 0.6)  # 0.6为经验系数
    
                    obj_asset = self.gym.load_asset(
                        self.sim, object_urdf_path, 'coacd.urdf', object_asset_options)
                
                self.obj_asset_list.append(obj_asset)
                rig_dict = self.gym.get_asset_rigid_body_dict(obj_asset)
                self.obj_rig_name = list(rig_dict.keys())[0]
                obj_start_pose = gymapi.Transform()
                obj_start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
                obj_start_pose.r = gymapi.Quat(0., 0., 0., 1.)
                self.obj_pose_list.append(obj_start_pose)

    def _load_obj(self, env_ptr, env_id):
        """
        在指定环境中创建物体实例。
        
        Args:
            env_ptr: 环境指针
            env_id: 环境ID（决定使用哪个物体和缩放比例）
        """
        if self.obj_loaded == False:
            self._load_obj_asset()
            self.obj_loaded = True

        # 根据环境ID确定物体类型和缩放
        obj_type = env_id // self.env_per_object
        subenv_id = env_id % self.env_per_object
        obj_actor = self.gym.create_actor(
            env_ptr,
            self.obj_asset_list[obj_type],
            self.obj_pose_list[obj_type],
            "obj{}-{}".format(obj_type, subenv_id),
            env_id,
            0,
            0)
        
        # 应用缩放
        self.gym.set_actor_scale(env_ptr, obj_actor, self.object_scales[env_id])

        # 设置摩擦
        obj_shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, obj_actor)
        for shape in obj_shape_props:
            shape.friction = self.cfg['object']['shape']['friction']
        self.gym.set_actor_rigid_shape_properties(env_ptr, obj_actor, obj_shape_props)

        self.obj_actor_list.append(obj_actor)

    def _place_agents(self, env_num, spacing):
        """
        创建多个仿真环境并放置智能体。
        
        Args:
            env_num: 环境数量
            spacing: 环境间距
        """
        print("Simulator: creating agents")

        lower = gymapi.Vec3(-spacing, -spacing, -spacing)
        upper = gymapi.Vec3(spacing, spacing, spacing)
        self.space_middle = torch.zeros((env_num, 3), device=self.device)
        self.space_range = torch.zeros((env_num, 3), device=self.device)
        self.space_middle[:, 0] = self.space_middle[:, 1] = 0
        self.space_middle[:, 2] = spacing / 2
        self.space_range[:, 0] = self.space_range[:, 1] = spacing
        self.space_middle[:, 2] = spacing / 2
        num_per_row = int(np.sqrt(env_num))

        with tqdm(total=env_num) as pbar:
            pbar.set_description('Enumerating envs:')
            for env_id in range(env_num):
                env_ptr = self.gym.create_env(
                    self.sim, lower, upper, num_per_row)
                self.env_ptr_list.append(env_ptr)
                self._load_agent(env_ptr, env_id)
                self._load_obj(env_ptr, env_id)
                pbar.update(1)

    def _create_ground_plane(self):
        """创建地面平面"""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.distance = 1.
        plane_params.static_friction = 0.1
        plane_params.dynamic_friction = 0.1
        self.gym.add_ground(self.sim, plane_params)

    def _draw_line(self, src, dst):
        """在可视化器中绘制线段（调试用）"""
        line_vec = np.stack([src, dst]).flatten().astype(np.float32)
        color = np.array([1, 0, 0], dtype=np.float32)
        self.gym.clear_lines(self.viewer)
        self.gym.add_lines(
            self.viewer,
            self.env_ptr_list[0],
            self.env_num,
            line_vec,
            color
        )


def orientation_error(desired, current):
    """计算期望方向与当前方向之间的误差（四元数表示）"""
    cc = quat_conjugate(current)
    q_r = quat_mul(desired, cc)
    return q_r[:, 0:3] * torch.sign(q_r[:, 3]).unsqueeze(-1)


def control_ik(j_eef, device, dpose, num_envs):
    """
    基于阻尼最小二乘（DLS）的逆运动学控制。
    
    Args:
        j_eef: 末端执行器雅可比矩阵
        device: 计算设备
        dpose: 期望位姿变化
        num_envs: 环境数量
    
    Returns:
        u: 关节速度指令
    """
    damping = 0.05
    j_eef_T = torch.transpose(j_eef, 1, 2)
    lmbda = torch.eye(6, device=device) * (damping ** 2)
    u = (j_eef_T @ torch.inverse(j_eef @ j_eef_T + lmbda)
         @ dpose).view(num_envs, -1)
    return u


def relative_pose(src, dst):
    """计算相对位姿"""
    shape = dst.shape
    p = dst.view(-1, shape[-1])[:, :3] - src.view(-1, src.shape[-1])[:, :3]
    ip = dst.view(-1, shape[-1])[:, 3:]
    ret = torch.cat((p, ip), dim=1)
    return ret.view(*shape)


def get_sim_param():
    """获取默认仿真参数"""
    sim_params = gymapi.SimParams()
    sim_params.dt = 1. / 60.           # 时间步长
    sim_params.num_client_threads = 0
    sim_params.physx.solver_type = 1
    sim_params.physx.num_position_iterations = 4
    sim_params.physx.num_velocity_iterations = 0
    sim_params.physx.num_threads = 4
    sim_params.physx.use_gpu = True
    sim_params.physx.num_subscenes = 0
    sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 0
    return sim_params


def compute_rotation_matrix_from_ortho6d(poses):
    """
    从6D旋转表示计算旋转矩阵（Gram-Schmidt正交化）。
    
    参考：On the Continuity of Rotation Representations in Neural Networks (Zhou et al. CVPR19)
    
    Args:
        poses: [B, 6] 6D旋转表示（前两列）
    
    Returns:
        matrix: [B, 3, 3] 旋转矩阵
    """
    x_raw = poses[:, 0:3]  # batch*3
    y_raw = poses[:, 3:6]  # batch*3

    x = normalize_vector(x_raw)  # batch*3
    z = cross_product(x, y_raw)  # batch*3
    z = normalize_vector(z)  # batch*3
    y = cross_product(z, x)  # batch*3

    x = x.view(-1, 3, 1)
    y = y.view(-1, 3, 1)
    z = z.view(-1, 3, 1)
    matrix = torch.cat((x, y, z), 2)  # batch*3*3
    return matrix


def robust_compute_rotation_matrix_from_ortho6d(poses):
    """
    鲁棒的6D到旋转矩阵转换（对称处理两个预测方向）。
    
    与标准方法不同，此函数平等对待两个预测方向，通过构造对称基来提高稳定性。
    """
    x_raw = poses[:, 0:3]  # batch*3
    y_raw = poses[:, 3:6]  # batch*3

    x = normalize_vector(x_raw)  # batch*3
    y = normalize_vector(y_raw)  # batch*3
    middle = normalize_vector(x + y)
    orthmid = normalize_vector(x - y)
    x = normalize_vector(middle + orthmid)
    y = normalize_vector(middle - orthmid)
    z = normalize_vector(cross_product(x, y))

    x = x.view(-1, 3, 1)
    y = y.view(-1, 3, 1)
    z = z.view(-1, 3, 1)
    matrix = torch.cat((x, y, z), 2)  # batch*3*3
    return matrix


def cross_product(u, v):
    """计算叉积"""
    batch = u.shape[0]
    i = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
    j = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
    k = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    out = torch.cat((i.view(batch, 1), j.view(batch, 1), k.view(batch, 1)), 1)

    return out


def normalize_vector(v):
    """归一化向量"""
    batch = v.shape[0]
    v_mag = torch.sqrt(v.pow(2).sum(1))  # batch
    v_mag = torch.max(v_mag, v.new([1e-8]))  # 避免除零
    v_mag = v_mag.view(batch, 1).expand(batch, v.shape[1])
    v = v / v_mag
    return v


def quaternion_to_axis_angle(quaternions):
    """
    将四元数转换为轴角表示。
    
    Args:
        quaternions: [..., 4] 四元数（实部在前）
    
    Returns:
        axis_angle: [..., 3] 轴角表示（方向为轴，大小为角度）
    """
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
            torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    # 小角度近似：sin(x/2)/x ≈ 1/2 - x²/48
    sin_half_angles_over_angles[small_angles] = (
            0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    return quaternions[..., 1:] / sin_half_angles_over_angles


def get_rot6d_from_rpy(rpy):
    """
    从欧拉角（RPY）获取6D旋转表示。
    
    Args:
        rpy: [3] 欧拉角（XYZ顺序，单位：弧度）
    
    Returns:
        rot6d: [6] 6D旋转表示（旋转矩阵的前两列展平）
    """
    rpy_inverse = - rpy
    global_rotation = np.array(
        transforms3d.euler.euler2mat(rpy_inverse[0], rpy_inverse[1], rpy_inverse[2], axes='sxyz'))
    return global_rotation.reshape(9)[:6]


def convert_euler_to_qt(euler):
    """
    欧拉角转四元数。
    
    Args:
        euler: [B, 3] 欧拉角（XYZ顺序）
    
    Returns:
        q: [B, 4] 四元数（xyzw格式）
    """
    if len(euler.shape) == 1:
        euler = np.expand_dims(euler, 0)

    r = R.from_euler("XYZ", euler)
    q = r.as_quat()  # xyzw

    return np.asarray(q)
    

def convert_transformation_matrix_to_qt(transformation_matrix):
    """
    变换矩阵转四元数+平移。
    
    Args:
        transformation_matrix: [B, 4, 4] 齐次变换矩阵
    
    Returns:
        qt: [B, 7] 四元数(wxyz) + 平移(xyz)
    """
    if len(transformation_matrix.shape) == 2:
        transformation_matrix = np.expand_dims(transformation_matrix, 0)

    t = transformation_matrix[:,:3,3]
    Rs = transformation_matrix[:,:3,:3]

    R_rotmat = R.from_matrix(Rs)
    q = R_rotmat.as_quat()
    q = np.roll(q, 1, axis=1)  # xyzw -> wxyz

    qt = np.zeros((1,7))
    qt = np.repeat(qt, transformation_matrix.shape[0], 0)
    qt[:,:4] = q
    qt[:,4:] = t

    return qt

def quat_axis(q, axis=0):
    """使用四元数旋转基向量"""
    basis_vec = torch.zeros(q.shape[0], 3, device=q.device)
    basis_vec[:, axis] = 1
    return quat_rotate(q, basis_vec)