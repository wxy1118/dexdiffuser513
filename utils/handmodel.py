import json
import os
import pytorch_kinematics as pk
import torch.nn
import trimesh as tm
import urdf_parser_py.urdf as URDF_PARSER
from plotly import graph_objects as go
from pytorch_kinematics.urdf_parser_py.urdf import (URDF, Box, Cylinder, Mesh, Sphere)
from utils.rot6d import *
import trimesh.sample
import pickle

# # 关节角度归一化边界值（用于标准化到[-1, 1]范围）
# _joint_angle_lower = torch.tensor([-0.47, -0.196, -0.174, -0.227, -0.47, -0.196, -0.174,
#                                                 -0.227, -0.47, -0.196, -0.174, -0.227, 0.263, -0.105,
#                                                 -0.189, -0.162])
# _joint_angle_upper = torch.tensor([0.47, 1.61, 1.709, 1.618, 0.47, 1.61, 1.709, 1.618,
#                                                 0.47, 1.61, 1.709, 1.618, 1.396, 1.163, 1.644, 1.719])

# =================== 【修改】 ===================
# 关节角度归一化边界值（用于标准化到[-1, 1]范围）
_joint_angle_lower = torch.tensor([
    0.0, 0.0, 0.0, 0.0,   # Thumb
    0.0, 0.0,             # Index
    0.0, 0.0,             # Middle
    0.0, 0.0,             # Ring
    0.0, 0.0              # Pinky
])

_joint_angle_upper = torch.tensor([
    1.1, 0.5, 1.0, 1.2,   # Thumb
    1.7, 1.6,             # Index
    1.68, 1.6,            # Middle
    1.7, 1.6,             # Ring
    1.7, 1.6              # Pinky
])

# 全局平移归一化边界值
_global_trans_lower = torch.tensor([-0.17810515, -0.2110989,  -0.19037187])
_global_trans_upper = torch.tensor([0.17987582, 0.18825185, 0.18027663])

# 标准化目标范围
_NORMALIZE_LOWER = -1.
_NORMALIZE_UPPER = 1.


class HandModel:
    """
    机器人手部模型类，用于加载URDF、处理网格、计算正向运动学和碰撞检测。
    
    Attributes:
        robot_name: 机器人名称（如'shadowhand', 'allegro'等）
        robot: PyTorch Kinematics链对象，用于正向运动学计算
        surface_points: 各链接表面采样点（用于碰撞检测）
        mesh_verts/mesh_faces: 各链接的网格顶点和面片（用于可视化）
        scale: 手部缩放比例
    """
    
    def __init__(self, robot_name, urdf_filename, mesh_path,
                 batch_size=1,
                 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                 hand_scale=2.
                 ):
        """初始化手部模型，加载URDF和网格数据"""
        self.device = device
        self.robot_name = robot_name
        self.batch_size = batch_size
        
        # 从URDF构建运动学链
        self.robot = pk.build_chain_from_urdf(open(urdf_filename).read()).to(dtype=torch.float, device=self.device)
        self.robot_full = URDF_PARSER.URDF.from_xml_file(urdf_filename)
        
        # 初始化全局变换矩阵
        self.global_translation = None
        self.global_rotation = None
        self.softmax = torch.nn.Softmax(dim=-1)
        
        # 存储表面采样点和法线（用于碰撞检测）
        self.surface_points = {}
        self.surface_points_normal = {}
        
        # 解析URDF获取可视化信息
        visual = URDF.from_xml_string(open(urdf_filename).read())
        self.mesh_verts = {}  # 网格顶点
        self.mesh_faces = {}  # 网格面片
        
        # 存储规范化网格数据
        self.canon_verts = []
        self.canon_faces = []
        self.idx_vert_faces = []
        self.face_normals = []
        self.link_pcd_dict = {}
        
        verts_bias = 0  # 顶点偏移量（用于合并网格）

        # 定义手掌朝向向量（用于确定抓取方向）
        if robot_name == 'shadowhand':
            self.palm_toward = torch.tensor([0., -1., 0., 0.], device=self.device).reshape(1, 1, 4).repeat(self.batch_size, 1, 1)
        elif robot_name == 'allegro' or 'allegro_right':
            self.palm_toward = torch.tensor([0., -1., 0., 0.], device=self.device).reshape(1, 1, 4).repeat(self.batch_size, 1, 1)
        # =================== 【修改】 ===================
        elif robot_name == 'inspire_hand':
            # 需要根据你的 R_hand_base_link 坐标系确定，假设 y 轴垂直于手掌向外：
            self.palm_toward = torch.tensor([0., 1., 0., 0.], device=self.device).reshape(1, 1, 4).repeat(self.batch_size, 1, 1)
        else:
            raise NotImplementedError

        # 遍历URDF中的所有链接，加载网格并采样表面点
        for i_link, link in enumerate(visual.links):
            if len(link.visuals) == 0:
                continue  # 跳过无视觉属性的链接
            
            # 根据几何类型加载或创建网格
            if type(link.visuals[0].geometry) == Mesh:
                # 从文件加载网格，处理不同机器人的路径格式
                # if robot_name == 'shadowhand' or robot_name == 'allegro' or robot_name == 'barrett' or robot_name == 'allegro_right':
                if robot_name == 'shadowhand' or robot_name == 'allegro' or robot_name == 'barrett' or robot_name == 'allegro_right' or robot_name == 'inspire_hand':    
                    filename = link.visuals[0].geometry.filename.split('/')[-1]
                elif robot_name == 'allegro':
                    filename = f"{link.visuals[0].geometry.filename.split('/')[-2]}/{link.visuals[0].geometry.filename.split('/')[-1]}"
                
                else:
                    filename = link.visuals[0].geometry.filename
                mesh = tm.load(os.path.join(mesh_path, filename), force='mesh', process=False)
            elif type(link.visuals[0].geometry) == Cylinder:
                mesh = tm.primitives.Cylinder(
                    radius=link.visuals[0].geometry.radius, height=link.visuals[0].geometry.length)
            elif type(link.visuals[0].geometry) == Box:
                mesh = tm.primitives.Box(extents=link.visuals[0].geometry.size)
            elif type(link.visuals[0].geometry) == Sphere:
                mesh = tm.primitives.Sphere(
                    radius=link.visuals[0].geometry.radius)
            else:
                print(type(link.visuals[0].geometry))
                raise NotImplementedError
            
            # 获取缩放、旋转和平移变换
            try:
                scale = np.array(link.visuals[0].geometry.scale).reshape([1, 3])
            except:
                scale = np.array([[1, 1, 1]])
            try:
                rotation = transforms3d.euler.euler2mat(*link.visuals[0].origin.rpy)
                translation = np.reshape(link.visuals[0].origin.xyz, [1, 3])
            except AttributeError:
                rotation = transforms3d.euler.euler2mat(0, 0, 0)
                translation = np.array([[0, 0, 0]])

            # 在网格表面采样点（用于碰撞检测）
            # 不同机器人使用不同的采样密度
            if self.robot_name == 'shadowhand':
                pts, pts_face_index = trimesh.sample.sample_surface(mesh=mesh, count=64)
                pts_normal = np.array([mesh.face_normals[x] for x in pts_face_index], dtype=float)
            else:
                pts, pts_face_index = trimesh.sample.sample_surface(mesh=mesh, count=128)
                pts_normal = np.array([mesh.face_normals[x] for x in pts_face_index], dtype=float)

            # 对特定机器人的特定链接使用体积采样（如手掌）
            if self.robot_name == 'barrett':
                if link.name in ['bh_base_link']:
                    pts = trimesh.sample.volume_mesh(mesh=mesh, count=1024)
                    pts_normal = np.array([[0., 0., 1.] for x in range(pts.shape[0])], dtype=float)
            if self.robot_name == 'ezgripper':
                if link.name in ['left_ezgripper_palm_link']:
                    pts = trimesh.sample.volume_mesh(mesh=mesh, count=1024)
                    pts_normal = np.array([[1., 0., 0.] for x in range(pts.shape[0])], dtype=float)
            if self.robot_name == 'robotiq_3finger':
                if link.name in ['gripper_palm']:
                    pts = trimesh.sample.volume_mesh(mesh=mesh, count=1024)
                    pts_normal = np.array([[0., 0., 1.] for x in range(pts.shape[0])], dtype=float)

            # 应用缩放和坐标变换
            pts *= scale
            # ShadowHand需要特殊的坐标系转换（Y轴翻转）
            if robot_name == 'shadowhand':
                pts = pts[:, [0, 2, 1]]
                pts_normal = pts_normal[:, [0, 2, 1]]
                pts[:, 1] *= -1
                pts_normal[:, 1] *= -1

            # 应用旋转和平移，转换为齐次坐标
            pts = np.matmul(rotation, pts.T).T + translation
            pts = np.concatenate([pts, np.ones([len(pts), 1])], axis=-1)
            pts_normal = np.concatenate([pts_normal, np.ones([len(pts_normal), 1])], axis=-1)
            
            # 存储为PyTorch张量并复制batch维度
            self.surface_points[link.name] = torch.from_numpy(pts).to(device).float().unsqueeze(0).repeat(batch_size, 1, 1)
            self.surface_points_normal[link.name] = torch.from_numpy(pts_normal).to(device).float().unsqueeze(0).repeat(batch_size, 1, 1)

            # 存储可视化网格数据
            self.mesh_verts[link.name] = np.array(mesh.vertices) * scale
            if robot_name == 'shadowhand':
                self.mesh_verts[link.name] = self.mesh_verts[link.name][:, [0, 2, 1]]
                self.mesh_verts[link.name][:, 1] *= -1
            self.mesh_verts[link.name] = np.matmul(rotation, self.mesh_verts[link.name].T).T + translation
            self.mesh_faces[link.name] = np.array(mesh.faces)

        # 提取旋转关节信息并计算关节限制参数
        self.revolute_joints = []
        for i in range(len(self.robot_full.joints)):
            if self.robot_full.joints[i].joint_type == 'revolute':
                self.revolute_joints.append(self.robot_full.joints[i])
        
        # 计算关节的中点、方差和上下限（用于约束优化）
        self.revolute_joints_q_mid = []
        self.revolute_joints_q_var = []
        self.revolute_joints_q_upper = []
        self.revolute_joints_q_lower = []
        for i in range(len(self.robot.get_joint_parameter_names())):
            for j in range(len(self.revolute_joints)):
                if self.revolute_joints[j].name == self.robot.get_joint_parameter_names()[i]:
                    joint = self.revolute_joints[j]
            assert joint.name == self.robot.get_joint_parameter_names()[i]
            self.revolute_joints_q_mid.append((joint.limit.lower + joint.limit.upper) / 2)
            self.revolute_joints_q_var.append(((joint.limit.upper - joint.limit.lower) / 2) ** 2)
            self.revolute_joints_q_lower.append(joint.limit.lower)
            self.revolute_joints_q_upper.append(joint.limit.upper)

        # 转换为张量并复制batch维度
        self.revolute_joints_q_lower = torch.Tensor(self.revolute_joints_q_lower).repeat([self.batch_size, 1]).to(device)
        self.revolute_joints_q_upper = torch.Tensor(self.revolute_joints_q_upper).repeat([self.batch_size, 1]).to(device)

        self.current_status = None  # 当前运动学状态
        self.scale = hand_scale  # 手部缩放比例

    def update_kinematics(self, q):
        """
        更新手部运动学状态。
        
        Args:
            q: 配置向量 [B, 9+N]，包含全局平移(3)、全局旋转6D表示(6)、关节角度(N)
        """
        self.global_translation = q[:, :3]  # 全局平移
        self.global_rotation = robust_compute_rotation_matrix_from_ortho6d(q[:, 3:9])  # 6D旋转->旋转矩阵
        self.current_status = self.robot.forward_kinematics(q[:, 9:])  # 计算正向运动学

    def get_surface_points(self, q=None, downsample=True):
        """
        获取手部表面点（世界坐标系）。
        
        Args:
            q: 配置向量，若为None则使用当前状态
            downsample: 是否下采样（当前未启用）
        
        Returns:
            surface_points: [B, N, 3] 表面点云
        """
        if q is not None:
            self.update_kinematics(q)
        surface_points = []

        # 将所有链接的表面点变换到世界坐标系
        for link_name in self.surface_points:
            trans_matrix = self.current_status[link_name].get_matrix()
            surface_points.append(
                torch.matmul(trans_matrix, self.surface_points[link_name].transpose(1, 2)).transpose(1, 2)[..., :3])
        
        surface_points = torch.cat(surface_points, 1)
        # 应用全局旋转和平移
        surface_points = torch.matmul(self.global_rotation.float(), surface_points.transpose(1, 2)).transpose(1, 2) + self.global_translation.unsqueeze(1)
        return surface_points * self.scale

    def get_palm_points(self, q=None):
        """
        获取手掌表面点（世界坐标系）。
        
        Args:
            q: 配置向量，若为None则使用当前状态
        
        Returns:
            surface_points: [B, N, 3] 手掌表面点云
        """
        if q is not None:
            self.update_kinematics(q)
        surface_points = []

        # 根据机器人类型确定手掌链接名称
        if self.robot_name == 'shadowhand':
            link_name = 'palm'
        elif self.robot_name == 'allegro' or self.robot_name == 'allegro_right':
            link_name = 'base_link'
        # =================== 【修改】 ===================
        elif self.robot_name == 'inspire_hand':
            link_name = 'R_hand_base_link' 
        
        trans_matrix = self.current_status[link_name].get_matrix()
        surface_points.append(
            torch.matmul(trans_matrix, self.surface_points[link_name].transpose(1, 2)).transpose(1, 2)[..., :3])
        surface_points = torch.cat(surface_points, 1)
        surface_points = torch.matmul(self.global_rotation, surface_points.transpose(1, 2)).transpose(1, 2) + self.global_translation.unsqueeze(1)
        return surface_points * self.scale

    def get_palm_toward_point(self, q=None):
        """
        获取手掌朝向点（用于确定抓取方向）。
        
        Args:
            q: 配置向量，若为None则使用当前状态
        
        Returns:
            palm_toward_point: [B, 3] 手掌朝向向量
        """
        if q is not None:
            self.update_kinematics(q)

        # 根据机器人类型确定手掌链接名称
        if self.robot_name == 'shadowhand':
            link_name = 'palm'
        elif self.robot_name == 'allegro' or self.robot_name == 'allegro_right':
            link_name = 'base_link'
        # =================== 【修改】 ===================
        elif self.robot_name == 'inspire_hand':
            link_name = 'R_hand_base_link'
        
        trans_matrix = self.current_status[link_name].get_matrix()
        palm_toward_point = torch.matmul(trans_matrix, self.palm_toward.transpose(1, 2)).transpose(1, 2)[..., :3]
        palm_toward_point = torch.matmul(self.global_rotation, palm_toward_point.transpose(1, 2)).transpose(1, 2)

        return palm_toward_point.squeeze(1)

    def get_palm_center_and_toward(self, q=None):
        """
        获取手掌中心点和朝向点。
        
        Args:
            q: 配置向量，若为None则使用当前状态
        
        Returns:
            palm_center_point: [B, 3] 手掌中心（表面点均值）
            palm_toward_point: [B, 3] 手掌朝向
        """
        if q is not None:
            self.update_kinematics(q)

        palm_surface_points = self.get_palm_points()
        palm_toward_point = self.get_palm_toward_point()

        palm_center_point = torch.mean(palm_surface_points, dim=1, keepdim=False)
        return palm_center_point, palm_toward_point

    def get_surface_points_and_normals(self, q=None):
        """
        获取手部表面点和法线（世界坐标系）。
        
        Args:
            q: 配置向量，若为None则使用当前状态
        
        Returns:
            surface_points: [B, N, 3] 表面点云
            surface_normals: [B, N, 3] 表面法线
        """
        if q is not None:
            self.update_kinematics(q=q)
        surface_points = []
        surface_normals = []

        # 变换所有链接的表面点和法线到世界坐标系
        for link_name in self.surface_points:
            trans_matrix = self.current_status[link_name].get_matrix()
            surface_points.append(
                torch.matmul(trans_matrix, self.surface_points[link_name].transpose(1, 2)).transpose(1, 2)[..., :3])
            surface_normals.append(
                torch.matmul(trans_matrix, self.surface_points_normal[link_name].transpose(1, 2)).transpose(1, 2)[..., :3])
        
        surface_points = torch.cat(surface_points, 1)
        surface_normals = torch.cat(surface_normals, 1)
        # 应用全局变换
        surface_points = torch.matmul(self.global_rotation, surface_points.transpose(1, 2)).transpose(1, 2) + self.global_translation.unsqueeze(1)
        surface_normals = torch.matmul(self.global_rotation, surface_normals.transpose(1, 2)).transpose(1, 2)

        return surface_points * self.scale, surface_normals

    def get_meshes_from_q(self, q=None, i=0):
        """
        获取变换后的网格（用于可视化或碰撞检测）。
        
        Args:
            q: 配置向量，若为None则使用当前状态
            i: batch索引
        
        Returns:
            data: Trimesh对象列表
        """
        data = []
        if q is not None: 
            self.update_kinematics(q)
        
        # 对每个链接应用变换并创建Trimesh对象
        for idx, link_name in enumerate(self.mesh_verts):
            trans_matrix = self.current_status[link_name].get_matrix()
            trans_matrix = trans_matrix[min(len(trans_matrix) - 1, i)].detach().cpu().numpy()
            v = self.mesh_verts[link_name]
            transformed_v = np.concatenate([v, np.ones([len(v), 1])], axis=-1)
            transformed_v = np.matmul(trans_matrix, transformed_v.T).T[..., :3]
            transformed_v = np.matmul(self.global_rotation[i].detach().cpu().numpy(),
                                      transformed_v.T).T + np.expand_dims(
                self.global_translation[i].detach().cpu().numpy(), 0)
            transformed_v = transformed_v * self.scale
            f = self.mesh_faces[link_name]
            data.append(tm.Trimesh(vertices=transformed_v, faces=f))
        return data

    def get_plotly_data(self, q=None, i=0, color='lightblue', opacity=1.):
        """
        获取Plotly可视化数据。
        
        Args:
            q: 配置向量，若为None则使用当前状态
            i: batch索引
            color: 网格颜色
            opacity: 透明度
        
        Returns:
            data: Plotly Mesh3d对象列表
        """
        data = []
        if q is not None: 
            self.update_kinematics(q)
        
        # 为每个链接创建Plotly Mesh3d对象
        for idx, link_name in enumerate(self.mesh_verts):
            trans_matrix = self.current_status[link_name].get_matrix()
            trans_matrix = trans_matrix[min(len(trans_matrix) - 1, i)].detach().cpu().numpy()
            v = self.mesh_verts[link_name]
            transformed_v = np.concatenate([v, np.ones([len(v), 1])], axis=-1)
            transformed_v = np.matmul(trans_matrix, transformed_v.T).T[..., :3]
            transformed_v = np.matmul(self.global_rotation[i].detach().cpu().numpy(),
                                      transformed_v.T).T + np.expand_dims(
                self.global_translation[i].detach().cpu().numpy(), 0)
            transformed_v = transformed_v * self.scale
            f = self.mesh_faces[link_name]
            data.append(
                go.Mesh3d(x=transformed_v[:, 0], y=transformed_v[:, 1], z=transformed_v[:, 2], 
                         i=f[:, 0], j=f[:, 1], k=f[:, 2], color=color, opacity=opacity))
        return data
 
 
def get_handmodel(batch_size, device, hand_scale=1., urdf_path='./data/urdf', robot='allegro_right'):
    """
    工厂函数：创建手部模型实例。
    
    Args:
        batch_size: 批处理大小
        device: 计算设备（cuda/cpu）
        hand_scale: 手部缩放比例
        urdf_path: URDF文件路径
        robot: 机器人类型（'allegro_right'或'allegro_left'）
    
    Returns:
        hand_model: HandModel实例
    """
    # 根据机器人类型选择URDF文件
    if robot == 'allegro_right':
        urdf_file = 'allegro_hand_description/allegro_hand_description_right.urdf'
    elif robot == 'allegro_left':
        urdf_file = 'allegro_hand_description/allegro_hand_description_left.urdf'
    # =================== 【修改】 ===================
    elif robot == 'inspire_hand':
            urdf_file = 'inspire_hand_description/inspire_hand_r.urdf' # 指向你转换后的 urdf
            meshes_path = os.path.join(urdf_path, 'inspire_hand_description/meshes')
    else:
        raise NotImplementedError
    
    #meshes_path = os.path.join(urdf_path, 'allegro_hand_description/meshes')
    hand_urdf_path = os.path.join(urdf_path, urdf_file)
    hand_model = HandModel(robot, hand_urdf_path, meshes_path, batch_size=batch_size, device=device, hand_scale=hand_scale)
    return hand_model


def compute_collision(obj_pcd_nor: torch.Tensor, hand_pcd: torch.Tensor):
    """
    计算手部与物体之间的碰撞（基于有符号距离）。
    
    算法逻辑：
    1. 找到手部每个点最近的物体点
    2. 计算距离和法线方向
    3. 根据点是否在物体内部（法线方向判断）确定符号
    4. 返回最大碰撞值（正值表示穿透，负值表示分离）
    
    Args:
        obj_pcd_nor: [N_obj, 6] 物体点云和法线（xyz + normal）
        hand_pcd: [B, N_hand, 3] 手部表面点
    
    Returns:
        collision_value: [B] 每个batch的碰撞值（最大穿透深度）
    """
    b = hand_pcd.shape[0]
    n_obj = obj_pcd_nor.shape[0]
    n_hand = hand_pcd.shape[1]

    obj_pcd = obj_pcd_nor[:, :3]  # 物体点坐标
    obj_nor = obj_pcd_nor[:, 3:6]  # 物体法线

    # 广播物体点云以匹配batch和手部点数量
    batch_obj_pcd = obj_pcd.unsqueeze(0).repeat(b, 1, 1).view(b, 1, n_obj, 3)
    batch_obj_pcd = batch_obj_pcd.repeat(1, n_hand, 1, 1)
    
    # 广播手部点云
    batch_hand_pcd = hand_pcd.view(b, n_hand, 1, 3).repeat(1, 1, n_obj, 1)
    
    # 计算逐点距离并找到最近物体点
    hand_obj_dist = (batch_obj_pcd - batch_hand_pcd).norm(dim=3)
    hand_obj_dist, hand_obj_indices = hand_obj_dist.min(dim=2)
    
    # 根据索引收集对应的物体点和法线
    hand_obj_points = torch.stack([obj_pcd[x, :] for x in hand_obj_indices], dim=0)
    hand_obj_normals = torch.stack([obj_nor[x, :] for x in hand_obj_indices], dim=0)
    
    # 计算符号：点积为正表示手部点在物体内部（碰撞）
    hand_obj_signs = ((hand_obj_points - hand_pcd) * hand_obj_normals).sum(dim=2)
    hand_obj_signs = torch.sign(hand_obj_signs)  # 负值无碰撞，正值有碰撞
    
    # 有符号距离：负值表示无碰撞，正值表示穿透深度
    collision_value = (hand_obj_signs * hand_obj_dist).max(dim=1).values
    return collision_value


def trans_normalize(global_trans: torch.Tensor):
    """
    将全局平移归一化到[-1, 1]范围。
    
    Args:
        global_trans: [B, 3] 原始平移值
    
    Returns:
        global_trans_norm: [B, 3] 归一化后的平移值
    """
    device = global_trans.device
    
    # 线性映射到[0, 1]，再映射到[-1, 1]
    global_trans_norm = torch.div((global_trans - _global_trans_lower.to(device)), 
                                  (_global_trans_upper.to(device) - _global_trans_lower.to(device)))
    global_trans_norm = global_trans_norm * (_NORMALIZE_UPPER - _NORMALIZE_LOWER) - (_NORMALIZE_UPPER - _NORMALIZE_LOWER) / 2
    return global_trans_norm


def trans_denormalize(global_trans: torch.Tensor):
    """
    将归一化的全局平移反归一化到原始范围。
    
    Args:
        global_trans: [B, 3] 归一化平移值
    
    Returns:
        global_trans_denorm: [B, 3] 原始平移值
    """
    device = global_trans.device
    
    # 从[-1, 1]映射回原始范围
    global_trans_denorm = global_trans + (_NORMALIZE_UPPER - _NORMALIZE_LOWER) / 2
    global_trans_denorm /= (_NORMALIZE_UPPER - _NORMALIZE_LOWER)
    global_trans_denorm = global_trans_denorm * (_global_trans_upper.to(device) - _global_trans_lower.to(device)) + _global_trans_lower.to(device)
    return global_trans_denorm


def angle_normalize(joint_angle: torch.Tensor):
    """
    将关节角度归一化到[-1, 1]范围。
    
    Args:
        joint_angle: [B, N] 原始关节角度
    
    Returns:
        joint_angle_norm: [B, N] 归一化后的关节角度
    """
    device = joint_angle.device
    
    joint_angle_norm = torch.div((joint_angle - _joint_angle_lower.to(device)), 
                                 (_joint_angle_upper.to(device) - _joint_angle_lower.to(device)))
    joint_angle_norm = joint_angle_norm * (_NORMALIZE_UPPER - _NORMALIZE_LOWER) - (_NORMALIZE_UPPER - _NORMALIZE_LOWER) / 2
    return joint_angle_norm


def angle_denormalize(joint_angle: torch.Tensor):
    """
    将归一化的关节角度反归一化到原始范围。
    
    Args:
        joint_angle: [B, N] 归一化关节角度
    
    Returns:
        joint_angle_denorm: [B, N] 原始关节角度
    """
    device = joint_angle.device
    
    joint_angle_denorm = joint_angle + (_NORMALIZE_UPPER - _NORMALIZE_LOWER) / 2
    joint_angle_denorm /= (_NORMALIZE_UPPER - _NORMALIZE_LOWER)
    joint_angle_denorm = joint_angle_denorm * (_joint_angle_upper.to(device) - _joint_angle_lower.to(device)) + _joint_angle_lower.to(device)
    return joint_angle_denorm


if __name__ == '__main__':
    from utils.plotly_utils import plot_point_cloud
    
    # 设置随机种子保证可复现
    seed = 0
    np.random.seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建手部模型实例
    hand_model = get_handmodel(1, 'cuda', robot='inspire_hand')
    print(len(hand_model.robot.get_joint_parameter_names()))

    # 获取关节限制
    joint_lower = np.array(hand_model.revolute_joints_q_lower.cpu().reshape(-1))
    joint_upper = np.array(hand_model.revolute_joints_q_upper.cpu().reshape(-1))
    print(joint_lower, joint_upper)
    
    # 构造测试配置：全局位姿(9) + 关节角度(16)
    joint_mid = (joint_lower + joint_upper) / 2
    joints_q = (joint_mid + joint_lower) / 2
    q = torch.from_numpy(np.concatenate([np.array([0.06, 0.10, -0.02, 0.51, 0.01, 0.35, -0.2, 0.66, 0.34]), joint_mid])).unsqueeze(0).to(device).to(torch.float32)
    
    # 获取可视化数据并显示
    data = hand_model.get_plotly_data(q=q, opacity=0.5)
    palm_center_point, palm_toward_point = hand_model.get_palm_center_and_toward()
    # =================== 【修改】 ===================
    # data.append(plot_point_cloud((palm_toward_point * 0.1).cpu() + palm_center_point.cpu(), color='black'))
    # data.append(plot_point_cloud(palm_center_point.cpu(), color='red'))
    palm_center_point, _ = hand_model.get_palm_center_and_toward()
    trans_matrix = hand_model.current_status['R_hand_base_link'].get_matrix()
    
    # 定义 6 个方向向量和对应的颜色
    vecs = [
        ([1., 0., 0., 0.], 'red', '正X (红色)'),
        ([-1., 0., 0., 0.], 'magenta', '负X (紫红色)'),
        ([0., 1., 0., 0.], 'green', '正Y (绿色)'),
        ([0., -1., 0., 0.], 'yellow', '负Y (黄色)'),
        ([0., 0., 1., 0.], 'blue', '正Z (蓝色)'),
        ([0., 0., -1., 0.], 'cyan', '负Z (青色)')
    ]
    
    # 画出掌心计算的基准点（黑色中心点）
    data.append(plot_point_cloud(palm_center_point.cpu(), color='black'))
    
    print("\n--- 正在生成方向测试点 ---")
    for vec, color, name in vecs:
        # 严格对齐原代码的维度 [B, 1, 4]
        vec_tensor = torch.tensor(vec, device=device).float().reshape(1, 1, 4)
        
        # 局部到全局变换 (平移与初始旋转)
        dir_global = torch.matmul(trans_matrix, vec_tensor.transpose(1, 2)).transpose(1, 2)[..., :3]
        # 叠加手部的全局旋转
        dir_global = torch.matmul(hand_model.global_rotation.float(), dir_global.transpose(1, 2)).transpose(1, 2)
        # 压缩维度匹配坐标相加
        dir_global = dir_global.squeeze(1)
        
        # 沿着这个方向延伸 0.1 米（10cm）画一个彩色点
        test_point = palm_center_point + dir_global * 0.1
        data.append(plot_point_cloud(test_point.cpu(), color=color))
        print(f"[{color} 色点] 的方向是: {name} -> 对应代码应填: {vec}")


    fig = go.Figure(data=data)
    fig.show()