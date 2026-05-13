import os
import torch
import pickle
import trimesh
import argparse
import plotly.graph_objects as go

# 导入你项目中已有的手部模型和可视化工具
from utils.handmodel import get_handmodel
from utils.plotly_utils import plot_mesh

def main(args):
    # ================= 1. 加载抓取数据 =================
    if not os.path.exists(args.pkl_path):
        print(f"❌ 错误: 找不到数据文件 {args.pkl_path}")
        return

    with open(args.pkl_path, 'rb') as f:
        data = pickle.load(f)

    sample_qpos = data.get('sample_qpos', {})
    if args.obj_name not in sample_qpos:
        print(f"❌ 错误: 找不到物体 '{args.obj_name}'。")
        print(f"💡 数据中可用的物体有: {list(sample_qpos.keys())[:5]} ...")
        return

    poses = sample_qpos[args.obj_name]
    num_poses = len(poses)
    if args.idx >= num_poses or args.idx < 0:
        print(f"❌ 错误: 索引越界。物体 '{args.obj_name}' 只有 {num_poses} 个抓取数据 (索引范围: 0 ~ {num_poses-1})。")
        return

    grasp_pose = poses[args.idx]
    print(f"✅ 成功提取姿态 | 物体: '{args.obj_name}' | 索引: {args.idx}")

    # ================= 2. 加载真实尺寸物体网格 =================
    mesh_path = os.path.join(args.mesh_root, args.obj_name, "coacd", "decomposed.obj")
    if not os.path.exists(mesh_path):
        print(f"❌ 错误: 找不到物体网格文件: {mesh_path}")
        print("请检查 mesh_root 路径是否正确。")
        return

    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    # 处理由多个组件组成的网格
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([g for g in mesh.geometry.values()])
    
    # 【核心！】严格对齐 generate_bps_mca.py 中的居中逻辑
    mesh.apply_translation(-mesh.bounding_box.centroid)

    # ================= 3. 加载 Inspire 手模型 =================
    print("正在加载 Inspire 机械手运动学模型...")
    hand_model = get_handmodel(
        batch_size=1,
        device='cpu',       # 仅可视化，用 CPU 计算即可
        urdf_path=args.urdf_root,
        robot='inspire_hand'
    )

    # ================= 4. 姿态解算 (正向运动学) =================
    # 将 21 维向量转化为 [1, 21] 的张量输入手部模型
    q_tensor = torch.tensor(grasp_pose, dtype=torch.float32).unsqueeze(0)
    hand_model.update_kinematics(q=q_tensor)

    # ================= 5. Plotly 3D 渲染 =================
    print("正在生成 3D 交互界面，请在弹出的浏览器窗口中查看...")
    
    # 添加物体（浅蓝色）
    vis_data = [plot_mesh(mesh, color='lightblue', opacity=0.8)]
    # 添加机械手（粉色，包含各个指节的网格）
    vis_data += hand_model.get_plotly_data(opacity=1.0, color='pink')

    fig = go.Figure(data=vis_data)
    fig.update_layout(
        title=f"抓取可视化验证 | 物体: {args.obj_name} | 成功抓取索引: {args.idx}",
        scene=dict(
            xaxis=dict(title='X 轴', showgrid=True),
            yaxis=dict(title='Y 轴', showgrid=True),
            zaxis=dict(title='Z 轴', showgrid=True),
            aspectmode='data' # 保持真实的 x, y, z 物理比例！这是肉眼评估的关键
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    # 在默认浏览器中弹出
    fig.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化验证 Inspire 手抓取姿态")
    
    # 默认读取你的“全成功”纯净版数据
    parser.add_argument('--pkl_path', type=str, default='./outputs/bps/dexgraspnet/res_diffuser_success_only.pkl', help='抓取数据路径')
    
    # 必需参数：物体名称
    parser.add_argument('--obj_name', type=str, required=True, help='物体文件夹名，例如: mca-slotted_bolt_m10')
    
    # 可选参数：抓取索引 (默认看第 0 个)
    parser.add_argument('--idx', type=int, default=0, help='该物体的第几个抓取姿态 (从 0 开始)')
    
    # 路径参数
    parser.add_argument('--mesh_root', type=str, default='./data/meshdata', help='物体网格根目录')
    parser.add_argument('--urdf_root', type=str, default='./data/urdf', help='机器人 URDF 根目录')
    
    args = parser.parse_args()
    main(args)