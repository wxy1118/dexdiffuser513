import pickle
import numpy as np

# 替换为你实际的路径
res_path = '../outputs/bps/dexgraspnet/res_diffuser.pkl'
succ_path = '../outputs/bps/dexgraspnet/succ.pickle'

# 读取抓取姿态
with open(res_path, 'rb') as f:
    res_data = pickle.load(f)

# 读取成功结果
with open(succ_path, 'rb') as f:
    succ_data = pickle.load(f)

for obj_name in res_data['sample_qpos'].keys():
    poses = res_data['sample_qpos'][obj_name]
    succs = np.array(succ_data[obj_name])
    
    print(f"\n物体: {obj_name}")
    print(f"总采样数: {len(poses)}")
    print(f"仿真通过数: {succs.sum()}")
    
    # 查看第一个抓取的详细 21 维信息
    first_pose = poses[0]
    print(f"示例抓取 (Index 0) 21维向量:\n{first_pose}")
    print(f"  - 平移 (3D): {first_pose[:3]}")
    print(f"  - 旋转 (6D): {first_pose[3:9]}")
    print(f"  - 关节 (12D): {first_pose[9:]}")