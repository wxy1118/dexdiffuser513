# ==========================================================================
# 这个脚本可以根据succ.pickle的测试成功索引，筛选res_diffuser.pkl中的测试有效抓取数据
# ==========================================================================
import pickle
import numpy as np
import os

# ================== 1. 路径配置 ==================
# 请根据你的实际路径调整
base_dir = '../outputs/bps/dexgraspnet'
res_path = os.path.join(base_dir, 'res_diffuser.pkl')
succ_path = os.path.join(base_dir, 'succ.pickle')
output_path = os.path.join(base_dir, 'res_diffuser_success_only.pkl')

# ================== 2. 加载数据 ==================
with open(res_path, 'rb') as f:
    res_data = pickle.load(f)

with open(succ_path, 'rb') as f:
    succ_data = pickle.load(f)

# ================== 3. 准备新的过滤结构 ==================
filtered_res = {
    'method': res_data.get('method', 'DexDiffuser'),
    'desc': 'Filtered absolute successful grasps',
    'sample_qpos': {},
    'scale_list': []
}

total_success_count = 0

# ================== 4. 核心过滤逻辑 ==================
for obj_name, poses in res_data['sample_qpos'].items():
    if obj_name in succ_data:
        # 将数据转换为 NumPy 数组
        poses_np = np.array(poses)
        
        # 将 [0, 1, 1, 0] 转换为布尔类型的掩码 [False, True, True, False]
        succ_mask = np.array(succ_data[obj_name], dtype=bool)
        
        # 【魔法在这里】：直接使用掩码切片，只保留对应位置为 True 的行！
        successful_poses = poses_np[succ_mask]
        
        # 如果这个物体有成功抓取，才存入新字典
        if len(successful_poses) > 0:
            filtered_res['sample_qpos'][obj_name] = successful_poses
            total_success_count += len(successful_poses)
            
            # 为了保持数据结构的完整性，追加对应数量的 1.0 到 scale_list
            filtered_res['scale_list'].extend([1.0] * len(successful_poses))

# ================== 5. 导出结果 ==================
with open(output_path, 'wb') as f:
    pickle.dump(filtered_res, f)

print(f"\n✅ 过滤完成！")
print(f"🎯 共为你提纯了 {total_success_count} 个在 Isaac Gym 物理引擎中验证通过的有效抓取姿态！")
print(f"📁 纯净版数据集已保存至: {output_path}")