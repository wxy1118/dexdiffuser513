
import torch
import pickle
import os

# =====================================================================
# 脚本 1：查看第一阶段的训练标准答案 (train_succ.pt)
# =====================================================================
def check_train_succ():
    path = '../data/train_succ.pt'  # 请替换为你的实际路径
    print(f"\n--- 读取 {path} ---")
    data = torch.load(path)
    
    # data 通常是一个字典，Key 是物体名，Value 是张量 [N, 21]
    if isinstance(data, dict):
        obj_names = list(data.keys())
        print(f"数据集中包含 {len(obj_names)} 个物体。")
        print(f"第一个物体是: {obj_names[0]}")
        first_obj_grasps = data[obj_names[0]]
        print(f"该物体拥有 {first_obj_grasps.shape[0]} 个成功姿势。")
        print(f"姿势的维度是 {first_obj_grasps.shape[1]} 维 (3平移 + 6旋转 + 12关节)。")
        print(f"第一条数据示例:\n {first_obj_grasps[0]}")

# =====================================================================
# 脚本 2：查看第二阶段的评估器题库 (evaluator_train.pt)
# =====================================================================
def check_evaluator_data():
    path = '/home/shu5/wxy/DexDiffuser_inspire5/data/eva_train.pt' # 请替换为你的实际路径
    print(f"\n--- 读取 {path} ---")
    data = torch.load(path)
    
    print(f"评估器题库的类型是: {type(data)}")
    if isinstance(data, dict):
        print(f"它包含了这些键值对: {data.keys()}")
        # 看看里面到底有多少成功的，多少失败的
        # (具体结构取决于生成时的代码，通常会有 'labels' 或 'p_success' 键)

# =====================================================================
# 脚本 3：查看第三阶段生成的抓取结果 (res_diffuser.pkl)
# =====================================================================
def check_generated_results():
    path = '/home/shu5/wxy/DexDiffuser_inspire5/outputs/bps/dexgraspnet/res_diffuser.pkl' # 替换为你的路径
    print(f"\n--- 读取 {path} ---")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    # 核心生成的姿势都在 'sample_qpos' 这个键里
    qpos_data = data['sample_qpos']
    obj_names = list(qpos_data.keys())
    print(f"模型总共为 {len(obj_names)} 个物体生成了抓取。")
    print(f"第一个测试物体是: {obj_names[0]}")
    
    # 查看这个物体生成了多少个姿势 (通常是 200 个)
    first_obj_grasps = qpos_data[obj_names[0]]
    print(f"该物体生成了 {len(first_obj_grasps)} 个姿势。")
    print(f"姿势张量的形状: {first_obj_grasps.shape}")

# =====================================================================
# 脚本 4：查看最终物理仿真出来的成功率矩阵 (succ.pickle)
# =====================================================================
def check_simulation_results():
    path = '/home/shu5/wxy/DexDiffuser_inspire5/outputs/bps/dexgraspnet/succ.pickle' # 替换为你的路径
    print(f"\n--- 读取 {path} ---")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    obj_names = list(data.keys())
    print(f"仿真通过了 {len(obj_names)} 个物体。")
    print(f"第一个物体 {obj_names[0]} 的测试结果是:")
    # 这是一个布尔值列表 [True, False, True, ...] 长度通常为 200
    res_list = data[obj_names[0]]
    succ_count = sum(res_list)
    print(f"总计 {len(res_list)} 次抓取中，成功了 {succ_count} 次。")


if __name__ == '__main__':
    # 你想看哪个文件，就把下面对应的函数取消注释
    check_train_succ()
    #check_evaluator_data()
    #check_generated_results()
    #check_simulation_results()
    pass
