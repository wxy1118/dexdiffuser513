import pickle
import numpy as np
import os

# ================== 1. 路径配置 ==================
# 请确保这里的路径与你实际存放文件的路径一致
base_dir = '../outputs/bps/dexgraspnet'

paths = {
    'res_ori': os.path.join(base_dir, 'res_diffuser.pkl'),
    'res_succ': os.path.join(base_dir, 'res_diffuser_success_only.pkl')
}

# 输出的 txt 文件路径
output_txt_path = os.path.join(base_dir, 'data_inspection_log.txt')

# 设置 numpy 打印格式，保留 4 位小数，加宽打印行宽防止自动换行太难看
np.set_printoptions(precision=4, suppress=True, linewidth=150)

def safe_load(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)

# ================== 2. 写入日志文件 ==================
with open(output_txt_path, 'w', encoding='utf-8') as file:
    file.write("===================================================\n")
    file.write("          DexDiffuser 抓取数据检查日志 (核心定制版)  \n")
    file.write("===================================================\n\n")

    # 定义一个内部函数用来打印格式化的数据
    def write_res_diffuser_info(data, title, print_all=False):
        file.write(f"【{title}】\n")
        file.write("-" * 60 + "\n")
        if data is None:
            file.write("文件未找到或未生成。\n\n")
            return
        
        sample_qpos = data.get('sample_qpos', {})
        file.write(f"包含的物体数量: {len(sample_qpos.keys())}\n")
        
        for obj_name, poses in sample_qpos.items():
            poses_np = np.array(poses)
            num_poses = poses_np.shape[0]
            
            file.write(f"\n  [物体]: {obj_name}\n")
            file.write(f"  [抓取矩阵形状]: {poses_np.shape} (表示有 {num_poses} 个抓取数据)\n")
            
            # 核心逻辑：如果 print_all 是 True，就打印所有；否则只打印前 3 个
            max_print = num_poses if print_all else min(3, num_poses)
            
            for i in range(max_print):
                pose = poses_np[i]
                file.write(f"    --- 第 {i+1} 个抓取 ---\n")
                file.write(f"    完整 21 维: {pose}\n")
                file.write(f"    -> 平移 ([:3]) : {pose[:3]}\n")
                file.write(f"    -> 旋转 ([3:9]) : {pose[3:9]}\n")
                file.write(f"    -> 关节 ([9:])  : {pose[9:]}\n")
            
            # 如果没有全部打印，给出省略提示
            if not print_all and num_poses > 3:
                file.write(f"    ... (剩余 {num_poses - 3} 个抓取数据已省略打印) ...\n")
                
        file.write("\n" + "=" * 60 + "\n\n")

    # ---------------- 第一部分：检查原始 res_diffuser.pkl ----------------
    file.write(">>> 开始解析原始数据 (每个物体严格限制仅打印前 3 组) <<<\n\n")
    res_ori_data = safe_load(paths['res_ori'])
    write_res_diffuser_info(res_ori_data, "1】原始数据 res_diffuser.pkl", print_all=False)

    # ---------------- 第二部分：检查提纯后的 res_diffuser_success_only.pkl ----------------
    file.write(">>> 开始解析提纯数据 (全量打印所有经过物理仿真验证的成功抓取) <<<\n\n")
    res_succ_data = safe_load(paths['res_succ'])
    write_res_diffuser_info(res_succ_data, "2】纯净版成功数据 res_diffuser_success_only.pkl", print_all=True)

print(f"\n✅ 数据提取并格式化完毕！")
print(f"📄 原始文件仅保留了对比预览（前3组），成功验证文件已【全量输出】！")
print(f"📁 请在 Linux 终端或使用 VSCode 打开 {output_txt_path} 进行详细查阅。")