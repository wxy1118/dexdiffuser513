import torch
import os
from collections import Counter

def inspect_dataset(file_path):
    print("=" * 60)
    print(f"正在检查数据集: {os.path.basename(file_path)}")
    print("=" * 60)
    
    if not os.path.exists(file_path):
        print(f"❌ 错误: 找不到文件 {file_path}\n")
        return

    try:
        data = torch.load(file_path, map_location='cpu')
    except Exception as e:
        print(f"❌ 读取文件失败: {e}\n")
        return

    print(f"数据整体类型: {type(data)}\n")
    
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                print(f"🔑 键 (Column): '{key}'")
                print(f"    - 类型: Tensor")
                print(f"    - 形状: {list(value.shape)}")
                print(f"    - 数据类型: {value.dtype}")
            elif isinstance(value, list):
                print(f"🔑 键 (Column): '{key}'")
                print(f"    - 类型: List")
                print(f"    - 长度: {len(value)}")
                if len(value) > 0:
                    first_elem = value[0]
                    if isinstance(first_elem, torch.Tensor):
                        print(f"    - 第一个元素的形状: {list(first_elem.shape)}")
                    else:
                        print(f"    - 元素类型示例: {type(first_elem)}")
            else:
                print(f"🔑 键 (Column): '{key}' | 类型: {type(value)}")
            print("-" * 30)

        # 原始物体分布统计
        if 'object_code' in data:
            obj_codes = data['object_code']
            unique_objs = list(set(obj_codes))
            print("\n📦 [物体分布统计]")
            print(f"    - 数据集中共包含 {len(unique_objs)} 种不同的物体。")
            obj_counts = Counter(obj_codes)
            print(f"    - 动作最多的前 5 个物体及数量:")
            for obj, count in obj_counts.most_common(5):
                print(f"        * {obj} : {count} 个动作")
        else:
            print("\n📦 [物体分布统计]")
            print("    - ⚠️ 未在数据集中找到 'object_code' 列，无法统计具体物体。")

        # 按物体统计成功率（前20名）
        if 'object_code' in data and 'label' in data:
            obj_codes = data['object_code']
            labels = data['label']
            
            if len(obj_codes) != len(labels):
                print("\n⚠️ 警告: object_code 和 label 长度不一致，跳过成功率统计。")
            else:
                # 标签类型判断
                is_bool_label = False
                if isinstance(labels, torch.Tensor):
                    labels_list = labels.tolist()
                else:
                    labels_list = labels
                if len(labels_list) > 0 and isinstance(labels_list[0], bool):
                    is_bool_label = True
                
                # 统计每个物体的成功数和总样本数
                obj_stats = {}
                for obj, lbl in zip(obj_codes, labels_list):
                    if is_bool_label:
                        success = lbl
                    else:
                        success = (lbl == 1 or lbl == 1.0)
                    
                    if obj not in obj_stats:
                        obj_stats[obj] = [0, 0]
                    obj_stats[obj][1] += 1
                    if success:
                        obj_stats[obj][0] += 1
                
                # 计算成功率并生成列表
                success_rate_list = []
                for obj, (succ, total) in obj_stats.items():
                    rate = succ / total if total > 0 else 0.0
                    success_rate_list.append((obj, succ, total, rate))
                
                # 按成功率降序排序，取前20
                success_rate_list.sort(key=lambda x: x[3], reverse=True)
                top20 = success_rate_list[:20]
                
                # 计算最长物体名称的长度（用于对齐）
                max_name_len = max(len(str(obj)) for obj, _, _, _ in top20) if top20 else 0
                
                print("\n🏆 [抓取成功率最高的20种物体]")
                print(f"   排名   物体名称{' ' * (max_name_len - 4)} 成功个数/总个数      成功率")
                for idx, (obj, succ, total, rate) in enumerate(top20, 1):
                    # 使用动态列宽，不截断名称
                    print(f"   {idx:2d}.   {str(obj):<{max_name_len}}   {succ:4d}/{total:<4d}      {rate*100:6.2f}%")
                
                if len(success_rate_list) < 20:
                    print(f"   (注：数据集中仅有 {len(success_rate_list)} 种物体)")
        
        # 原始标签统计（保持不变）
        if 'label' in data:
            labels = data['label']
            if isinstance(labels, torch.Tensor):
                succ = (labels == 1).sum().item()
                fail = (labels == 0).sum().item()
                total = len(labels)
            elif isinstance(labels, list):
                if len(labels) > 0 and isinstance(labels[0], bool):
                    succ = labels.count(True)
                    fail = labels.count(False)
                else:
                    succ = sum(1 for x in labels if x == 1 or x == 1.0)
                    fail = sum(1 for x in labels if x == 0 or x == 0.0)
                total = len(labels)
            else:
                succ, fail, total = 0, 0, 0
                
            print("\n📊 [评估器标签统计]")
            print(f"    - 成功样本 (Label=1/True):  {succ}")
            print(f"    - 失败样本 (Label=0/False): {fail}")
            print(f"    - 总样本数:                 {total}")
            if total > 0:
                print(f"    - 正样本比例:               {(succ/total)*100:.2f}%")

    print("\n")

if __name__ == "__main__":
    data_dir = "../data"
    
    train_succ_path = os.path.join(data_dir, "train_succ.pt")
    eva_train_path = os.path.join(data_dir, "eva_train.pt")

    inspect_dataset(train_succ_path)
    inspect_dataset(eva_train_path)