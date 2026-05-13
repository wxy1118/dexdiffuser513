import os
import pickle
# import trimesh
import torch
from torch.utils.data import Dataset, DataLoader
from omegaconf import DictConfig
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d
from utils.handmodel import angle_normalize, trans_normalize

from tqdm import tqdm

class DexGraspNetEvaluatorDataset(Dataset):
    """
    用于评估器 (Evaluator) 训练的数据集类。
    提供抓取姿态(正样本和负样本)以及对应的物体BPS(Basis Point Set)特征。
    """
    def __init__(self, cfg:DictConfig, mode:str = 'train') -> None:
        super(DexGraspNetEvaluatorDataset, self).__init__()

        self.mode = mode
        self.split = []
        # 加载数据集划分(train或test)
        with open(f'dataset/{mode}_split.txt', 'r') as f:
            for line in f:
                self.split.append(line.strip())
        self.data_root = cfg.task.dataset.data_root
        self.frames = []
        self.num_partial = 10 # 对应不同视角的局部点云/BPS特征的数量
        self.normalize_x = cfg.task.dataset.normalize_x
        self.normalize_x_trans = cfg.task.dataset.normalize_x_trans

        self._pre_load_data()
        
    def _pre_load_data(self):
        # 预加载带标签的抓取数据和物体BPS特征字典
        #grasp_dataset = torch.load(os.path.join(self.data_root, f'regenerate/eva_{self.mode}.pt'))
        # =================== 【修改】 ===================
        grasp_dataset = torch.load(os.path.join(self.data_root, f'eva_{self.mode}.pt'))
        self.object_bps = torch.load(os.path.join(self.data_root,'obj_bps_dist_full_mca.pt'))

        label_tensor=torch.tensor(grasp_dataset['label'])
        print(f"in total: {label_tensor.shape[0]}, succ: {label_tensor.sum()}" )

        for i,grasp in tqdm(enumerate(grasp_dataset['grasp_data']), total=len(grasp_dataset['grasp_data'])):
            # 拆解抓取状态参数：前3维平移，接6维6D旋转表示，剩下的为手指关节角度
            joint_angle = grasp.clone().detach()[9:] # 9 for the root, 16 for allegro params
            global_trans = grasp.clone().detach()[:3]
            rot_6d = grasp.clone().detach()[3:9]

            # 关节角度和平移的归一化处理
            if self.normalize_x:
                joint_angle = angle_normalize(joint_angle)
            if self.normalize_x_trans:
                global_trans = trans_normalize(global_trans)

            # 重新拼接并开启梯度计算 (用于后续Refine阶段计算相对于抓取状态的梯度)
            grasp = torch.cat([global_trans,rot_6d, joint_angle], dim=0).requires_grad_(True)
                
            self.frames.append({
                                'object_name': grasp_dataset['object_code'][i],
                                'grasp': grasp,
                                'object_scale': grasp_dataset['object_scales'][i],
                                'label': torch.tensor(grasp_dataset['label'][i]).float()}
                                )
        print(f'Finishing Pre-load in DexGraspNetAllegro, {len(self.frames)} grasp in total')

    def __len__(self):
        # 实际数据集大小 = 抓取姿态数量 * 局部视角数量
        return len(self.frames) * self.num_partial
    
    def __getitem__(self, index):
        # 通过取余和整除计算抓取帧索引(frame_index)和视角索引(pc_index)
        frame_index = index // self.num_partial
        pc_index = index % self.num_partial
        frame = self.frames[frame_index]
        scene_id = frame['object_name']

        data = {
                'label': frame['label'], # 抓取质量标签 (成功为1，失败为0)
                'obj_name':frame['object_name'],
                'x_t': frame['grasp'] # 灵巧手的位姿与关节参数
                }
        
        # 格式化物体的缩放比例，并以此提取匹配的BPS特征
        # obj_scale = frame['object_scale'].item()
        if hasattr(frame['object_scale'], 'item'):
            obj_scale = frame['object_scale'].item()
        else:
            obj_scale = float(frame['object_scale'])

        #rounded_obj_scale = "{:.2f}".format(obj_scale)
        rounded_obj_scale = '1.0'
        if rounded_obj_scale == '0.10':
            rounded_obj_scale = '0.1'
        
        # 从字典中提取特定物体、特定尺度、特定视角下的BPS特征
        obj_bps = self.object_bps[scene_id][rounded_obj_scale][pc_index]
        data['obj_bps'] = obj_bps.squeeze().cpu()

        return data
    
    def get_dataloader(self, **kwargs):
        return DataLoader(self, **kwargs)