from re import T
import time

from flask.cli import F
import torch
# from FFHNet.utils import utils
from torch import nn
# from torch.optim import lr_scheduler
from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d
# from FFHNet.models import losses
from models.model.utils import get_embedder 

class ResBlock(nn.Module):
    """
    残差块（Residual Block），用于构建深层神经网络。
    
    结构：输入 -> FC -> BN -> LeakyReLU -> FC -> BN -> 残差连接 -> LeakyReLU(可选)
    如果输入输出维度不匹配，使用线性投影进行维度匹配。
    
    Attributes:
        Fin (int): 输入特征维度
        Fout (int): 输出特征维度
        n_neurons (int): 隐藏层神经元数量
    """
    
    def __init__(self, Fin, Fout, n_neurons=256):
        """初始化残差块"""
        super(ResBlock, self).__init__()
        self.Fin = Fin
        self.Fout = Fout

        # 主路径：两个全连接层+批归一化
        self.fc1 = nn.Linear(Fin, n_neurons)
        self.bn1 = nn.BatchNorm1d(n_neurons)

        self.fc2 = nn.Linear(n_neurons, Fout)
        self.bn2 = nn.BatchNorm1d(Fout)

        # 捷径连接（Shortcut）：当输入输出维度不匹配时使用
        if Fin != Fout:
            self.fc3 = nn.Linear(Fin, Fout)

        # LeakyReLU激活函数（负斜率0.2，允许少量负值通过，缓解梯度消失）
        self.ll = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x, final_nl=True):
        """
        前向传播。
        
        Args:
            x (tensor): 输入特征 [batch_size, Fin]
            final_nl (bool): 是否对输出应用最终非线性激活
        
        Returns:
            Xout (tensor): 输出特征 [batch_size, Fout]
        """
        # 捷径分支：如果维度匹配直接传递输入，否则进行线性变换
        Xin = x if self.Fin == self.Fout else self.ll(self.fc3(x))

        # 主路径
        Xout = self.fc1(x)
        Xout = self.bn1(Xout)
        Xout = self.ll(Xout)

        Xout = self.fc2(Xout)
        Xout = self.bn2(Xout)
        
        # 残差连接：主路径输出 + 捷径输入
        Xout = Xin + Xout

        # 可选的最终非线性激活
        if final_nl:
            return self.ll(Xout)
        return Xout




class DexEvaluator(nn.Module):
    """
    抓取评估网络（Dexterity Evaluator），用于预测抓取成功率。
    
    输入：物体BPS特征 + 手部位姿（平移+旋转6D+关节配置）
    输出：抓取成功的概率（0-1之间）
    
    网络结构：3层残差块，带跳跃连接和Dropout正则化
    
    Attributes:
        cfg: 配置对象
        n_neurons (int): 隐藏层神经元数量（默认512）
        in_bps (int): BPS特征维度（默认4096）
        in_pose (int): 位姿输入维度（默认9：平移3+旋转6D）
        dtype: 数据类型
        device: 计算设备
        pos_enc_multires (list): 位置编码的频率数量列表，用于多分辨率编码
    """
    
    def __init__(self,
                 cfg=None,
                 n_neurons=512,
                 in_bps=4096,
                 in_pose=6 + 3,  # 旋转6D表示 + 平移3D
                 dtype=torch.float32,
                 device='cuda',
                 pos_enc_multires=None,
                 **kwargs):
        """初始化抓取评估网络"""
        super(DexEvaluator, self).__init__()
        self.cfg = cfg
        self.device = device
        self.pos_enc_multires = pos_enc_multires
        self.use_bn = False  # 是否使用批归一化（当前关闭）
        self.use_drop_out = True  # 是否使用Dropout正则化

        # # 计算输入维度：BPS特征 + 位姿特征（可能包含位置编码）
        # if pos_enc_multires is None:
        #     # 无位置编码：直接使用原始维度
        #     in_dim = in_bps + in_pose + 16  # 16为关节角度维度
        # else:
        #     # 使用位置编码：对平移(3D)、旋转(6D)、关节(16D)分别编码后拼接
        #     self.embed_fn = []  # 存储各维度的编码函数
        #     out_dim_embd = 0
        #     x_dims = [3, 6, 16]  # 平移、旋转、关节的原始维度

        # =================== 【修改】 ===================
        # 计算输入维度：BPS特征 + 位姿特征（可能包含位置编码）
        if pos_enc_multires is None:
            # 无位置编码：直接使用原始维度
            in_dim = in_bps + in_pose + 12  # 16为关节角度维度
        else:
            # 使用位置编码：对平移(3D)、旋转(6D)、关节(16D)分别编码后拼接
            self.embed_fn = []  # 存储各维度的编码函数
            out_dim_embd = 0
            x_dims = [3, 6, 12]  # 平移、旋转、关节的原始维度
            
            for i, pos_enc in enumerate(pos_enc_multires):
                # 获取位置编码函数和输出维度
                embed_fn, out_dim = get_embedder(pos_enc, in_dim=x_dims[i])
                out_dim_embd += out_dim
                self.embed_fn.append(embed_fn)
            
            # 总输入维度 = BPS + 编码后的位姿特征
            in_dim = in_bps + out_dim_embd
            
        # 可选的输入批归一化（当前未使用）
        if self.use_bn:
            self.bn1 = nn.BatchNorm1d(in_dim)
        
        # 三层残差块，每层都拼接原始输入（DenseNet风格连接）
        self.rb1 = ResBlock(in_dim, n_neurons)
        self.rb2 = ResBlock(in_dim + n_neurons, n_neurons)  # 跳跃连接：输入+第一层输出
        self.rb3 = ResBlock(in_dim + n_neurons, n_neurons)  # 跳跃连接：输入+第二层输出
        
        # 输出层：预测成功概率
        self.out_success = nn.Linear(n_neurons, 1)
        self.dout = nn.Dropout(0.2)  # Dropout正则化（丢弃率20%）
        self.sigmoid = nn.Sigmoid()  # 将输出压缩到[0,1]范围
        
        self.dtype = dtype
        # 二元交叉熵损失函数（用于训练）
        self.BCE_loss = torch.nn.BCELoss(reduction='mean')

    def compute_loss(self, pred_success_p, gt_label):
        """
        计算二元交叉熵损失（预测成功率 vs 真实标签）。
        
        损失权重为10倍，用于平衡正负样本或增强梯度信号。
        
        Args:
            pred_success_p (tensor): 预测的成功概率 [batch_size, 1]
            gt_label (tensor): 真实标签（0或1） [batch_size, 1]
        
        Returns:
            bce_loss_val (tensor): 标量损失值
        """
        bce_loss_val = 10. * self.BCE_loss(pred_success_p, gt_label)
        return bce_loss_val
        
    
    def adapt_rot6d_to_9d(self, x):
        """
        将6D旋转表示转换为9D（3x3旋转矩阵展平）。
        
        用于兼容需要完整旋转矩阵的输入格式。
        
        Args:
            x (tensor): 输入向量，包含 [rot6d(6), trans(3), joints(16)] 等
        
        Returns:
            eva_input (tensor): 转换后的向量 [rot9d(9), trans(3), joints(16)]
        """
        rot6d = x[:, 3:9]  # 提取6D旋转表示
        # 转换为3x3旋转矩阵并展平为9D
        rot9d = robust_compute_rotation_matrix_from_ortho6d(rot6d).view(-1, 9)
        # 拼接：旋转9D + 平移3D + 关节配置
        eva_input = torch.cat([rot9d, x[:, :3], x[:, 9:]], dim=1)
        return eva_input

    def forward(self, data):
        """
        前向传播：评估给定抓取的成功率。
        
        网络流程：
        1. 拼接BPS特征和位姿特征（可能应用位置编码）
        2. 通过三层残差块（带跳跃连接和Dropout）
        3. 输出层预测成功概率（Sigmoid激活）
        
        Args:
            data (dict): 输入数据字典，包含：
                - 'obj_bps': 物体BPS特征 [batch_size, 4096]
                - 'x_t': 位姿向量 [batch_size, 25] (trans3 + rot6d + joints16)
                - 'label' (可选): 真实标签，用于计算损失
        
        Returns:
            out_dict (dict): 包含：
                - 'p_success': 预测成功概率 [batch_size, 1]
                - 'loss': 损失值（如果提供了label），否则为None
        """
        # 提取真实标签（如果存在，用于训练阶段）
        if 'label' in data.keys():
            gt_label = data["label"].to(dtype=self.dtype, device=self.device).unsqueeze(-1)

        # 构建输入特征向量
        if self.pos_enc_multires is None:
            # 无位置编码：直接拼接BPS和原始位姿
            X = torch.cat([data['obj_bps'], data['x_t']], dim=1).to(dtype=self.dtype, device=self.device).contiguous()
        else:
            # 有位置编码：对各部分分别编码后拼接
            # 平移部分（3D）编码
            embedded_trans = self.embed_fn[0](data['x_t'][:, :3]).to(dtype=self.dtype, device=self.device)
            # 旋转部分（6D）编码
            embedded_rot = self.embed_fn[1](data['x_t'][:, 3:9]).to(dtype=self.dtype, device=self.device)
            # 关节部分（16D）编码
            embedded_joint = self.embed_fn[2](data['x_t'][:, 9:]).to(dtype=self.dtype, device=self.device)
            # 拼接：BPS + 编码后的平移 + 编码后的旋转 + 编码后的关节
            X = torch.cat([data['obj_bps'], embedded_trans, embedded_rot, embedded_joint], dim=1).to(dtype=self.dtype, device=self.device).contiguous()

        # 可选的输入批归一化
        if self.use_bn:
            X0 = self.bn1(X)
        else:
            X0 = X  # 保留原始输入用于跳跃连接
        
        # 第一层残差块
        X = self.rb1(X)
        if self.use_drop_out:
            X = self.dout(X)  # 应用Dropout防止过拟合
        
        # 第二层残差块（跳跃连接：当前特征 + 原始输入）
        X = self.rb2(torch.cat([X, X0], dim=1))
        if self.use_drop_out:
            X = self.dout(X)
        
        # 第三层残差块（跳跃连接：当前特征 + 原始输入）
        X = self.rb3(torch.cat([X, X0], dim=1))
        if self.use_drop_out:
            X = self.dout(X)
        
        # 输出层：预测原始logits
        X = self.out_success(X)
        # Sigmoid激活得到概率
        p_success = self.sigmoid(X)

        # 计算损失（仅在训练阶段）
        if 'label' in data.keys():
            loss = self.compute_loss(p_success, gt_label)
        else:
            loss = None

        # 封装输出结果
        out_dict = {
            'p_success': p_success,
            'loss': loss
        }

        return out_dict