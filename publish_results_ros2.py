#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
独立的 ROS 2 结果发布节点
此脚本需要使用系统自带的 Python 3.10 (即 ROS 2 原生环境) 运行
"""

import os
import json
import pickle
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class DexDiffPublisher(Node):
    def __init__(self, pkl_path):
        super().__init__('dexdiff_result_publisher')
        self.publisher_ = self.create_publisher(String, '/dexdiff/outputs', 10)
        self.pkl_path = pkl_path
        
        # 创建一个定时器，每 2 秒读取并发布一次（或者你也可以改成只发布一次）
        self.timer = self.create_timer(2.0, self.publish_grasps)
        self.get_logger().info(f"🟢 独立 ROS 2 发布节点已启动，正在监听文件: {self.pkl_path}")

    def publish_grasps(self):
        if not os.path.exists(self.pkl_path):
            self.get_logger().warning("等待抓取结果文件生成...")
            return

        try:
            # 读取 pkl 文件 (此时只依赖 numpy，不依赖 torch/isaacgym)
            with open(self.pkl_path, 'rb') as f:
                data = pickle.load(f)
                
            # 转换为可以进行 JSON 序列化的格式
            json_ready_dict = {
                'object_name': data['object_name'],
                'mesh_scale': data['mesh_scale'],
                'center_offset': data['center_offset'],
                'successful_grasps': data['successful_grasps'].tolist()
            }
            
            msg = String()
            msg.data = json.dumps(json_ready_dict)
            
            self.publisher_.publish(msg)
            self.get_logger().info(f"📡 成功发布 {len(data['successful_grasps'])} 个实物抓取姿态到话题 /dexdiff/outputs")
            
        except Exception as e:
            self.get_logger().error(f"读取或发布失败: {e}")

def main(args=None):
    rclpy.init(args=args)
    
    # 替换为你实际的 pkl 文件路径
    target_pkl = "/home/shu5/wxy/DexDiffuser_inspire5/outputs/real_test/sim_validated_grasps.pkl"
    
    node = DexDiffPublisher(target_pkl)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()