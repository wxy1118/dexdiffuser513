import os
import rclpy
from rclpy.node import Node
from shape_msgs.msg import Mesh
import subprocess
from loguru import logger

class DexGraspTriggerNode(Node):
    def __init__(self):
        super().__init__('dex_grasp_trigger_node')
        
        # 监听专门的 Mesh 话题
        self.mesh_topic = 'dexdiff/mesh'
        self.subscription = self.create_subscription(
            Mesh,
            self.mesh_topic,
            self.mesh_callback,
            10
        )
        
        self.is_processing = False 
        self.save_dir = "/home/shu5/wxy/DexDiffuser_inspire5/data/real_object/live_scan"
        os.makedirs(self.save_dir, exist_ok=True)
        
        logger.info(f"ROS 2 节点已启动，正在监听完整网格话题: {self.mesh_topic}")

    def mesh_callback(self, msg):
        if self.is_processing:
            return  
            
        self.is_processing = True
        logger.info("==================================================")
        logger.info("📦 收到完整的 Mesh 网格数据，跳过表面重建，直接落盘...")

        try:
            # 直接将 ROS Mesh 消息反向解析为 OBJ 文件
            obj_path = os.path.join(self.save_dir, "decomposed.obj")
            
            with open(obj_path, 'w') as f:
                # 写入顶点
                for v in msg.vertices:
                    f.write(f"v {v.x} {v.y} {v.z}\n")
                # 写入面片 (OBJ 的索引从 1 开始，ROS 的索引从 0 开始，所以要 +1)
                for t in msg.triangles:
                    f.write(f"f {t.vertex_indices[0]+1} {t.vertex_indices[1]+1} {t.vertex_indices[2]+1}\n")
                    
            logger.info(f"✅ Mesh 极速转存完成！文件已就绪: {obj_path}")

            # 通过 conda run 隔离唤醒核心流水线
            logger.info("🚀 正在唤醒端到端抓取与仿真验证流水线...")
            
            project_root = "/home/shu5/wxy/DexDiffuser_inspire5"
            script_path = os.path.join(project_root, "deploy_sim_full_mca.py")
            
            # 1. 复制当前系统纯净的环境变量
            import copy
            custom_env = copy.deepcopy(os.environ)
            
            # 2. 【核心魔法】：把 Conda 的库路径单独塞给 Isaac Gym 子进程
            conda_lib_path = "/home/shu5/anaconda3/envs/dexdiff/lib"
            if "LD_LIBRARY_PATH" in custom_env:
                custom_env["LD_LIBRARY_PATH"] = f"{conda_lib_path}:{custom_env['LD_LIBRARY_PATH']}"
            else:
                custom_env["LD_LIBRARY_PATH"] = conda_lib_path
            
            cmd = [
                "conda", "run", "-n", "dexdiff", 
                "python", script_path, 
                "--folder", "live_scan"
            ]
            
            # 3. 把定制好的 custom_env 传给子进程！
            result = subprocess.run(cmd, capture_output=False, text=True, cwd=project_root, env=custom_env)

            if result.returncode == 0:
                logger.success("🎯 当前网格流水线处理完毕！系统重新就绪...")
            else:
                logger.error(f"❌ 流水线执行失败，退出码: {result.returncode}")

        except Exception as e:
            logger.error(f"处理过程中发生异常: {e}")
            
        finally:
            self.is_processing = False

def main(args=None):
    rclpy.init(args=args)
    node = DexGraspTriggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()