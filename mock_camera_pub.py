import os
import rclpy
from rclpy.node import Node
from shape_msgs.msg import Mesh, MeshTriangle
from geometry_msgs.msg import Point
import open3d as o3d
import numpy as np

class MockMeshNode(Node):
    def __init__(self):
        super().__init__('mock_mesh_node')
        
        # 【核心改变】：使用专门的 Mesh 消息类型，话题改名为 dexdiff/mesh
        self.publisher_ = self.create_publisher(Mesh, 'dexdiff/mesh', 10)
        
        obj_path = "m20_screw.obj"
        if not os.path.exists(obj_path):
            self.get_logger().error(f"找不到模型文件: {obj_path}！")
            return
            
        self.get_logger().info(f"正在加载 {obj_path} 并打包为 ROS 2 Mesh 消息...")
        mesh_o3d = o3d.io.read_triangle_mesh(obj_path)
        vertices = np.asarray(mesh_o3d.vertices)
        triangles = np.asarray(mesh_o3d.triangles)
        
        # 构建 shape_msgs/Mesh 结构体
        self.mesh_msg = Mesh()
        
        # 1. 塞入所有顶点 (Vertices)
        for v in vertices:
            self.mesh_msg.vertices.append(Point(x=v[0], y=v[1], z=v[2]))
            
        # 2. 塞入所有面片连线关系 (Triangles)
        for t in triangles:
            self.mesh_msg.triangles.append(MeshTriangle(vertex_indices=[t[0], t[1], t[2]]))
            
        self.get_logger().info(f"打包完毕：包含 {len(vertices)} 个顶点和 {len(triangles)} 个面。")
        
        # 每隔 3 秒发送一次
        self.timer = self.create_timer(3.0, self.timer_callback)

    def timer_callback(self):
        self.publisher_.publish(self.mesh_msg)
        self.get_logger().info('📡 已发送一帧 M20 螺钉的【完整 Mesh 网格】数据 ...')

def main(args=None):
    rclpy.init(args=args)
    node = MockMeshNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()