做了测试集成

# 运行生成脚本
conda activate dexdiff
cd wxy/DexDiffuser_inspire/
python deploy_sim_full.py 


# 发布抓取信息给话题
conda deactivate

# 移除 Anaconda 路径，保留 ROS2 相关路径
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/gazebo-11/plugins:/opt/ros/humble/opt/rviz_ogre_vendor/lib:/opt/ros/humble/lib/x86_64-linux-gnu:/opt/ros/humble/lib:/usr/lib/x86_64-linux-gnu

# 运行你的脚本
python3 publish_results_ros2.py

# 查看话题信息
ros2 topic echo /dexdiff/outputs

# 保存信息为文本
ros2 topic echo --full-length /dexdiff/outputs > result_full.txt