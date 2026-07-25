
import rosbag
import sys
from tqdm import tqdm 

def create_gap_in_bag(input_bag, output_bag, lidar_topic, 
                     gap_start=90.0, gap_duration=10.0):
    """
    在bag文件中创建激光数据间隙
    
    Args:
        input_bag: 输入bag文件路径
        output_bag: 输出bag文件路径
        lidar_topic: 激光点云话题名
        gap_start: 数据丢失开始时间(秒)
        gap_duration: 丢失持续时间(秒)
    """
    gap_end = gap_start + gap_duration
    
    with rosbag.Bag(output_bag, 'w') as outbag:
        with rosbag.Bag(input_bag, 'r') as inbag:
            total_msgs = inbag.get_message_count()
            skipped_count = 0
            kept_count = 0
            
            print(f"处理文件: {input_bag}")
            print(f"激光话题: {lidar_topic}")
            print(f"数据丢失: {gap_start}s 到 {gap_end}s")
            
            for topic, msg, t in tqdm(inbag.read_messages(), 
                                     total=total_msgs, 
                                     desc="处理进度"):
                # # 获取消息时间
                # if hasattr(msg, 'header') and msg.header.stamp.secs > 0:
                #     msg_time = msg.header.stamp.to_sec()
                # else:
                msg_time = t.to_sec()
                
                # 如果是激光数据且在丢失时间段内，跳过
                if topic == lidar_topic and 1609054398.70 + gap_start <= msg_time <= 1609054398.70 + gap_end:
                    skipped_count += 1
                    continue
                
                outbag.write(topic, msg, t)
                kept_count += 1
            
            print(f"\n处理完成:")
            print(f"  原始消息数: {total_msgs}")
            print(f"  保留消息数: {kept_count}")
            print(f"  跳过消息数: {skipped_count}")
            print(f"  输出文件: {output_bag}")

if __name__ == '__main__':
    # 配置参数
    input_bag = "/home/hcx/下载/sbs_01/sbs_01.bag"  # 你的bag文件
    output_bag = "/home/hcx/下载/sbs_01/sbs_01_lidar_degeneration.bag"
    
    # NTU VIRAL数据集通常的激光话题
    lidar_topic = "/os1_cloud_node1/points"  # 先用rosbag info查看确认
    
    # 模拟数据丢失：从第90秒开始，丢失10秒
    gap_start = 90.0
    gap_duration = 10.0
    
    # 先查看bag信息确认话题
    print("先检查原始bag信息...")
    with rosbag.Bag(input_bag, 'r') as bag:
        info = bag.get_type_and_topic_info()
        print("\n话题列表:")
        for topic, topic_info in info.topics.items():
            print(f"  {topic}: {topic_info.msg_type} (消息数: {topic_info.message_count})")
    
    # 确认激光话题
    confirm = input(f"\n使用话题 '{lidar_topic}' 作为激光数据? (y/n): ")
    if confirm.lower() != 'y':
        lidar_topic = input("请输入正确的激光话题名: ")
    
    # 执行处理
    create_gap_in_bag(input_bag, output_bag, lidar_topic, gap_start, gap_duration)