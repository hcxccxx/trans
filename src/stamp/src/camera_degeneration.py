
import rosbag
import sys
from tqdm import tqdm 

def create_gap_in_bag(input_bag, output_bag, camera_topic, 
                     gap_start=90.0, gap_duration=10.0):
   
   
    gap_end = gap_start + gap_duration
    
    with rosbag.Bag(output_bag, 'w') as outbag:
        with rosbag.Bag(input_bag, 'r') as inbag:
            total_msgs = inbag.get_message_count()
            skipped_count = 0
            kept_count = 0
            
            print(f"处理文件: {input_bag}")
            print(f"相机话题: {camera_topic}")
            print(f"数据丢失: {gap_start}s 到 {gap_end}s")
            
            for topic, msg, t in tqdm(inbag.read_messages(), 
                                     total=total_msgs, 
                                     desc="处理进度"):
            
                msg_time = t.to_sec()
                
             
                if topic == camera_topic and 1609060334.76 + gap_start <= msg_time <= 1609060334.76 + gap_end:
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
    input_bag = "/home/hcx/下载/eee_03/eee_03.bag"  # 你的bag文件
    output_bag = "/home/hcx/下载/eee_03/eee_03_camera_degeneration.bag"
    
  
    camera_topic = "/right/image_raw"  # 先用rosbag info查看确认
    
    # 模拟数据丢失：从第90秒开始，丢失25秒
    gap_start = 90.0
    gap_duration = 25.0
    
    # 先查看bag信息确认话题
    print("先检查原始bag信息...")
    with rosbag.Bag(input_bag, 'r') as bag:
        info = bag.get_type_and_topic_info()
        print("\n话题列表:")
        for topic, topic_info in info.topics.items():
            print(f"  {topic}: {topic_info.msg_type} (消息数: {topic_info.message_count})")
    
    # 确认激光话题
    confirm = input(f"\n使用话题 '{camera_topic}' 作为相机数据? (y/n): ")
    if confirm.lower() != 'y':
        camera_topic = input("请输入正确的相机话题名: ")
    
    # 执行处理
    create_gap_in_bag(input_bag, output_bag, camera_topic, gap_start, gap_duration)