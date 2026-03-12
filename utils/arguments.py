'''
Author: wangziyuan 13536655301
Date: 2024-04-10 22:55:27
LastEditors: wangziyuan 13536655301
LastEditTime: 2024-05-09 16:16:12
'''

import argparse
import time
now = time.strftime('%m%d-%H%M%S', time.localtime())

def get_args():
    parser = argparse.ArgumentParser(description="Running time configurations")
    
    parser.add_argument('--model_path', type=str, default="FR5_Reinforcement-learning-master\\my_models\\PPO\\best_model.zip")
    parser.add_argument('--test_num', type=int, default=100)
    parser.add_argument('--gui', type=bool, default=False)
    parser.add_argument('--models_dir', type=str, default=f"FR5_Reinforcement-learning-master\\my_models\\PPO\\"+now)
    parser.add_argument('--logs_dir', type=str, default=f"FR5_Reinforcement-learning-master\\my_logs\\PPO\\"+now)
    parser.add_argument('--checkpoints', type=str, default=f"FR5_Reinforcement-learning-master\\my_checkpoints\\PPO\\"+now)
    parser.add_argument('--test', type=str, default=f"FR5_Reinforcement-learning-master\\my_logs\\test\\"+now)
    parser.add_argument('--timesteps', type=int, default=32768) # n_steps=2048, n_epochs=10, PPO更新需要的总步数为2048*16=32768

    # 可使用：args.model_path
    args = parser.parse_args()
   
    # 可使用：kwargs["model_path"]
    kwargs = vars(args)

    return args, kwargs