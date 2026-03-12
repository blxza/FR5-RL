'''
 @Author: Prince Wang 
 @Date: 2024-02-22 
 @Last Modified by:   Prince Wang 
 @Last Modified time: 2023-10-24 23:04:04 
'''

'''
奖励函数设计
距离：夹爪中心和目标中心之间的距离，距离小于0.02、无碰撞、步数小于100时认为成功，奖励1000
距离靠近奖励：1000*靠近距离
姿态奖励：（-90,0,0）为最佳姿态
夹爪碰撞：-80，机械臂关节碰撞目标：-100，碰撞桌子或碰撞台子：-100，执行步数过多：-100
'''

'''
my_note:
# 当前训练的观测包括：机械臂末端夹爪中心位置（3维），机械臂6个关节的角度（6维），目标位置（3维），共12维
# 目标位置是当做观测的一部分，不是通过传感器获取的

PPO会在每个环境运行'n_steps'步后收集数据进行更新, 默认是2048
n_steps=2048,batch_size=256,n_epochs=10,n_envs=16
PPO训练所需要步数：n_steps*_epochs=32768 （所以一个周期收集30000步是不够的，需要收集32768步）
每次PPO训练次数：32768/batch_size*n_epochs=32768/256*10=1280
每一步都包含：状态、动作、奖励、终止、信息，供PPO训练使用

'''


import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK']='True'
sys.path.append("/home/ylx/RL/FR5_Reinforcement-learning-master")

from stable_baselines3 import A2C,PPO,DDPG,TD3,SAC # 强化学习算法库
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv # 用于创建向量化环境的工具，可以并行运行多个环境实例
from Fr5_env import FR5_Env # 自定义强化学习环境
import time

from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor # 用于监控环境的包装器，可以记录环境的奖励、长度等信息
from stable_baselines3.common.callbacks import EvalCallback,CallbackList,BaseCallback,CheckpointCallback
from Callback import TensorboardCallback
from loguru import logger
from utils.arguments import get_args

now = time.strftime('%m%d-%H%M%S', time.localtime())
args, kwargs = get_args() # 获取命令行参数

# HACK
models_dir = args.models_dir # 模型保存路径
logs_dir = args.logs_dir # 日志保存路径
checkpoints = args.checkpoints # 模型检查点保存路径，可中断后续训练
test = args.test 

def make_env(i): # 创建环境的函数，传入一个参数 i 来区分不同的环境实例
    def _init():
        if i == 0:
            env = FR5_Env(gui=True) # 第一个环境启动GUI进行观察
        else:
            env = FR5_Env(gui=False) # 并行的其他环境不启动GUI以节省资源
        env = Monitor(env, logs_dir) # 包装环境以记录监控信息，记录训练数据
        env.render() # 渲染环境
        env.reset()
        return env
    set_random_seed(0)
    return _init

if __name__ == '__main__':
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    if not os.path.exists(logs_dir):    
        os.makedirs(logs_dir)
    if not os.path.exists(checkpoints):
        os.makedirs(checkpoints)

    # Instantiate the env
    num_train = 16
    # 创建多进程向量环境
    env = SubprocVecEnv([make_env(i) for i in range(num_train)])
    # env = DummyVecEnv([make_env() for i in range(num_train)])
    
    # 配置日志记录器，指定日志目录和输出格式（终端、CSV文件和TensorBoard）
    new_logger = configure(logs_dir, ["stdout", "csv", "tensorboard"])

    # HACK
    # Define and Train the agent

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=logs_dir,batch_size=256,device="cuda")
    # model = SAC("MlpPolicy",env, verbose=1, tensorboard_log=logs_dir,batch_size=256,device="cuda",gamma = 0.9,learning_rate = 0.00001)
    # model = PPO(policy = "MlpPolicy", # 使用多层感知机（MLP）作为策略网络的架构
    #         env = env,
    #         learning_rate = 0.0003,
    #         n_steps = 2048,
    #         batch_size = 256,
    #         n_epochs = 10,
    #         gamma = 0.99,
    #         gae_lambda = 0.95,
    #         clip_range=  0.2,
    #         clip_range_vf = None,
    #         normalize_advantage = True,
    #         ent_coef = 0,
    #         vf_coef = 0.5,
    #         max_grad_norm = 0.5,
    #         use_sde = True,
    #         sde_sample_freq = -1,
    #         target_kl = None,
    #         stats_window_size = 100,
    #         tensorboard_log = logs_dir,
    #         policy_kwargs = dict(normalize_images=False),
    #         verbose = 1, # 输出日志级别，0为不输出，1为输出训练信息，2为输出详细信息
    #         seed = None,
    #         device = "cuda",
    #         _init_setup_model = True)

    # 打印模型的 n_steps 值
    print(f"PPO model n_steps: {model.n_steps}") # 2048
    print(f"PPO model n_steps: {model.n_epochs}") # 10

    model.set_logger(new_logger)
    tensorboard_callback = TensorboardCallback()
    
    # 评估回调
    eval_callback = EvalCallback(env, best_model_save_path=models_dir,
                                 log_path=logs_dir, 
                                 eval_freq=3000, # 每累计训练3000个环境步评估一次 
                                 deterministic=True, # 输出确定性动作
                                 render=True, # 评估时渲染环境
                                 n_eval_episodes = 100) # 每次评估运行100回合

    TIMESTEPS = args.timesteps # 每个训练周期的时间步数 32768 是16个并行环境的总步数
    for eposide in range(1000): # 训练1000个周期，每个周期训练TIMESTEPS步
        # 创建 CheckpointCallback 实例来保存模型检查点
        checkpoint_callback = CheckpointCallback(save_freq=1000, save_path=checkpoints)
        model.learn(total_timesteps=TIMESTEPS,
                    tb_log_name=f"PPO-run-eposide{eposide}", # TensorBoard 日志运行的名称
                    reset_num_timesteps=False,  # 是否重置模型的当前时间步数
                    callback=CallbackList([eval_callback,tensorboard_callback]),  # 在每一步调用的回调，评估回调和 TensorBoard 日志记录回调
                    log_interval=10  #  每10次PPO更新，终端打印一次日志
                    )
        
        # 保存模型
        model.save(models_dir+f"/PPO-run-eposide{eposide}")
        logger.info(f"**************eposide--{eposide} saved**************")
