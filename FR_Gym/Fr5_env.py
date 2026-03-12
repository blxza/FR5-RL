'''
 @Author: Prince Wang 
 @Date: 2024-02-22 
 @Last Modified by:   Prince Wang 
 @Last Modified time: 2023-10-24 23:04:04 
'''
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


import gymnasium as gym
import numpy as np
from gymnasium import spaces # 定义环境动作空间
import pybullet as p
import pybullet_data # 仿真资源仓库：URDF文件、纹理等
import math
import time
from pybullet_utils import bullet_client # 解决多线程环境下pybullet连接问题
from scipy.spatial.transform import Rotation as R # 旋转矩阵和欧拉角转换
from loguru import logger
import random
from FR_Gym.reward import grasp_reward


class FR5_Env(gym.Env):
    """Custom Environment that follows gym interface."""
    # 定义渲染模式为人类可视化模式，帧率为30帧每秒
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self,gui = False):
        super(FR5_Env).__init__()
        self.step_num = 0 # 仿真步数
        self.Con_cube = None # 初始化抓取物ID
        # self.last_success = False

        # 定义机械臂六维关节变化量范围：-1.0~1.0
        low_action = np.array([-1.0,-1.0,-1.0,-1.0,-1.0,-1.0])
        high_action = np.array([1.0,1.0,1.0,1.0,1.0,1.0])
        self.action_space = spaces.Box(low=low_action, high=high_action, dtype=np.float32)

        # 定义12维观测空间范围：0~1
        low = np.zeros((1,12),dtype=np.float32)
        high = np.ones((1,12),dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # 初始化pybullet环境
        if gui == False:
            self.p = bullet_client.BulletClient(connection_mode=p.DIRECT)
        else :
            self.p = bullet_client.BulletClient(connection_mode=p.GUI)
        # self.p.setTimeStep(1/240)
        # print(self.p)
        self.p.setGravity(0, 0, -9.81) # 重力加速度：x,y,z
        self.p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # 初始化环境
        self.init_env()

    def init_env(self):
        '''
            仿真环境初始化
        '''
        # boxId = self.p.loadURDF("plane.urdf")
        # 创建机械臂
        self.fr5 = self.p.loadURDF("/home/ylx/RL/FR5_Reinforcement-learning-master/fr5_description/urdf/fr5v6.urdf",
                                   useFixedBase=True, # 固定机械臂
                                   basePosition=[0, 0, 0],
                                   baseOrientation=p.getQuaternionFromEuler([0, 0, np.pi]), # 将欧拉角转化为四元数，机械臂初始朝向为绕z轴旋转180度
                                   flags = p.URDF_USE_SELF_COLLISION) # 启动自碰撞检测

        # 创建桌子
        self.table = p.loadURDF("table/table.urdf", basePosition=[0, 0.5, -0.63],baseOrientation=p.getQuaternionFromEuler([0, 0, np.pi/2]))

        # 创建目标
        # 1. 创建碰撞形状
        collisionTargetId = self.p.createCollisionShape(shapeType=p.GEOM_CYLINDER, # 圆柱
                                                        radius=0.02, # 半径
                                                        height = 0.05)
        # 2. 创建多体对象
        self.target = self.p.createMultiBody(baseMass=0,  # 质量
                           baseCollisionShapeIndex=collisionTargetId, # 碰撞形状ID
                           basePosition=[0.5, 0.5, 2]) 
        
        # 创建目标杯子的台子
        collisionTargetId = self.p.createCollisionShape(shapeType=p.GEOM_CYLINDER,
                                            radius=0.03,height = 0.3)
        self.targettable = self.p.createMultiBody(baseMass=0,  # 质量
                            baseCollisionShapeIndex=collisionTargetId,
                            basePosition=[0.5, 0.5, 2])                                                          

    # gym步进策略
    def step(self, action):
        '''step'''
        info = {} # 存储调试信息
        # Execute one time step within the environment
        # 初始化关节角度列表
        joint_angles = [] # 存储关节角度

        # 获取每个关节的状态
        for i in [1,2,3,4,5,6]:
            joint_info = p.getJointState(self.fr5, i) # state:当前关节角度、速度、关节力、关节扭矩
            joint_angle = joint_info[0]  # 第一个元素是当前关节角度
            joint_angles.append(joint_angle)

        # 执行action：增量控制
        Fr5_joint_angles = np.array(joint_angles)+(np.array(action[0:6])/180*np.pi) # 将action转换为弧度并加到当前关节角度上
        gripper = np.array([0,0]) # 夹爪不控制，保持不变
        anglenow = np.hstack([Fr5_joint_angles,gripper]) # 拼接关节角度和夹爪控制指令
        p.setJointMotorControlArray(self.fr5, # 机械臂模型ID
                                    [1,2,3,4,5,6,8,9], # 索引
                                    p.POSITION_CONTROL, # 位置控制
                                    targetPositions=anglenow) # 目标位置
        
        # 仿真推进20帧，确保机械臂移动到目标位置
        for _ in range(20): 
            self.p.stepSimulation() # 驱动 PyBullet 物理引擎计算一次物理仿真
            # time.sleep(1./240.)

        # 调用自定义奖励函数计算奖励
        self.reward,info = grasp_reward(self)
        
        # observation计算
        self.get_observation()
        
        # 执行一次步进（20帧），增加步数计数器
        self.step_num += 1

        return self.observation, self.reward, self.terminated, self.truncated, info # 是否终止、截断、调试信息

    def reset(self, seed=None, options=None):
        '''重置环境参数'''
        self.step_num = 0
        self.reward = 0
        self.terminated = False
        self.success = False

        # 重新设置机械臂的位置
        neutral_angle =[ -49.45849125928217, -57.601209583849, -138.394013961943, -164.0052115563118,-49.45849125928217,0,0,0]
        neutral_angle = [x * math.pi / 180 for x in neutral_angle]
        p.setJointMotorControlArray(self.fr5,[1,2,3,4,5,6,8,9],p.POSITION_CONTROL,targetPositions=neutral_angle)

        # 重新设置目标位置（在一定范围内随机）
        self.goalx = np.random.uniform(-0.2, 0.2, 1)
        self.goaly = np.random.uniform(0.6, 0.8, 1)
        self.goalz = np.random.uniform(0.1, 0.3, 1)
        self.target_position = [self.goalx[0], self.goaly[0], self.goalz[0]] # 目标位置
        self.targettable_position = [self.goalx[0], self.goaly[0], self.goalz[0]-0.175] # 目标台子位置
        self.p.resetBasePositionAndOrientation(self.targettable # ID
                                               ,self.targettable_position, [0, 0, 0, 1]) # 四元数：无旋转
        self.p.resetBasePositionAndOrientation(self.target,self.target_position, [0, 0, 0, 1])
        
        # 100帧，确保机械臂复位
        for i in range(100):
            self.p.stepSimulation()
            # time.sleep(10./240.)

        self.get_observation()
        
        
        infos = {}
        infos['is_success'] = False
        infos['reward'] = 0
        infos['step_num'] = 0
        return self.observation,infos

    def get_observation(self,add_noise = False):
        """计算observation"""
        # 获取6号连杆的位置信息
        Gripper_posx = p.getLinkState(self.fr5, 6)[0][0]
        Gripper_posy = p.getLinkState(self.fr5, 6)[0][1]
        Gripper_posz = p.getLinkState(self.fr5, 6)[0][2]
        relative_position = np.array([0, 0, 0.15]) # 夹爪中心相对于机械臂末端的固定位置
        
        # 固定夹爪相对于机械臂末端的相对位置转换
        rotation = R.from_quat(p.getLinkState(self.fr5, 7)[1])
        rotated_relative_position = rotation.apply(relative_position)
        # print([Gripper_posx, Gripper_posy,Gripper_posz])
        # 计算夹爪中心绝对位置
        gripper_centre_pos = [Gripper_posx, Gripper_posy,Gripper_posz] + rotated_relative_position
        
        # 获取每个关节的角度
        joint_angles = [0,0,0,0,0,0]
        for i in [1,2,3,4,5,6]:
            joint_info = p.getJointState(self.fr5, i)
            joint_angles[i-1]  = joint_info[0]*180/np.pi  # 第一个元素是当前关节角度
            if add_noise == True:
                joint_angles[i-1] = self.add_noise(joint_angles[i-1],range=0,gaussian=True)
        # print("joint_angles",str(joint_angles))
        # print("gripper_centre_pos",str(gripper_centre_pos))

        # 计算夹爪的朝向
        gripper_orientation = p.getLinkState(self.fr5, 7)[1]
        gripper_orientation = R.from_quat(gripper_orientation)
        gripper_orientation = gripper_orientation.as_euler('xyz', degrees=True)

        # 计算obs 将关节角度归一化到0~1，夹爪中心位置归一化到0~1，目标位置归一化到0~1
        obs_joint_angles = ((np.array(joint_angles,dtype=np.float32)/180)+1)/2
        
        # gripper_centre_pos[0] = self.add_noise(gripper_centre_pos[0],range=0.005,gaussian=True)
        # gripper_centre_pos[1] = self.add_noise(gripper_centre_pos[1],range=0.005,gaussian=True)
        # gripper_centre_pos[2] = self.add_noise(gripper_centre_pos[2],range=0.005,gaussian=True)
        obs_gripper_centre_pos = np.array([(gripper_centre_pos[0]+0.922)/1.844,
                                           (gripper_centre_pos[1]+0.922)/1.844,
                                           (gripper_centre_pos[2]+0.5)/1],dtype=np.float32)
        
        obs_gripper_orientation = (np.array([gripper_orientation[0],gripper_orientation[1],gripper_orientation[2]],dtype=np.float32)+180)/360
        
        self.target_position = np.array(p.getBasePositionAndOrientation(self.target)[0])

        obs_target_position = np.array([(self.target_position[0]+0.2)/0.4,
                                        (self.target_position[1]-0.6)/0.2,
                                        (self.target_position[2]-0.1)/0.2],dtype=np.float32)
        
        # 拼接observation
        self.observation = np.hstack((obs_gripper_centre_pos,obs_joint_angles,obs_target_position),dtype=np.float32).flatten()

        self.observation = self.observation.flatten()
        self.observation = self.observation.reshape(1,12)
        # self.observation = np.hstack((np.array(joint_angles,dtype=np.float32),target_delta_position[0]),dtype=np.float32)


    def render(self):
        '''设置观察角度'''
        p.resetDebugVisualizerCamera(
            cameraDistance=1.0, cameraYaw=90, cameraPitch=-7.6, cameraTargetPosition=[0.39, 0.45, 0.42])
    
    def close(self):
        self.p.disconnect()

    def add_noise(self, angle, range, gaussian=False):
        '''添加噪声'''
        if gaussian:
            angle += np.clip(np.random.normal(0, 1) * range, -1, 1)
        else:
            angle += random.uniform(-5, 5)
        return angle

if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env # 检查环境是否符合Gym接口规范
    Env = FR5_Env(gui=True)
    Env.reset()
    check_env(Env, warn=True)
    # for i in range(100):
    #         p.stepSimulation()
    #         time.sleep(1./240.)
    Env.render()
    print("test going")
    time.sleep(10)
    # observation, reward, terminated, truncated, info = Env.step([0,0,0,0,0,20])
    # print(reward)
    time.sleep(100)
