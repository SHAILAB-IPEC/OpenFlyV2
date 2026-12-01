import numpy as np
import torch

env_action_statistics = {
    "env_airsim_16": {"min": [0.0, -0.35699906945228577, -1.4965858459472656, 0.0], "max": [3.0, 0.3537178933620453, 1.4690570831298828, 1.0]},
    "env_airsim_18": {"min": [0.0, -0.3569123148918152, -1.4701719284057617, 0.0], "max": [3.0, 0.3570823669433594, 1.4688796997070312, 1.0]},
    "env_airsim_26": {"min": [0.0, -0.3565569519996643, -1.49786376953125, 0.0], "max": [3.0, 0.35687369108200073, 1.4752497673034668, 1.0]},
    "env_airsim_sh": {"min": [0.0, -0.35584524273872375, -1.4955596923828125, 0.0], "max": [3.0, 0.35690873861312866, 1.457656741142273, 1.0]},
    "env_ue_bigcity":  {"min": [ 0.0, -0.3562461733818054, -1.4989776611328125, 0.0 ], "max": [ 3.0, 0.3569134473800659, 1.477584719657898, 1.0 ]},
    "env_ue_smallcity":{"min": [ 0.0, -0.35372626781463623, -1.4919662475585938, 0.0 ], "max": [ 3.0, 0.3542056977748871, 1.4835205078125, 1.0 ],},
    "env_gs_ecust":{"min": [ 0.0, -0.34693485498428345, 0.0, 0.0 ], "max": [ 3.0, 0.35178330540657043, 0.0, 1.0 ],},
    "env_gs_nwpu01":{"min": [ 0.0, -0.3570481538772583, 0.0, 0.0 ], "max": [ 3.0, 0.3570595383644104, 0.0, 1.0 ],},
    "env_gs_nwpu02":{"min": [ 0.0, -0.3568562865257263, 0.0, 0.0 ], "max": [ 3.0, 0.3567885160446167, 0.0, 1.0 ],},
    "env_gs_sjtu01":{"min": [ 0.0, -0.3570646047592163, 0.0, 0.0 ], "max": [ 3.0, 0.35698288679122925, 0.0, 1.0 ],},
    "env_gs_sjtu02":{"min": [ 0.0, -0.35692787170410156, 0.0, 0.0 ], "max": [ 3.0, 0.35707196593284607, 0.0, 1.0 ],}
}


env_state_statistics = {
    "env_airsim_16": {"min": [-107.07990264892578, -174.0000762939453, -53.482078552246094, -2.2130157947540283], "max": [306.6626892089844, 233.88185119628906, 49.43040466308594, 2.227816581726074]},
    "env_airsim_18": {"min": [-202.79800415039062, -296.9549255371094, -39.11553192138672, -3.1408920288085938], "max": [529.5159912109375, 328.8880310058594, 76.31505584716797, 3.1404521465301514]},
    "env_airsim_26": {"min": [-105.82208251953125, -264.5597229003906, -148.30413818359375, -3.141429901123047], "max": [489.9115295410156, 249.85687255859375, 76.35736083984375, 3.141180992126465]},
    "env_airsim_sh": {"min": [-63.25650405883789, -243.94766235351562, -193.5098876953125, -3.1415843963623047], "max": [505.4674987792969, 224.71109008789062, 134.10305786132812, 3.1405932903289795]},
    "env_ue_bigcity": {"min": [-35.09815979003906, -207.26071166992188, -88.62837219238281, -2.2354836463928223], "max": [323.0238342285156, 206.44888305664062, 83.05187225341797, 2.2410969734191895]},
    "env_ue_smallcity": {"min": [-4.1953277587890625, -198.9232635498047, -84.98026275634766, -2.2257020473480225], "max": [315.2637939453125, 206.6245880126953, 85.7630386352539, 2.2358248233795166]},
    "env_gs_ecust": {"min": [0.0, -128.67343139648438, 0.0, -1.9250867366790771], "max": [216.81182861328125, 128.173583984375, 0.0, 2.013761281967163]},
    "env_gs_nwpu01": {"min": [-78.87391662597656, -196.27178955078125, 0.0, -3.1412293910980225], "max": [277.20654296875, 197.53369140625, 0.0, 3.1390295028686523]},
    "env_gs_nwpu02": {"min": [-59.05873107910156, -219.1360321044922, 0.0, -3.139535665512085], "max": [297.2015686035156, 186.3113250732422, 0.0, 3.129582643508911]},
    "env_gs_sjtu01": {"min": [-86.73867797851562, -210.29580688476562, 0.0, -3.140974521636963], "max": [277.3830261230469, 212.92994689941406, 0.0, 3.138946056365967]},
    "env_gs_sjtu02": {"min": [-75.05720520019531, -200.32345581054688, 0.0, -3.1374599933624268], "max": [302.408203125, 227.5305938720703, 0.0, 3.1383166313171387]},
}

def dual_anchor_sampling(items, N: int, decay_scale: float = None):
    """
    双锚点概率采样（直接对对象列表采样）
    
    Args:
        items: 按时间顺序排列的对象列表（例如帧、状态等）
        N: 需要采样的元素个数
        decay_scale: 衰减系数，越小越偏向采样“最近”的元素；
                     默认按序列长度的 1/3 计算
    
    Returns:
        list: 采样得到的对象列表，顺序与原列表时间顺序一致
    """
    length = len(items)
    if length == 0 or N < 1:
        raise ValueError("参数错误: items 不能为空 且 N>=1")

    # 要的比现有的多/一样多，就直接全返回
    if N == 1:
        return [items[-1]]
    if N >= length:
        return list(items)


    # 默认 current 为最后一个，start 为第一个
    start_idx = 0
    current_idx = length - 1
    total_len = current_idx - start_idx + 1

    if decay_scale is None:
        decay_scale = total_len / 3.0

    # 中间候选索引 [1, length-2]
    if current_idx - start_idx + 1 <= 2:
        # 只有首尾两个，前面已经处理 N >= length，这里只会在 length==2、N==1 时走到
        return [items[-1]]

    middle = np.arange(start_idx + 1, current_idx)
    weights = np.exp(-(current_idx - middle) / decay_scale)
    weights = weights / weights.sum()

    # 固定包含首尾两个锚点，剩下 N-2 个从中间按权重采样
    num_middle = N - 2
    selected_middle = np.random.choice(middle, size=num_middle, replace=False, p=weights)
    selected_indices = np.concatenate([[start_idx, current_idx], selected_middle])
    selected_indices = np.sort(selected_indices)

    return [items[i] for i in selected_indices]


def sample_history(items, N: int, mode: str = "memory_curve"):
    """Select history items using the sampling mode stored in the checkpoint."""
    if N < 1 or len(items) == 0:
        return []
    if N >= len(items):
        return list(items)
    if mode == "recent":
        return list(items[-N:])
    if mode == "random":
        indices = np.sort(np.random.choice(len(items), size=N, replace=False))
        return [items[int(i)] for i in indices]
    if mode == "memory_curve":
        return dual_anchor_sampling(items, N=N)
    raise ValueError(f"unsupported history sampling mode: {mode!r}")
    
    
def unnormalize_action(normalized_action, repo_id, action_min=None, action_max=None):
    """
    将归一化的动作（-1 到 1）还原回原始空间。
    
    Args:
        normalized_action (torch.Tensor): 归一化后的数据，形状通常为 (B, T, D) 或 (D,)
        repo_id (str): 环境标识符，用于选择对应的动作统计信息
        action_min (torch.Tensor): 动作的最小值
        action_max (torch.Tensor): 动作的最大值
    Returns:
        torch.Tensor: 还原后的原始数据
    """
    action_max = torch.tensor(env_action_statistics[repo_id]["max"], device=normalized_action.device)
    action_min = torch.tensor(env_action_statistics[repo_id]["min"], device=normalized_action.device)
    
    normalized_action = torch.clamp(normalized_action, min=-1.0, max=1.0)
    # 逆归一化公式: x = (x_norm + 1) / 2 * (max - min) + min
    denormalized_action = (normalized_action + 1.0) / 2.0 * (action_max - action_min) + action_min
    return denormalized_action

def normalize_action(action, repo_id, action_min=None, action_max = None):
    if action_min is None or action_max is None:
        action_min = torch.tensor(env_action_statistics[repo_id]["min"], device=action.device)
        action_max = torch.tensor(env_action_statistics[repo_id]["max"], device=action.device)
    # 归一化公式: x_norm = (x - min) / (max - min) * 2 - 1
    normalized_action = torch.where(action_max > action_min, (action - action_min) / (action_max - action_min) * 2.0 - 1.0, torch.zeros_like(action))
    normalized_action = torch.clamp(normalized_action, min=-1.0, max=1.0)
    return normalized_action


def normalize_state(state, repo_id, state_min, state_max):

    if state_min is None or state_max is None:
        state_min = torch.tensor([[env_state_statistics[repo_id]["min"]]], device=state.device)
        state_max = torch.tensor([[env_state_statistics[repo_id]["max"]]], device=state.device)
    
    normalized_state = torch.where(state_max > state_min, 2.0 * (state - state_min) / (state_max - state_min) - 1.0, torch.zeros_like(state))
    normalized_state = torch.clamp(normalized_state, min=-1.0, max=1.0)
    return normalized_state


