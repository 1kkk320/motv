# -*- coding: utf-8 -*-
"""
自适应回溯关联模块
基于速度自适应调整回溯帧数，解决短时遮挡问题

Author: Assistant
Date: 2024
"""

import numpy as np
from tracking.cost_function import iou_batch
from tracking.matching import linear_assignment
from scipy.spatial.distance import cosine

class AdaptiveBacktrackAssociator:
    """
    自适应回溯关联器
    根据目标速度自适应调整回溯帧数：
    - 高速目标(v > V_MAX): 回溯2帧
    - 低速目标(v ≤ V_MAX): 回溯3帧
    - 回溯失败后记录消失帧数，达到25帧时移除轨迹
    """
    
    def __init__(self, v_max=2.0, high_speed_frames=2, low_speed_frames=3, 
                 max_age=25, iou_threshold=0.3, emb_threshold=0.6):
        """
        初始化自适应回溯关联器
        
        Args:
            v_max: 速度阈值 (m/s)，区分高速和低速目标
            high_speed_frames: 高速目标回溯帧数
            low_speed_frames: 低速目标回溯帧数
            max_age: 最大消失帧数，超过此值删除轨迹
            iou_threshold: IoU匹配阈值
            emb_threshold: 嵌入特征相似度阈值
        """
        self.v_max = v_max
        self.high_speed_frames = high_speed_frames
        self.low_speed_frames = low_speed_frames
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.emb_threshold = emb_threshold
        
        # 存储轨迹历史信息：{track_id: {'poses': [], 'embeddings': [], 'velocities': []}}
        self.track_history = {}
        
        # 记录轨迹状态：{track_id: {'disappeared_frames': 0, 'backtrack_attempted': False}}
        self.track_states = {}
        
    def extract_velocity_from_kf(self, track):
        """
        从卡尔曼滤波器状态向量中提取速度
        状态向量: [x, y, z, θ, l, w, h, vx, vy, vz]
        
        Args:
            track: 3D轨迹对象
            
        Returns:
            speed: 3D速度大小 (m/s)
        """
        try:
            # 获取卡尔曼滤波器状态向量
            state_vector = track.kf_3d.kf.x.flatten()
            
            # 提取速度分量 [vx, vy, vz] (索引7, 8, 9)
            vx, vy, vz = state_vector[7], state_vector[8], state_vector[9]
            
            # 计算3D速度大小
            speed = np.sqrt(vx**2 + vy**2 + vz**2)
            
            return speed
        except Exception as e:
            print(f"Error extracting velocity for track {track.track_id_3d}: {e}")
            return 0.0
    
    def update_track_history(self, tracks_3d, frame_id):
        """
        更新轨迹历史记录
        
        Args:
            tracks_3d: 3D轨迹列表
            frame_id: 当前帧ID
        """
        for track in tracks_3d:
            track_id = track.track_id_3d
            
            # 初始化轨迹历史
            if track_id not in self.track_history:
                self.track_history[track_id] = {
                    'poses': [],
                    'embeddings': [],
                    'velocities': [],
                    'timestamps': []
                }
            
            # 初始化轨迹状态
            if track_id not in self.track_states:
                self.track_states[track_id] = {
                    'disappeared_frames': 0,
                    'backtrack_attempted': False
                }
            
            history = self.track_history[track_id]
            state = self.track_states[track_id]
            
            # 更新历史记录
            history['poses'].append(track.pose.copy())
            history['timestamps'].append(frame_id)
            
            # 提取并记录速度
            speed = self.extract_velocity_from_kf(track)
            history['velocities'].append(speed)
            
            # 记录嵌入特征
            if hasattr(track, 'emb') and track.emb is not None:
                history['embeddings'].append(track.emb.copy())
            
            # 限制历史长度（保留最近10帧）
            max_history = 10
            for key in ['poses', 'velocities', 'timestamps']:
                if len(history[key]) > max_history:
                    history[key] = history[key][-max_history:]
            if history['embeddings'] and len(history['embeddings']) > max_history:
                history['embeddings'] = history['embeddings'][-max_history:]
            
            # 重置消失帧数（如果轨迹被成功更新）
            if track.time_since_update == 0:
                state['disappeared_frames'] = 0
                state['backtrack_attempted'] = False
    
    def calculate_adaptive_backtrack_frames(self, track_id):
        """
        根据轨迹速度自适应计算回溯帧数
        
        Args:
            track_id: 轨迹ID
            
        Returns:
            backtrack_frames: 回溯帧数
        """
        if track_id not in self.track_history:
            return self.low_speed_frames
        
        history = self.track_history[track_id]
        velocities = history['velocities']
        
        if not velocities:
            return self.low_speed_frames
        
        # 计算最近几帧的平均速度
        recent_velocities = velocities[-min(3, len(velocities)):]
        avg_speed = np.mean(recent_velocities)
        
        # 根据速度阈值决定回溯帧数
        if avg_speed > self.v_max:
            return self.high_speed_frames  # 高速目标：2帧
        else:
            return self.low_speed_frames   # 低速目标：3帧
    
    def compute_3d_similarity(self, detection, historical_pose, historical_emb=None):
        """
        计算3D检测与历史轨迹的相似度
        
        Args:
            detection: 当前3D检测
            historical_pose: 历史位置 [x,y,z,θ,l,w,h]
            historical_emb: 历史嵌入特征
            
        Returns:
            similarity: 相似度分数 (0-1)
        """
        det_bbox = detection.bbox  # [x,y,z,θ,l,w,h]
        hist_bbox = historical_pose
        
        # 1. 位置相似度 (基于3D中心点距离)
        det_center = np.array(det_bbox[:3])  # [x,y,z]
        hist_center = np.array(hist_bbox[:3])
        distance = np.linalg.norm(det_center - hist_center)
        
        # 基于距离的相似度 (距离越小相似度越高)
        max_distance = 3.0  # 最大允许距离(米)
        position_sim = max(0, 1 - distance / max_distance)
        
        # 2. 尺寸相似度
        det_size = np.array(det_bbox[4:7])   # [l,w,h]
        hist_size = np.array(hist_bbox[4:7])
        size_diff = np.abs(det_size - hist_size) / (det_size + hist_size + 1e-6)
        size_sim = np.exp(-np.mean(size_diff))
        
        # 3. 嵌入特征相似度
        emb_sim = 0.5  # 默认值
        if (historical_emb is not None and 
            hasattr(detection, 'additional_info') and 
            len(detection.additional_info) > 0):
            # 这里可以根据实际情况调整嵌入特征的获取方式
            try:
                # 假设嵌入特征存储在某个位置，需要根据实际情况调整
                emb_sim = 0.7  # 临时设置一个较高的值
            except:
                emb_sim = 0.5
        
        # 综合相似度 (位置权重更高)
        total_sim = 0.5 * position_sim + 0.3 * size_sim + 0.2 * emb_sim
        return total_sim
    
    def attempt_backtrack_association(self, unmatched_detections, lost_tracks, frame_id):
        """
        尝试回溯关联
        
        Args:
            unmatched_detections: 未匹配的检测列表
            lost_tracks: 丢失的轨迹列表
            frame_id: 当前帧ID
            
        Returns:
            matched_pairs: [(detection_idx, track_id), ...]
            still_unmatched: 仍未匹配的检测索引列表
            recovered_tracks: 恢复的轨迹ID列表
        """
        if not unmatched_detections or not lost_tracks:
            return [], list(range(len(unmatched_detections))), []
        
        matched_pairs = []
        still_unmatched = list(range(len(unmatched_detections)))
        recovered_tracks = []
        
        for track in lost_tracks:
            track_id = track.track_id_3d
            
            # 检查是否已经尝试过回溯关联
            if track_id in self.track_states and self.track_states[track_id]['backtrack_attempted']:
                continue
            
            # 检查是否有历史记录
            if track_id not in self.track_history:
                continue
            
            history = self.track_history[track_id]
            if len(history['poses']) < 2:
                continue
            
            # 计算自适应回溯帧数
            backtrack_frames = self.calculate_adaptive_backtrack_frames(track_id)
            
            # 获取回溯范围内的历史信息
            lookback_start = max(0, len(history['poses']) - backtrack_frames)
            historical_poses = history['poses'][lookback_start:]
            historical_embs = history['embeddings'][lookback_start:] if history['embeddings'] else []
            
            # 寻找最佳匹配
            best_detection_idx = None
            best_similarity = 0.0
            
            for det_idx in still_unmatched:
                detection = unmatched_detections[det_idx]
                max_sim_for_det = 0.0
                
                # 与历史轨迹中的每个位置进行比较
                for i, hist_pose in enumerate(historical_poses):
                    hist_emb = historical_embs[i] if i < len(historical_embs) else None
                    similarity = self.compute_3d_similarity(detection, hist_pose, hist_emb)
                    max_sim_for_det = max(max_sim_for_det, similarity)
                
                # 更新最佳匹配
                if max_sim_for_det > best_similarity and max_sim_for_det > self.iou_threshold:
                    best_similarity = max_sim_for_det
                    best_detection_idx = det_idx
            
            # 记录回溯尝试
            self.track_states[track_id]['backtrack_attempted'] = True
            
            # 如果找到好的匹配
            if best_detection_idx is not None:
                matched_pairs.append((best_detection_idx, track_id))
                still_unmatched.remove(best_detection_idx)
                recovered_tracks.append(track_id)
                
                print(f"[Adaptive Backtrack] Track {track_id} recovered with detection {best_detection_idx} "
                      f"(similarity: {best_similarity:.3f}, backtrack_frames: {backtrack_frames})")
        
        return matched_pairs, still_unmatched, recovered_tracks
    
    def update_disappeared_tracks(self, all_tracks):
        """
        更新消失轨迹的帧数计数
        
        Args:
            all_tracks: 所有轨迹列表
        """
        for track in all_tracks:
            track_id = track.track_id_3d
            
            if track_id in self.track_states:
                state = self.track_states[track_id]
                
                # 如果轨迹未更新，增加消失帧数
                if track.time_since_update > 0:
                    state['disappeared_frames'] += 1
                    
                    # 检查是否超过最大年龄
                    if state['disappeared_frames'] >= self.max_age:
                        print(f"[Adaptive Backtrack] Track {track_id} will be deleted "
                              f"(disappeared for {state['disappeared_frames']} frames)")
                        # 这里可以设置轨迹为删除状态，或者让上层处理
                        track.state = 3  # Deleted state
    
    def cleanup_history(self, active_track_ids):
        """
        清理不活跃轨迹的历史记录
        
        Args:
            active_track_ids: 当前活跃的轨迹ID集合
        """
        # 清理历史记录
        inactive_ids = []
        for track_id in self.track_history:
            if track_id not in active_track_ids:
                inactive_ids.append(track_id)
        
        for track_id in inactive_ids:
            del self.track_history[track_id]
            if track_id in self.track_states:
                del self.track_states[track_id]
    
    def get_track_info(self, track_id):
        """
        获取轨迹信息（用于调试）
        
        Args:
            track_id: 轨迹ID
            
        Returns:
            info: 轨迹信息字典
        """
        info = {
            'track_id': track_id,
            'has_history': track_id in self.track_history,
            'disappeared_frames': 0,
            'backtrack_attempted': False,
            'avg_speed': 0.0,
            'recommended_backtrack_frames': 0
        }
        
        if track_id in self.track_states:
            state = self.track_states[track_id]
            info['disappeared_frames'] = state['disappeared_frames']
            info['backtrack_attempted'] = state['backtrack_attempted']
        
        if track_id in self.track_history:
            history = self.track_history[track_id]
            if history['velocities']:
                info['avg_speed'] = np.mean(history['velocities'][-3:])
            info['recommended_backtrack_frames'] = self.calculate_adaptive_backtrack_frames(track_id)
        
        return info
