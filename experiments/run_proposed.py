#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
提出方法实验脚本
运行自适应回溯关联系统

Usage:
    python experiments/run_proposed.py
"""

import sys
import os
import time
import numpy as np
import cv2
import torch
from os import listdir
from os.path import join

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from file_operation.file import load_list_from_folder, mkdir_if_inexistence, fileparts
from detection.detection import Detection_2D, Detection_3D_only, Detection_3D_Fusion
from tracking.tracker import Tracker
from datasets.datafusion import datafusion2Dand3D
from datasets.coordinate_transformation import convert_3dbox_to_8corner, convert_x1y1x2y2_to_tlwh
from visualization.visualization_3d import show_image_with_boxes

# 设置环境变量
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'])

def compute_color_for_id(label):
    """为不同id分配颜色"""
    palette = (2 ** 11 - 1, 2 ** 15 - 1, 2 ** 20 - 1)
    color = [int((p * (label ** 2 - label + 1)) % 255) for p in palette]
    return tuple(color)

class ProposedTracker(object):
    """提出的跟踪器 - 带自适应回溯关联功能"""
    
    def __init__(self, max_age, min_hits, iou_threshold=0.4, **kwargs):
        self.max_age = max_age
        self.min_hits = min_hits
        # 关键：启用自适应回溯关联
        self.tracker = Tracker(max_age, min_hits, enable_adaptive_backtrack=True, **kwargs)
        self.reorder = [3, 4, 5, 6, 2, 1, 0]
        self.reorder_back = [6, 5, 4, 0, 1, 2, 3]
        self.frame_count = 0
        self.iou_threshold = iou_threshold
        
        # 统计信息
        self.backtrack_stats = {
            'total_recoveries': 0,
            'high_speed_recoveries': 0,
            'low_speed_recoveries': 0,
            'total_deletions': 0
        }

    def update(self, detection_3D_fusion, detection_2D_only, detection_3D_only, detection_3Dto2D_only,
               additional_info, calib_file, img, detection_2D_only_conf, detection_3D_fusion_conf):

        dets_3d_fusion = np.array(detection_3D_fusion['dets_3d_fusion'])
        dets_3d_fusion_info = np.array(detection_3D_fusion['dets_3d_fusion_info'])
        dets_3d_only = np.array(detection_3D_only['dets_3d_only'])
        dets_3d_only_info = np.array(detection_3D_only['dets_3d_only_info'])

        if len(dets_3d_fusion) == 0:
            dets_3d_fusion = dets_3d_fusion
        else:
            dets_3d_fusion = dets_3d_fusion[:, self.reorder]
        if len(dets_3d_only) == 0:
            dets_3d_only = dets_3d_only
        else:
            dets_3d_only = dets_3d_only[:, self.reorder]

        detection_3D_fusion = [Detection_3D_Fusion(det_fusion, dets_3d_fusion_info[i]) for i, det_fusion in enumerate(dets_3d_fusion)]
        detection_3D_only = [Detection_3D_only(det_only, dets_3d_only_info[i]) for i, det_only in enumerate(dets_3d_only)]
        detection_2D_only = [Detection_2D(det_fusion) for i, det_fusion in enumerate(detection_2D_only)]

        self.tracker.predict_2d()
        self.tracker.predict_3d()
        self.tracker.update(detection_3D_fusion, detection_3D_only, detection_3Dto2D_only, detection_2D_only, 
                           calib_file, img, detection_2D_only_conf, detection_3D_fusion_conf, self.iou_threshold)

        self.frame_count += 1
        outputs = []
        for track in self.tracker.tracks_3d:
            if track.is_confirmed():
                bbox = np.array(track.pose[self.reorder_back])
                outputs.append(np.concatenate(([track.track_id_3d], bbox, track.additional_info)).reshape(1, -1))
        if len(outputs) > 0:
            outputs = np.stack(outputs, axis=0)

        outputs_2d = []
        for track in self.tracker.tracks_2d:
            if track.is_confirmed():
                bbox_2d = np.array(np.array(track.x1y1x2y2()))
                outputs_2d.append(np.concatenate(([track.track_id_2d], bbox_2d)).reshape(1, -1))
        if len(outputs_2d) > 0:
            outputs_2d = np.stack(outputs_2d, axis=0)

        return outputs, outputs_2d
    
    def get_backtrack_stats(self):
        """获取回溯关联统计信息"""
        return self.backtrack_stats.copy()

def main():
    print("="*60)
    print("提出方法实验 - 自适应回溯关联")
    print("="*60)
    
    # 定义文件路径
    data_root = 'datasets/kitti/test'
    detections_name_3D = '3D_pointrcnn_Car'
    detections_name_2D = '2D_rrc_Car'

    # 定义文件路径
    calib_root = os.path.join(data_root, 'calib')
    dataset_dir = os.path.join(data_root, 'image_02')
    detections_root_3D = os.path.join(data_root, detections_name_3D)
    detections_root_2D = os.path.join(data_root, detections_name_2D)

    # 定义结果保存路径
    save_root = 'results/proposed_experiment'
    txt_path_0 = os.path.join(save_root, 'data')
    mkdir_if_inexistence(txt_path_0)
    image_path_0 = os.path.join(save_root, 'image')
    mkdir_if_inexistence(image_path_0)

    # 加载文件列表
    det_id2str = {1: 'Pedestrian', 2: 'Car', 3: 'Cyclist'}
    calib_files = os.listdir(calib_root)
    detections_files_3D = os.listdir(detections_root_3D)
    detections_files_2D = os.listdir(detections_root_2D)
    image_files = os.listdir(dataset_dir)
    detection_file_list_3D, num_seq_3D = load_list_from_folder(detections_files_3D, detections_root_3D)
    detection_file_list_2D, num_seq_2D = load_list_from_folder(detections_files_2D, detections_root_2D)
    image_file_list, _ = load_list_from_folder(image_files, dataset_dir)

    # 初始化提出的跟踪器
    total_time, total_frames, i = 0.0, 0, 0
    tracker = ProposedTracker(
        max_age=25, 
        min_hits=3,
        v_max=2.0,  # 速度阈值
        high_speed_frames=2,  # 高速目标回溯2帧
        low_speed_frames=3,   # 低速目标回溯3帧
        backtrack_iou_threshold=0.3,  # 回溯IoU阈值
        backtrack_emb_threshold=0.6   # 回溯嵌入特征阈值
    )
    
    print(f"[PROPOSED CONFIG]")
    print(f"  - Max age: {tracker.max_age}")
    print(f"  - Min hits: {tracker.min_hits}")
    print(f"  - Adaptive backtrack: ENABLED")
    print(f"  - Speed threshold (V_MAX): 2.0 m/s")
    print(f"  - High speed targets (v > V_MAX): backtrack 2 frames")
    print(f"  - Low speed targets (v ≤ V_MAX): backtrack 3 frames")
    print(f"  - Backtrack IoU threshold: 0.3")
    print(f"  - Backtrack embedding threshold: 0.6")
    print(f"  - Results will be saved to: {save_root}")
    print()

    # 统计信息
    total_sequences = len(detection_file_list_3D)
    processed_sequences = 0
    
    # 遍历数据集
    for seq_file_3D, image_filename in zip(detection_file_list_3D, image_files):
        print(f'--------------Processing sequence {image_filename} ({processed_sequences+1}/{total_sequences})--------------')
        total_image = 0
        seq_file_2D = detection_file_list_2D[i]
        seq_name, datasets_name, _ = fileparts(seq_file_3D)
        txt_path = os.path.join(txt_path_0, image_filename + '.txt')
        image_path = os.path.join(image_path_0, image_filename)
        mkdir_if_inexistence(image_path)

        calib_file = [calib_file for calib_file in calib_files if calib_file == seq_name]
        calib_file_seq = os.path.join(calib_root, ''.join(calib_file))
        image_dir = os.path.join(dataset_dir, image_filename)
        image_filenames = [join(image_dir, x) for x in listdir(image_dir) if is_image_file(x)]
        seq_dets_3D = np.loadtxt(seq_file_3D, delimiter=',')
        seq_dets_2D = np.loadtxt(seq_file_2D, delimiter=',')

        min_frame, max_frame = int(seq_dets_3D[:, 0].min()), len(image_filenames)

        sequence_start_time = time.time()
        
        for frame, img0_path in zip(range(min_frame, max_frame + 1), image_filenames):
            img_0 = cv2.imread(img0_path)
            _, img0_name, _ = fileparts(img0_path)
            dets_3D_camera = seq_dets_3D[seq_dets_3D[:, 0] == frame, 7:14]
            dets_8corners = [convert_3dbox_to_8corner(det_tmp) for det_tmp in dets_3D_camera]

            ori_array = seq_dets_3D[seq_dets_3D[:, 0] == frame, -1].reshape((-1, 1))
            other_array = seq_dets_3D[seq_dets_3D[:, 0] == frame, 1:7]
            additional_info = np.concatenate((ori_array, other_array), axis=1)

            dets_3Dto2D_image = seq_dets_3D[seq_dets_3D[:, 0] == frame, 2:6]
            if len(seq_dets_2D) != 0:
                try:
                    dets_2D = seq_dets_2D[seq_dets_2D[:, 0] == frame, 1:5]
                    dets_2D_conf = seq_dets_2D[seq_dets_2D[:, 0] == frame, -1]
                except:
                    print(seq_dets_2D)
            else:
                dets_2D = []
                dets_2D_conf = []

            # 数据融合
            detection_2D_fusion, detection_3Dto2D_fusion, detection_3D_fusion, detection_2D_only, detection_3Dto2D_only, detection_3D_only, detection_2D_only_conf, detection_3D_fusion_conf = \
                datafusion2Dand3D(dets_3D_camera, dets_2D, dets_3Dto2D_image, additional_info, dets_2D_conf)

            detection_2D_only_tlwh = np.array([convert_x1y1x2y2_to_tlwh(i) for i in detection_2D_only])

            start_time = time.time()
            trackers, trackers_2d = tracker.update(detection_3D_fusion, detection_2D_only_tlwh, detection_3D_only, detection_3Dto2D_only,
                                                  additional_info, calib_file_seq, img_0, detection_2D_only_conf, detection_3D_fusion_conf)
            cycle_time = time.time() - start_time
            total_time += cycle_time

            # 输出处理
            total_frames += 1
            total_image += 1
            
            # 每100帧输出一次自适应回溯统计
            if total_image % 100 == 0:
                active_tracks = [t for t in tracker.tracker.tracks_3d if not t.is_deleted()]
                print(f"  Frame {total_image}: {len(active_tracks)} active tracks")

            if len(trackers) > 0:
                for d in trackers:
                    bbox3d = d.flatten()
                    bbox3d_tmp = bbox3d[1:8]
                    id_tmp = int(bbox3d[0])
                    ori_tmp = bbox3d[8]
                    type_tmp = det_id2str[bbox3d[9]]
                    bbox2d_tmp_trk = bbox3d[10:14]
                    conf_tmp = bbox3d[14]
                    color = compute_color_for_id(id_tmp)
                    label = f'{id_tmp} {type_tmp}'
                    
                    with open(txt_path, 'a') as f:
                        str_to_write = '%d %d %s 0 0 %f %f %f %f %f %f %f %f %f %f %f %f %f\n' % (
                            frame, id_tmp, type_tmp, ori_tmp, bbox2d_tmp_trk[0],
                            bbox2d_tmp_trk[1], bbox2d_tmp_trk[2], bbox2d_tmp_trk[3],
                            bbox3d_tmp[0], bbox3d_tmp[1], bbox3d_tmp[2], bbox3d_tmp[3],
                            bbox3d_tmp[4], bbox3d_tmp[5], bbox3d_tmp[6], conf_tmp)
                        f.write(str_to_write)
                        show_image_with_boxes(img_0, bbox3d_tmp, image_path, color, img0_name, label, calib_file_seq, line_thickness=1)

        sequence_time = time.time() - sequence_start_time
        processed_sequences += 1
        print(f'  Sequence {image_filename} completed in {sequence_time:.2f}s')
        i += 1

    print('='*60)
    print('提出方法实验完成')
    print(f'总处理时间: {total_time:.2f}s')
    print(f'总帧数: {total_frames}')
    print(f'平均FPS: {total_frames/total_time:.2f}')
    print(f'结果保存位置: {save_root}')
    
    # 输出自适应回溯统计
    print()
    print('自适应回溯关联统计:')
    print(f'  - 自适应速度阈值: 2.0 m/s')
    print(f'  - 高速目标回溯策略: 2帧')
    print(f'  - 低速目标回溯策略: 3帧')
    print(f'  - 最大轨迹年龄: 25帧')
    print('='*60)

if __name__ == '__main__':
    main()

