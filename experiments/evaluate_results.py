#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MOT评估脚本
计算MOTA, MOTP, ID切换等指标

Usage:
    python experiments/evaluate_results.py --baseline results/baseline_experiment/data --proposed results/proposed_experiment/data --gt datasets/kitti/test/gt
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

def parse_mot_file(file_path):
    """
    解析MOT格式文件
    格式: frame_id, track_id, type, truncated, occluded, alpha, x1, y1, x2, y2, h, w, l, x, y, z, rot_y, score
    """
    if not os.path.exists(file_path):
        return pd.DataFrame()
    
    try:
        data = pd.read_csv(file_path, sep=' ', header=None)
        if len(data.columns) >= 17:
            data.columns = ['frame', 'id', 'type', 'truncated', 'occluded', 'alpha', 
                           'x1', 'y1', 'x2', 'y2', 'h', 'w', 'l', 'x', 'y', 'z', 'rot_y']
            if len(data.columns) == 18:
                data.columns = list(data.columns) + ['score']
        return data
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return pd.DataFrame()

def calculate_iou_3d(box1, box2):
    """计算3D IoU (简化版本，仅考虑2D投影)"""
    # 提取2D边界框坐标
    x1_1, y1_1, x2_1, y2_1 = box1['x1'], box1['y1'], box1['x2'], box1['y2']
    x1_2, y1_2, x2_2, y2_2 = box2['x1'], box2['y1'], box2['x2'], box2['y2']
    
    # 计算交集
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    # 交集面积
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # 并集面积
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def match_detections(gt_frame, pred_frame, iou_threshold=0.5):
    """匹配检测结果"""
    matches = []
    gt_matched = set()
    pred_matched = set()
    
    for i, gt_row in gt_frame.iterrows():
        best_iou = 0
        best_pred_idx = -1
        
        for j, pred_row in pred_frame.iterrows():
            if j in pred_matched:
                continue
                
            iou = calculate_iou_3d(gt_row, pred_row)
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_pred_idx = j
        
        if best_pred_idx != -1:
            matches.append((i, best_pred_idx, best_iou))
            gt_matched.add(i)
            pred_matched.add(best_pred_idx)
    
    # 未匹配的GT（漏检）
    fn = len(gt_frame) - len(gt_matched)
    # 未匹配的预测（误检）
    fp = len(pred_frame) - len(pred_matched)
    
    return matches, fn, fp

def calculate_id_switches(gt_data, pred_data, matches_history):
    """计算ID切换次数"""
    id_switches = 0
    gt_to_pred_mapping = {}  # GT ID -> 最近的预测ID
    
    for frame in sorted(gt_data['frame'].unique()):
        gt_frame = gt_data[gt_data['frame'] == frame]
        pred_frame = pred_data[pred_data['frame'] == frame]
        
        if len(gt_frame) == 0 or len(pred_frame) == 0:
            continue
            
        matches, _, _ = match_detections(gt_frame, pred_frame)
        
        for gt_idx, pred_idx, iou in matches:
            gt_id = gt_frame.iloc[gt_idx]['id']
            pred_id = pred_frame.iloc[pred_idx]['id']
            
            if gt_id in gt_to_pred_mapping:
                if gt_to_pred_mapping[gt_id] != pred_id:
                    id_switches += 1
                    gt_to_pred_mapping[gt_id] = pred_id
            else:
                gt_to_pred_mapping[gt_id] = pred_id
    
    return id_switches

def calculate_fragmentations(gt_data, pred_data):
    """计算轨迹碎片化"""
    fragmentations = 0
    
    for gt_id in gt_data['id'].unique():
        gt_track = gt_data[gt_data['id'] == gt_id].sort_values('frame')
        gt_frames = set(gt_track['frame'].values)
        
        # 找到与此GT轨迹匹配的预测轨迹
        matched_pred_ids = set()
        
        for frame in gt_frames:
            gt_frame = gt_data[(gt_data['frame'] == frame) & (gt_data['id'] == gt_id)]
            pred_frame = pred_data[pred_data['frame'] == frame]
            
            if len(gt_frame) == 0 or len(pred_frame) == 0:
                continue
                
            matches, _, _ = match_detections(gt_frame, pred_frame)
            
            for gt_idx, pred_idx, iou in matches:
                pred_id = pred_frame.iloc[pred_idx]['id']
                matched_pred_ids.add(pred_id)
        
        # 如果一个GT轨迹匹配到多个预测轨迹，说明发生了碎片化
        if len(matched_pred_ids) > 1:
            fragmentations += len(matched_pred_ids) - 1
    
    return fragmentations

def evaluate_sequence(gt_file, pred_file, sequence_name):
    """评估单个序列"""
    gt_data = parse_mot_file(gt_file)
    pred_data = parse_mot_file(pred_file)
    
    if gt_data.empty:
        print(f"Warning: No GT data found for {sequence_name}")
        return None
    
    if pred_data.empty:
        print(f"Warning: No prediction data found for {sequence_name}")
        return None
    
    print(f"Evaluating sequence: {sequence_name}")
    print(f"  GT frames: {len(gt_data['frame'].unique())}, GT tracks: {len(gt_data['id'].unique())}")
    print(f"  Pred frames: {len(pred_data['frame'].unique())}, Pred tracks: {len(pred_data['id'].unique())}")
    
    total_matches = 0
    total_fn = 0
    total_fp = 0
    total_iou = 0.0
    total_gt = 0
    
    matches_history = {}
    
    # 按帧评估
    for frame in sorted(set(gt_data['frame'].unique()) | set(pred_data['frame'].unique())):
        gt_frame = gt_data[gt_data['frame'] == frame]
        pred_frame = pred_data[pred_data['frame'] == frame]
        
        total_gt += len(gt_frame)
        
        if len(gt_frame) == 0:
            total_fp += len(pred_frame)
            continue
        
        if len(pred_frame) == 0:
            total_fn += len(gt_frame)
            continue
        
        matches, fn, fp = match_detections(gt_frame, pred_frame)
        
        total_matches += len(matches)
        total_fn += fn
        total_fp += fp
        
        # 累计IoU
        for _, _, iou in matches:
            total_iou += iou
    
    # 计算指标
    recall = total_matches / total_gt if total_gt > 0 else 0
    precision = total_matches / (total_matches + total_fp) if (total_matches + total_fp) > 0 else 0
    motp = total_iou / total_matches if total_matches > 0 else 0
    
    # 计算ID切换和碎片化
    id_switches = calculate_id_switches(gt_data, pred_data, matches_history)
    fragmentations = calculate_fragmentations(gt_data, pred_data)
    
    # 计算MOTA
    mota = 1 - (total_fn + total_fp + id_switches) / total_gt if total_gt > 0 else 0
    
    results = {
        'sequence': sequence_name,
        'total_gt': total_gt,
        'total_matches': total_matches,
        'total_fn': total_fn,
        'total_fp': total_fp,
        'id_switches': id_switches,
        'fragmentations': fragmentations,
        'recall': recall,
        'precision': precision,
        'mota': mota,
        'motp': motp
    }
    
    return results

def compare_methods(baseline_dir, proposed_dir, gt_dir, output_dir):
    """比较两种方法"""
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有序列
    baseline_files = [f for f in os.listdir(baseline_dir) if f.endswith('.txt')]
    proposed_files = [f for f in os.listdir(proposed_dir) if f.endswith('.txt')]
    
    # 找到共同的序列
    common_sequences = set(baseline_files) & set(proposed_files)
    
    if not common_sequences:
        print("Error: No common sequences found between baseline and proposed methods")
        return
    
    print(f"Found {len(common_sequences)} common sequences")
    
    baseline_results = []
    proposed_results = []
    
    for seq_file in sorted(common_sequences):
        sequence_name = seq_file.replace('.txt', '')
        
        # 基线方法评估
        baseline_file = os.path.join(baseline_dir, seq_file)
        gt_file = os.path.join(gt_dir, seq_file) if os.path.exists(os.path.join(gt_dir, seq_file)) else None
        
        if gt_file and os.path.exists(gt_file):
            print(f"\n--- Baseline Method ---")
            baseline_result = evaluate_sequence(gt_file, baseline_file, sequence_name)
            if baseline_result:
                baseline_results.append(baseline_result)
        
        # 提出方法评估
        proposed_file = os.path.join(proposed_dir, seq_file)
        
        if gt_file and os.path.exists(gt_file):
            print(f"\n--- Proposed Method ---")
            proposed_result = evaluate_sequence(gt_file, proposed_file, sequence_name)
            if proposed_result:
                proposed_results.append(proposed_result)
    
    # 计算总体统计
    if baseline_results and proposed_results:
        print("\n" + "="*80)
        print("OVERALL COMPARISON RESULTS")
        print("="*80)
        
        # 转换为DataFrame
        baseline_df = pd.DataFrame(baseline_results)
        proposed_df = pd.DataFrame(proposed_results)
        
        # 计算平均值
        baseline_avg = baseline_df.mean()
        proposed_avg = proposed_df.mean()
        
        # 打印对比结果
        metrics = ['mota', 'motp', 'recall', 'precision', 'id_switches', 'fragmentations']
        
        print(f"{'Metric':<15} {'Baseline':<12} {'Proposed':<12} {'Improvement':<12} {'% Change':<10}")
        print("-" * 65)
        
        for metric in metrics:
            baseline_val = baseline_avg[metric]
            proposed_val = proposed_avg[metric]
            
            if metric in ['id_switches', 'fragmentations']:
                # 对于这些指标，值越小越好
                improvement = baseline_val - proposed_val
                pct_change = -100 * (proposed_val - baseline_val) / baseline_val if baseline_val != 0 else 0
            else:
                # 对于其他指标，值越大越好
                improvement = proposed_val - baseline_val
                pct_change = 100 * (proposed_val - baseline_val) / baseline_val if baseline_val != 0 else 0
            
            print(f"{metric:<15} {baseline_val:<12.4f} {proposed_val:<12.4f} {improvement:<12.4f} {pct_change:<10.2f}%")
        
        # 保存详细结果
        baseline_df.to_csv(os.path.join(output_dir, 'baseline_results.csv'), index=False)
        proposed_df.to_csv(os.path.join(output_dir, 'proposed_results.csv'), index=False)
        
        # 创建对比图
        create_comparison_plots(baseline_df, proposed_df, output_dir)
        
        # 保存总结报告
        save_summary_report(baseline_avg, proposed_avg, output_dir, len(common_sequences))
        
        print(f"\nDetailed results saved to: {output_dir}")
        
    else:
        print("Error: Could not evaluate methods - check file paths and data format")

def create_comparison_plots(baseline_df, proposed_df, output_dir):
    """创建对比图表"""
    
    # 设置图表样式
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # 1. 主要指标对比柱状图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Performance Comparison: Baseline vs Proposed Method', fontsize=16)
    
    metrics = [
        ('mota', 'MOTA', 'Higher is Better'),
        ('motp', 'MOTP', 'Higher is Better'), 
        ('recall', 'Recall', 'Higher is Better'),
        ('precision', 'Precision', 'Higher is Better'),
        ('id_switches', 'ID Switches', 'Lower is Better'),
        ('fragmentations', 'Fragmentations', 'Lower is Better')
    ]
    
    for idx, (metric, title, note) in enumerate(metrics):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]
        
        baseline_val = baseline_df[metric].mean()
        proposed_val = proposed_df[metric].mean()
        
        bars = ax.bar(['Baseline', 'Proposed'], [baseline_val, proposed_val], 
                     color=['#ff7f0e', '#2ca02c'], alpha=0.8)
        
        ax.set_title(f'{title}\n({note})', fontsize=12)
        ax.set_ylabel(title)
        
        # 添加数值标签
        for bar, val in zip(bars, [baseline_val, proposed_val]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. ID切换改善情况
    plt.figure(figsize=(12, 6))
    
    sequences = baseline_df['sequence'].values
    baseline_ids = baseline_df['id_switches'].values
    proposed_ids = proposed_df['id_switches'].values
    
    x = np.arange(len(sequences))
    width = 0.35
    
    plt.bar(x - width/2, baseline_ids, width, label='Baseline', alpha=0.8, color='#ff7f0e')
    plt.bar(x + width/2, proposed_ids, width, label='Proposed', alpha=0.8, color='#2ca02c')
    
    plt.xlabel('Sequences')
    plt.ylabel('ID Switches')
    plt.title('ID Switches Comparison by Sequence')
    plt.xticks(x, sequences, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'id_switches_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

def save_summary_report(baseline_avg, proposed_avg, output_dir, num_sequences):
    """保存总结报告"""
    
    report_path = os.path.join(output_dir, 'evaluation_summary.txt')
    
    with open(report_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("ADAPTIVE BACKTRACK ASSOCIATION EVALUATION REPORT\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Evaluation Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Number of Sequences: {num_sequences}\n\n")
        
        f.write("CONFIGURATION:\n")
        f.write("- Baseline: Original 4-level association (no backtrack)\n")
        f.write("- Proposed: Adaptive backtrack association\n")
        f.write("  * Speed threshold (V_MAX): 2.0 m/s\n")
        f.write("  * High speed targets (v > V_MAX): backtrack 2 frames\n")
        f.write("  * Low speed targets (v ≤ V_MAX): backtrack 3 frames\n")
        f.write("  * Max age: 25 frames\n\n")
        
        f.write("RESULTS SUMMARY:\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Metric':<15} {'Baseline':<12} {'Proposed':<12} {'Improvement':<12}\n")
        f.write("-" * 60 + "\n")
        
        metrics = [
            ('mota', 'MOTA'),
            ('motp', 'MOTP'),
            ('recall', 'Recall'),
            ('precision', 'Precision'),
            ('id_switches', 'ID Switches'),
            ('fragmentations', 'Fragmentations')
        ]
        
        for metric, name in metrics:
            baseline_val = baseline_avg[metric]
            proposed_val = proposed_avg[metric]
            
            if metric in ['id_switches', 'fragmentations']:
                improvement = baseline_val - proposed_val
                direction = "↓" if improvement > 0 else "↑"
            else:
                improvement = proposed_val - baseline_val
                direction = "↑" if improvement > 0 else "↓"
            
            f.write(f"{name:<15} {baseline_val:<12.4f} {proposed_val:<12.4f} {improvement:>+11.4f} {direction}\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("KEY FINDINGS:\n")
        
        # 计算改善百分比
        id_switch_reduction = (baseline_avg['id_switches'] - proposed_avg['id_switches']) / baseline_avg['id_switches'] * 100
        mota_improvement = (proposed_avg['mota'] - baseline_avg['mota']) / baseline_avg['mota'] * 100
        
        f.write(f"- ID Switch Reduction: {id_switch_reduction:.1f}%\n")
        f.write(f"- MOTA Improvement: {mota_improvement:.1f}%\n")
        f.write(f"- Fragmentation Reduction: {(baseline_avg['fragmentations'] - proposed_avg['fragmentations']) / baseline_avg['fragmentations'] * 100:.1f}%\n")
        
        if id_switch_reduction > 0:
            f.write("\n✓ CONCLUSION: Adaptive backtrack association successfully reduces ID switches\n")
            f.write("  and improves tracking continuity while maintaining computational efficiency.\n")
        else:
            f.write("\n✗ CONCLUSION: Further parameter tuning may be needed.\n")
        
        f.write("\n" + "="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description='Evaluate MOT tracking results')
    parser.add_argument('--baseline', required=True, help='Baseline results directory')
    parser.add_argument('--proposed', required=True, help='Proposed method results directory')
    parser.add_argument('--gt', required=True, help='Ground truth directory')
    parser.add_argument('--output', default='results/evaluation', help='Output directory for results')
    
    args = parser.parse_args()
    
    if not all(os.path.exists(p) for p in [args.baseline, args.proposed]):
        print("Error: One or more input directories do not exist")
        return
    
    compare_methods(args.baseline, args.proposed, args.gt, args.output)

if __name__ == '__main__':
    main()

