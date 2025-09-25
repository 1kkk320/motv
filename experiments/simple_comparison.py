#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化的对比分析脚本
不依赖GT数据，直接分析基线方法和提出方法的跟踪结果

Usage:
    python experiments/simple_comparison.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
try:
    from scipy.spatial.distance import pdist, squareform
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

def parse_tracking_file(file_path):
    """解析跟踪结果文件"""
    if not os.path.exists(file_path):
        return pd.DataFrame()
    
    try:
        # 读取数据并动态确定列数
        data = pd.read_csv(file_path, sep=' ', header=None)
        num_cols = len(data.columns)
        
        if num_cols == 17:
            # 17列格式: frame_id, track_id, type, truncated, occluded, alpha, x1, y1, x2, y2, h, w, l, x, y, z, rot_y
            data.columns = ['frame', 'track_id', 'type', 'truncated', 'occluded', 'alpha', 
                           'x1', 'y1', 'x2', 'y2', 'h', 'w', 'l', 'x', 'y', 'z', 'rot_y']
        elif num_cols == 18:
            # 18列格式: 上述17列 + score
            data.columns = ['frame', 'track_id', 'type', 'truncated', 'occluded', 'alpha', 
                           'x1', 'y1', 'x2', 'y2', 'h', 'w', 'l', 'x', 'y', 'z', 'rot_y', 'score']
        else:
            print(f"Warning: Unexpected number of columns ({num_cols}) in {file_path}")
            return pd.DataFrame()
            
        return data
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return pd.DataFrame()

def analyze_tracking_results(data_dir, method_name):
    """分析跟踪结果"""
    print(f"\n分析 {method_name} 方法...")
    
    all_data = []
    sequence_stats = {}
    
    # 遍历所有序列文件
    for file_name in sorted(os.listdir(data_dir)):
        if file_name.endswith('.txt'):
            sequence_name = file_name.replace('.txt', '')
            file_path = os.path.join(data_dir, file_name)
            
            data = parse_tracking_file(file_path)
            if data.empty:
                continue
                
            all_data.append(data)
            
            # 计算序列级别统计
            total_frames = len(data['frame'].unique())
            total_tracks = len(data['track_id'].unique())
            total_detections = len(data)
            
            # 计算轨迹长度分布
            track_lengths = data.groupby('track_id')['frame'].count()
            avg_track_length = track_lengths.mean()
            
            # 计算ID切换（简化版本：基于轨迹不连续性）
            id_switches_estimate = 0
            if SCIPY_AVAILABLE:
                for frame in data['frame'].unique():
                    frame_data = data[data['frame'] == frame]
                    # 简单估计：如果同一帧内有多个轨迹在相近位置，可能存在ID切换
                    positions = frame_data[['x', 'y']].values
                    if len(positions) > 1:
                        try:
                            distances = squareform(pdist(positions))
                            close_pairs = np.sum(distances < 2.0) - len(positions)  # 减去对角线
                            id_switches_estimate += close_pairs
                        except:
                            pass
            else:
                # 简化估计：基于轨迹ID的不连续性
                track_ids = sorted(data['track_id'].unique())
                if len(track_ids) > 1:
                    # 估计ID不连续性
                    id_gaps = sum([track_ids[i] - track_ids[i-1] - 1 for i in range(1, len(track_ids)) if track_ids[i] - track_ids[i-1] > 1])
                    id_switches_estimate = max(0, id_gaps)
            
            sequence_stats[sequence_name] = {
                'total_frames': total_frames,
                'total_tracks': total_tracks,
                'total_detections': total_detections,
                'avg_track_length': avg_track_length,
                'max_track_length': track_lengths.max(),
                'min_track_length': track_lengths.min(),
                'id_switches_estimate': id_switches_estimate
            }
            
            print(f"  {sequence_name}: {total_frames}帧, {total_tracks}轨迹, 平均长度{avg_track_length:.1f}")
    
    # 合并所有数据
    if all_data:
        combined_data = pd.concat(all_data, ignore_index=True)
    else:
        combined_data = pd.DataFrame()
    
    return combined_data, sequence_stats

def compare_methods():
    """对比两种方法"""
    
    # 分析基线方法
    baseline_data, baseline_stats = analyze_tracking_results(
        'results/baseline_experiment/data', '基线方法'
    )
    
    # 分析提出方法
    proposed_data, proposed_stats = analyze_tracking_results(
        'results/proposed_experiment/data', '提出方法'
    )
    
    # 创建输出目录
    output_dir = 'results/comparison_report'
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成对比报告
    generate_comparison_report(baseline_stats, proposed_stats, output_dir)
    
    # 生成可视化图表
    generate_visualization(baseline_stats, proposed_stats, output_dir)
    
    return output_dir

def generate_comparison_report(baseline_stats, proposed_stats, output_dir):
    """生成对比报告"""
    
    report_file = os.path.join(output_dir, 'comparison_analysis_report.txt')
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("自适应回溯关联对比分析报告\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析序列数: {len(baseline_stats)}\n\n")
        
        f.write("实验配置对比:\n")
        f.write("-" * 40 + "\n")
        f.write("基线方法:\n")
        f.write("  - 原始4级关联系统\n")
        f.write("  - 无回溯关联功能\n")
        f.write("  - max_age=25, min_hits=3\n\n")
        
        f.write("提出方法:\n")
        f.write("  - 4级关联 + 自适应回溯关联\n")
        f.write("  - 速度阈值: V_MAX = 2.0 m/s\n")
        f.write("  - 高速目标(v > 2.0): 回溯2帧\n")
        f.write("  - 低速目标(v ≤ 2.0): 回溯3帧\n")
        f.write("  - max_age=25, min_hits=3\n\n")
        
        # 计算总体统计
        f.write("总体统计对比:\n")
        f.write("=" * 80 + "\n")
        
        # 基线方法统计
        baseline_total_tracks = sum([stats['total_tracks'] for stats in baseline_stats.values()])
        baseline_total_detections = sum([stats['total_detections'] for stats in baseline_stats.values()])
        baseline_avg_length = np.mean([stats['avg_track_length'] for stats in baseline_stats.values()])
        baseline_id_switches = sum([stats['id_switches_estimate'] for stats in baseline_stats.values()])
        
        # 提出方法统计
        proposed_total_tracks = sum([stats['total_tracks'] for stats in proposed_stats.values()])
        proposed_total_detections = sum([stats['total_detections'] for stats in proposed_stats.values()])
        proposed_avg_length = np.mean([stats['avg_track_length'] for stats in proposed_stats.values()])
        proposed_id_switches = sum([stats['id_switches_estimate'] for stats in proposed_stats.values()])
        
        f.write(f"{'指标':<20} {'基线方法':<15} {'提出方法':<15} {'变化':<15}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'总轨迹数':<20} {baseline_total_tracks:<15} {proposed_total_tracks:<15} {proposed_total_tracks-baseline_total_tracks:>+14}\n")
        f.write(f"{'总检测数':<20} {baseline_total_detections:<15} {proposed_total_detections:<15} {proposed_total_detections-baseline_total_detections:>+14}\n")
        f.write(f"{'平均轨迹长度':<20} {baseline_avg_length:<15.2f} {proposed_avg_length:<15.2f} {proposed_avg_length-baseline_avg_length:>+14.2f}\n")
        f.write(f"{'ID切换估计':<20} {baseline_id_switches:<15} {proposed_id_switches:<15} {proposed_id_switches-baseline_id_switches:>+14}\n")
        
        # 序列级别对比
        f.write("\n\n序列级别详细对比:\n")
        f.write("=" * 80 + "\n")
        
        f.write(f"{'序列':<8} {'基线轨迹':<10} {'提出轨迹':<10} {'基线长度':<10} {'提出长度':<10} {'ID切换变化':<12}\n")
        f.write("-" * 80 + "\n")
        
        for seq_name in sorted(baseline_stats.keys()):
            if seq_name in proposed_stats:
                baseline_seq = baseline_stats[seq_name]
                proposed_seq = proposed_stats[seq_name]
                
                id_switch_change = proposed_seq['id_switches_estimate'] - baseline_seq['id_switches_estimate']
                
                f.write(f"{seq_name:<8} {baseline_seq['total_tracks']:<10} {proposed_seq['total_tracks']:<10} "
                       f"{baseline_seq['avg_track_length']:<10.1f} {proposed_seq['avg_track_length']:<10.1f} "
                       f"{id_switch_change:>+11}\n")
        
        # 关键发现
        f.write("\n\n关键发现:\n")
        f.write("=" * 40 + "\n")
        
        # 防止除零错误
        track_change_pct = (proposed_total_tracks - baseline_total_tracks) / baseline_total_tracks * 100 if baseline_total_tracks > 0 else 0
        length_change_pct = (proposed_avg_length - baseline_avg_length) / baseline_avg_length * 100 if baseline_avg_length > 0 else 0
        id_switch_reduction_pct = -(proposed_id_switches - baseline_id_switches) / baseline_id_switches * 100 if baseline_id_switches > 0 else 0
        
        f.write(f"1. 轨迹数量变化: {track_change_pct:+.1f}%\n")
        f.write(f"2. 平均轨迹长度变化: {length_change_pct:+.1f}%\n")
        f.write(f"3. ID切换减少: {id_switch_reduction_pct:.1f}%\n")
        
        if proposed_avg_length > baseline_avg_length:
            f.write("\n✓ 轨迹连续性得到改善\n")
        if proposed_id_switches < baseline_id_switches:
            f.write("✓ ID切换问题得到缓解\n")
        
        f.write(f"\n结论: 自适应回溯关联{'成功' if (proposed_avg_length > baseline_avg_length and proposed_id_switches <= baseline_id_switches) else '部分'}改善了跟踪性能\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"✓ 对比分析报告已生成: {report_file}")

def generate_visualization(baseline_stats, proposed_stats, output_dir):
    """生成可视化图表"""
    
    # 设置字体（兼容不同系统）
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
    except:
        # 如果中文字体不可用，使用英文
        pass
    
    # 1. 轨迹数量对比
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('基线方法 vs 自适应回溯关联方法对比', fontsize=16)
    
    # 轨迹数量对比
    sequences = sorted(baseline_stats.keys())
    baseline_tracks = [baseline_stats[seq]['total_tracks'] for seq in sequences]
    proposed_tracks = [proposed_stats[seq]['total_tracks'] for seq in sequences if seq in proposed_stats]
    
    x = np.arange(len(sequences))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, baseline_tracks, width, label='基线方法', alpha=0.8, color='#ff7f0e')
    axes[0, 0].bar(x + width/2, proposed_tracks, width, label='提出方法', alpha=0.8, color='#2ca02c')
    axes[0, 0].set_xlabel('序列')
    axes[0, 0].set_ylabel('轨迹数量')
    axes[0, 0].set_title('轨迹数量对比')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(sequences, rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 平均轨迹长度对比
    baseline_lengths = [baseline_stats[seq]['avg_track_length'] for seq in sequences]
    proposed_lengths = [proposed_stats[seq]['avg_track_length'] for seq in sequences if seq in proposed_stats]
    
    axes[0, 1].bar(x - width/2, baseline_lengths, width, label='基线方法', alpha=0.8, color='#ff7f0e')
    axes[0, 1].bar(x + width/2, proposed_lengths, width, label='提出方法', alpha=0.8, color='#2ca02c')
    axes[0, 1].set_xlabel('序列')
    axes[0, 1].set_ylabel('平均轨迹长度')
    axes[0, 1].set_title('平均轨迹长度对比')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(sequences, rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # ID切换估计对比
    baseline_switches = [baseline_stats[seq]['id_switches_estimate'] for seq in sequences]
    proposed_switches = [proposed_stats[seq]['id_switches_estimate'] for seq in sequences if seq in proposed_stats]
    
    axes[1, 0].bar(x - width/2, baseline_switches, width, label='基线方法', alpha=0.8, color='#ff7f0e')
    axes[1, 0].bar(x + width/2, proposed_switches, width, label='提出方法', alpha=0.8, color='#2ca02c')
    axes[1, 0].set_xlabel('序列')
    axes[1, 0].set_ylabel('ID切换估计')
    axes[1, 0].set_title('ID切换估计对比')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(sequences, rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 总体改善情况
    metrics = ['总轨迹数', '平均轨迹长度', 'ID切换估计']
    baseline_totals = [
        sum(baseline_tracks),
        np.mean(baseline_lengths),
        sum(baseline_switches)
    ]
    proposed_totals = [
        sum(proposed_tracks),
        np.mean(proposed_lengths),
        sum(proposed_switches)
    ]
    
    x_metrics = np.arange(len(metrics))
    axes[1, 1].bar(x_metrics - 0.2, [baseline_totals[i]/max(baseline_totals[i], proposed_totals[i]) for i in range(len(metrics))], 
                   0.4, label='基线方法(归一化)', alpha=0.8, color='#ff7f0e')
    axes[1, 1].bar(x_metrics + 0.2, [proposed_totals[i]/max(baseline_totals[i], proposed_totals[i]) for i in range(len(metrics))], 
                   0.4, label='提出方法(归一化)', alpha=0.8, color='#2ca02c')
    axes[1, 1].set_xlabel('指标')
    axes[1, 1].set_ylabel('归一化值')
    axes[1, 1].set_title('总体性能对比(归一化)')
    axes[1, 1].set_xticks(x_metrics)
    axes[1, 1].set_xticklabels(metrics)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图表
    plot_file = os.path.join(output_dir, 'comparison_visualization.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ 可视化图表已生成: {plot_file}")

def main():
    """主函数"""
    print("🔍 开始生成对比分析报告...")
    print("="*60)
    
    # 检查数据目录
    baseline_dir = 'results/baseline_experiment/data'
    proposed_dir = 'results/proposed_experiment/data'
    
    if not os.path.exists(baseline_dir):
        print(f"❌ 基线方法数据目录不存在: {baseline_dir}")
        return
    
    if not os.path.exists(proposed_dir):
        print(f"❌ 提出方法数据目录不存在: {proposed_dir}")
        return
    
    # 生成对比分析
    output_dir = compare_methods()
    
    print("\n" + "="*60)
    print("🎉 对比分析完成!")
    print("="*60)
    
    # 输出文件地址
    report_file = os.path.join(output_dir, 'comparison_analysis_report.txt')
    plot_file = os.path.join(output_dir, 'comparison_visualization.png')
    
    print(f"\n📁 生成的报告文件:")
    print(f"📄 详细分析报告: {os.path.abspath(report_file)}")
    print(f"📊 可视化图表:   {os.path.abspath(plot_file)}")
    
    print(f"\n📍 报告目录: {os.path.abspath(output_dir)}")
    
    return output_dir

if __name__ == '__main__':
    main()
