#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
对比实验一键运行脚本
自动运行基线方法和提出方法，并生成对比报告

Usage:
    python experiments/run_comparison.py
"""

import os
import sys
import time
import subprocess
from datetime import datetime

def run_command(command, description):
    """运行命令并显示进度"""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"Command: {command}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # 运行命令
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        end_time = time.time()
        duration = end_time - start_time
        
        if result.returncode == 0:
            print(f"✓ SUCCESS: {description} completed in {duration:.1f}s")
            if result.stdout:
                print("Output:")
                print(result.stdout[-500:])  # 显示最后500个字符
        else:
            print(f"✗ ERROR: {description} failed")
            print("Error output:")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"✗ EXCEPTION: {e}")
        return False
    
    return True

def check_environment():
    """检查实验环境"""
    print("检查实验环境...")
    
    # 检查必要的目录
    required_dirs = [
        'datasets/kitti/test',
        'tracking',
        'detection', 
        'datasets',
        'visualization'
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"❌ 缺少必要的目录: {missing_dirs}")
        return False
    
    # 检查Python环境
    try:
        import numpy, cv2, torch
        print("✓ 必要的Python库已安装")
    except ImportError as e:
        print(f"❌ 缺少必要的Python库: {e}")
        return False
    
    print("✓ 环境检查通过")
    return True

def main():
    print("🚀 自适应回溯关联对比实验")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 检查环境
    if not check_environment():
        print("❌ 环境检查失败，请检查项目配置")
        return
    
    # 创建实验目录
    os.makedirs('experiments', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    total_start_time = time.time()
    
    # 步骤1: 运行基线方法
    print("\n📊 步骤 1/3: 运行基线方法实验")
    if not run_command("python experiments/run_baseline.py", "基线方法实验"):
        print("❌ 基线方法实验失败")
        return
    
    # 步骤2: 运行提出方法
    print("\n🔬 步骤 2/3: 运行提出方法实验")  
    if not run_command("python experiments/run_proposed.py", "提出方法实验"):
        print("❌ 提出方法实验失败")
        return
    
    # 步骤3: 评估和对比
    print("\n📈 步骤 3/3: 评估结果和生成报告")
    
    # 检查是否有GT数据
    gt_dir = "datasets/kitti/test/gt"
    if os.path.exists(gt_dir):
        eval_command = f"python experiments/evaluate_results.py --baseline results/baseline_experiment/data --proposed results/proposed_experiment/data --gt {gt_dir} --output results/comparison_report"
        if not run_command(eval_command, "结果评估和对比"):
            print("⚠️ 评估失败，但实验数据已生成")
    else:
        print("⚠️ 未找到GT数据，跳过定量评估")
        print("   实验结果已保存到:")
        print("   - 基线方法: results/baseline_experiment/")
        print("   - 提出方法: results/proposed_experiment/")
    
    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    
    # 总结
    print("\n" + "="*60)
    print("🎉 对比实验完成!")
    print("="*60)
    print(f"总耗时: {total_duration/60:.1f} 分钟")
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n📁 结果文件位置:")
    print("├── results/baseline_experiment/     # 基线方法结果")
    print("│   ├── data/                        # 跟踪结果文件")
    print("│   └── image/                       # 可视化图像")
    print("├── results/proposed_experiment/     # 提出方法结果") 
    print("│   ├── data/                        # 跟踪结果文件")
    print("│   └── image/                       # 可视化图像")
    print("└── results/comparison_report/       # 对比分析报告")
    print("    ├── baseline_results.csv         # 基线方法详细指标")
    print("    ├── proposed_results.csv         # 提出方法详细指标")
    print("    ├── performance_comparison.png   # 性能对比图")
    print("    ├── id_switches_comparison.png   # ID切换对比图")
    print("    └── evaluation_summary.txt       # 评估总结报告")
    
    print("\n🔍 关键发现:")
    
    # 尝试读取评估结果
    summary_file = "results/comparison_report/evaluation_summary.txt"
    if os.path.exists(summary_file):
        try:
            with open(summary_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                # 寻找关键发现部分
                in_findings = False
                for line in lines:
                    if "KEY FINDINGS:" in line:
                        in_findings = True
                        continue
                    if in_findings and line.strip():
                        if line.startswith("="):
                            break
                        print(f"  {line.strip()}")
        except Exception as e:
            print(f"  无法读取评估结果: {e}")
    else:
        print("  请查看生成的结果文件进行分析")
    
    print("\n📚 下一步建议:")
    print("1. 查看 evaluation_summary.txt 了解详细对比结果")
    print("2. 分析 performance_comparison.png 中的性能图表")
    print("3. 检查 ID切换减少情况和轨迹连续性改善")
    print("4. 根据结果调优参数或改进算法")
    print("5. 在论文中展示关键实验结果")
    
    print("\n✅ 实验完成! 🎯")

if __name__ == '__main__':
    main()


