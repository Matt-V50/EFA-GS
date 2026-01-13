import os
import subprocess


output_dir_prefix = "Rogers_8"

scaler_max = 1.5
interval_time = 2
scaler_min = 1.0
diffscale = 'True'
output_dir = output_dir_prefix + "_s" + str(scaler_max)+"_t" + str(interval_time)

image_root = f"/home/matt/civss/Matt/Dataset/Blendswap/Render/pick/13078_toad"
output_dir = f"/home/matt/civss/Matt/GS-Output/EFA-GS"
cmd = f"OMP_NUM_THREADS=4 python 3DGS/train.py -s {image_root} -m {output_dir}/pick_13078_toad -r {1} --init_scaling_multiplier_max {scaler_max} --init_scaling_multiplier_min {scaler_min} --interval_times {interval_time} --diffscale {diffscale}"
eval_cmd = f"python 3DGS/evaluate_metrics.py -s {image_root} -m {output_dir}/pick_13078_toad --iterations 7000 30000"

def run_with_live_output(cmd):
    """运行命令并实时显示输出"""
    process = subprocess.Popen(cmd, 
                                shell=True,
                                stdout=subprocess.PIPE, 
                                stderr=subprocess.STDOUT,  # 合并 stderr 到 stdout
                                universal_newlines=True, 
                                bufsize=1)
    output_lines = []
    
    for line in iter(process.stdout.readline, ''):
        print(line.rstrip())  # 实时显示
        output_lines.append(line.rstrip())

    process.wait()
    
    return process.returncode, '\n'.join(output_lines)

run_with_live_output(cmd)
run_with_live_output(eval_cmd)