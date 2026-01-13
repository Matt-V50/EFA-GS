import os
import pty
import select
import subprocess


output_dir_prefix = "Rogers_8"

scaler_max = 1.5
interval_time = 2
scaler_min = 1.0
diffscale = 'True'
output_dir = output_dir_prefix + "_s" + str(scaler_max)+"_t" + str(interval_time)

image_root = f"/home/matt/civss/Matt/Dataset/Blendswap/Render/pick/13078_toad"
output_dir = f"/home/matt/civss/Matt/GS-Output/EFA-Mip-GS"
cmd = f"OMP_NUM_THREADS=4 python Mip-Splatting/train.py -s {image_root} -m {output_dir}/pick_13078_toad -r {1}  --kernel_size 0.1 --init_scaling_multiplier_max {scaler_max} --init_scaling_multiplier_min {scaler_min} --interval_times {interval_time} --diffscale {diffscale}"
eval_cmd = f"python Mip-Splatting/evaluate_metrics.py -s {image_root} -m {output_dir}/pick_13078_toad --iterations 7000 30000"

def run_with_live_output(cmd):
    """运行命令并实时显示输出，正确处理 tqdm"""
    master_fd, slave_fd = pty.openpty()
    
    process = subprocess.Popen(
        cmd,
        shell=True,
        stdout=slave_fd,
        stderr=slave_fd,
        close_fds=True
    )
    os.close(slave_fd)
    
    output_lines = []
    
    while True:
        ready, _, _ = select.select([master_fd], [], [], 0.1)
        if ready:
            try:
                data = os.read(master_fd, 1024).decode('utf-8', errors='replace')
                if data:
                    print(data, end='', flush=True)
                    output_lines.append(data)
            except OSError:
                break
        
        if process.poll() is not None:
            # 读取剩余输出
            while True:
                try:
                    data = os.read(master_fd, 1024).decode('utf-8', errors='replace')
                    if not data:
                        break
                    print(data, end='', flush=True)
                    output_lines.append(data)
                except OSError:
                    break
            break
    
    os.close(master_fd)
    return process.returncode, ''.join(output_lines)

run_with_live_output(cmd)
run_with_live_output(eval_cmd)