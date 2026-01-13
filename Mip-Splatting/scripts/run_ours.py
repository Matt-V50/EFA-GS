import os
from pathlib import Path
import pty
import select
import subprocess
from time import sleep

def run_with_live_output(cmd):
    """运行命令并实时显示输出，正确处理 tqdm"""
    print(f"Running command: \n{cmd}")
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


def get_cmd(input, output, image_dir=None):
    
    scaler_max = 1.5
    interval_time = 2
    scaler_min = 1.0
    diffscale = 'True'
    kernel_size = 0.1

    # 路径配置
    image_root = f"/home/matt/cviss/Matt/Dataset/{input}"  # Blendswap/Render/pick/13078_toad
    output_base_dir = f"/home/matt/cviss/Matt/GS-Output"
    output_full_dir = f"{output_base_dir}/EFA-Mip-GS/{output}"  # Blendswap/Render/pick/13078_toad'strategy}/{output}"  # pick/13078_toad

    cmd = (
        f"OMP_NUM_THREADS=4 "
        f"CUDA_VISIBLE_DEVICES=0 "
        f"python train.py "
        f"-s {image_root} "
        f"-m {output_full_dir} "
        f"{f'-i {image_dir} ' if image_dir is not None else ''}"
        f"-r 1 "
        f"--eval "
        f"--iterations 30000 " # f"--antialiasing "
        f"--test_iterations 7000 30000 "
        f"--save_iterations 7000 30000 "
        f"--init_scaling_multiplier_max {scaler_max} "
        f"--init_scaling_multiplier_min {scaler_min} "
        f"--interval_times {interval_time} "
        f"--diffscale {diffscale} "
        f"--kernel_size {kernel_size}"
    )
    # ============================================================
    # 评估命令
    # ============================================================
    eval_cmd = (
        f"python evaluate_metrics.py -s {image_root} -m {output_full_dir} " # --antialiasing
        f"--iterations 7000 30000"
    )
    # eval_cmd = None
    return cmd, eval_cmd

if __name__ == "__main__":
    # cmd, eval_cmd = get_train_cmd(input="Blendswap/Render/pick/13078_toad", output="Blendswap/pick/13078_toad", 
    #                                 image_dir=None)

    # run_with_live_output(cmd)
    # run_with_live_output(eval_cmd)
    # for factor in [4, 8]:
    #     cmd, eval_cmd = get_cmd(input="Rogers/Tower_0529", 
    #                                   output=f"Rogers/Tower_0529_{factor}", image_dir=f"images_{factor}",
    #                                   )

    #     run_with_live_output(cmd)
    #     run_with_live_output(eval_cmd)

    # start after 2 hours

    dataset_root = Path("/mnt/cviss/Matt/Dataset")
    root = dataset_root / "Mip-NeRF360/360_v2/"
    for scene_dir in root.iterdir():
        if not scene_dir.is_dir():
            continue
        input_path = Path(f"Mip-NeRF360/360_v2/{scene_dir.name}")
        for factor in [4, 8]:
            output_path = f"Mip-NeRF360/360_v2/{scene_dir.name}_{factor}"
            cmd, eval_cmd = get_cmd(input=input_path, output=output_path, image_dir=f"images_{factor}")
            run_with_live_output(cmd)
            run_with_live_output(eval_cmd)