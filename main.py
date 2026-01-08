"""
GPU 显存监控器
监控 GPU 空闲状态，空闲时自动占用显存防止被抢占

特点：
- 监控阶段完全使用 nvidia-smi，不创建 CUDA context，零显存占用
- 使用子进程占用显存，可完全释放（杀掉子进程即可）
- 通过记录占用前的进程列表来判断是否有新进程加入
"""

import time
import subprocess
import sys
import os
import logging
import signal
import multiprocessing
from datetime import datetime


def gpu_occupier_process(gpu_id, target_mb, stop_event, compute_interval):
    """
    子进程函数：在指定 GPU 上占用显存并定期执行计算
    """
    import torch
    
    try:
        torch.cuda.set_device(gpu_id)
        target_bytes = target_mb * 1024 * 1024
        tensor_size = target_bytes // 4
        
        dummy_tensor = torch.randn(tensor_size, dtype=torch.float32, device=f'cuda:{gpu_id}')
        actual_used = torch.cuda.memory_allocated(gpu_id) / (1024 ** 2)
        print(f"[子进程 PID={os.getpid()}] GPU {gpu_id}: 已占用 {actual_used:.0f} MB", flush=True)
        
        last_compute_time = time.time()
        
        while not stop_event.is_set():
            current_time = time.time()
            if current_time - last_compute_time >= compute_interval:
                size = 2048
                a = torch.randn(size, size, device=f'cuda:{gpu_id}')
                b = torch.randn(size, size, device=f'cuda:{gpu_id}')
                c = torch.matmul(a, b)
                torch.cuda.synchronize(gpu_id)
                del a, b, c
                last_compute_time = current_time
                print(f"[子进程 PID={os.getpid()}] GPU {gpu_id}: 执行计算以保持利用率", flush=True)
            
            stop_event.wait(timeout=1.0)
        
        print(f"[子进程 PID={os.getpid()}] GPU {gpu_id}: 收到停止信号，退出", flush=True)
        
    except Exception as e:
        print(f"[子进程 PID={os.getpid()}] GPU {gpu_id}: 错误 - {e}", flush=True)


class VRAMMonitor:
    def __init__(self, idle_threshold_minutes=30, check_interval_seconds=60, 
                 gpu_ids=None, compute_interval_seconds=300, log_file='vram_monitor.log'):
        self.idle_threshold = idle_threshold_minutes * 60
        self.check_interval = check_interval_seconds
        self.compute_interval = compute_interval_seconds
        self.gpu_ids = gpu_ids
        self.num_gpus = self.get_num_gpus()
        self.main_pid = os.getpid()
        
        self.setup_logging(log_file)
        
        if self.gpu_ids is None:
            self.gpu_ids = list(range(self.num_gpus))
        
        self.idle_start_times = {gpu_id: None for gpu_id in self.gpu_ids}
        self.models_loaded = {gpu_id: False for gpu_id in self.gpu_ids}
        
        # 子进程相关
        self.occupier_processes = {gpu_id: None for gpu_id in self.gpu_ids}
        self.stop_events = {gpu_id: None for gpu_id in self.gpu_ids}
        self.child_pids = {gpu_id: None for gpu_id in self.gpu_ids}
        
        # 关键：记录占用前该 GPU 上的进程 PID 集合（不包括我们的进程）
        self.known_pids_before_occupy = {gpu_id: set() for gpu_id in self.gpu_ids}
        
        self.log_and_print(f"检测到 {self.num_gpus} 张GPU")
        self.log_and_print(f"将监控以下GPU: {self.gpu_ids}")
        self.log_and_print(f"每 {compute_interval_seconds} 秒执行一次GPU计算以保持利用率")
        self.log_and_print(f"日志保存到: {log_file}")
        self.log_and_print(f"主进程 PID: {self.main_pid}")
        self.log_and_print("监控模式: 记录占用前进程，检测新进程加入")
    
    def setup_logging(self, log_file):
        self.logger = logging.getLogger('VRAMMonitor')
        self.logger.setLevel(logging.INFO)
        self.logger.handlers = []
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s',
                                     datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def log_and_print(self, message, level='info'):
        if level == 'info':
            self.logger.info(message)
        elif level == 'warning':
            self.logger.warning(message)
        elif level == 'error':
            self.logger.error(message)
        
    def get_num_gpus(self):
        try:
            result = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=count', '--format=csv,noheader'],
                encoding='utf-8'
            )
            return int(result.strip().split('\n')[0])
        except Exception as e:
            print(f"获取GPU数量失败: {e}")
            return 0
    
    def get_gpu_processes(self, gpu_id):
        """获取指定GPU上运行的进程信息"""
        try:
            result = subprocess.check_output(
                ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                 '--format=csv,noheader,nounits', f'--id={gpu_id}'],
                encoding='utf-8'
            )
            
            processes = []
            lines = result.strip().split('\n')
            for line in lines:
                if line.strip():
                    parts = line.split(',')
                    if len(parts) >= 3:
                        pid = int(parts[0].strip())
                        process_name = parts[1].strip()
                        used_memory = int(parts[2].strip())
                        processes.append((pid, process_name, used_memory))
            
            return processes
        except subprocess.CalledProcessError:
            return []
        except Exception as e:
            self.log_and_print(f"获取GPU {gpu_id} 进程信息失败: {e}", 'error')
            return []
    
    def get_gpu_pids(self, gpu_id):
        """获取指定GPU上的所有进程PID集合"""
        processes = self.get_gpu_processes(gpu_id)
        return {p[0] for p in processes}
    
    def has_new_processes(self, gpu_id):
        """
        检查是否有新进程加入（相对于我们占用时的进程列表）
        返回: (是否有新进程, 新进程列表)
        """
        current_pids = self.get_gpu_pids(gpu_id)
        known_pids = self.known_pids_before_occupy.get(gpu_id, set())
        
        # 排除我们自己的子进程 PID
        child_pid = self.child_pids.get(gpu_id)
        if child_pid:
            current_pids = current_pids - {child_pid}
        
        # 计算新增的 PID
        new_pids = current_pids - known_pids
        
        if new_pids:
            # 获取新进程的详细信息
            processes = self.get_gpu_processes(gpu_id)
            new_processes = [p for p in processes if p[0] in new_pids]
            return True, new_processes
        
        return False, []
    
    def has_other_processes(self, gpu_id):
        """
        判断GPU上是否有其他进程
        如果我们正在占用该GPU，则检查是否有新进程加入
        如果我们没有占用，则检查是否有任何进程
        """
        processes = self.get_gpu_processes(gpu_id)
        
        if not processes:
            return False
        
        # 如果我们正在占用该 GPU，检查是否有新进程
        if self.models_loaded[gpu_id]:
            has_new, new_procs = self.has_new_processes(gpu_id)
            if has_new:
                self.log_and_print(f"GPU {gpu_id}: 检测到新进程加入:")
                for pid, name, mem in new_procs:
                    self.log_and_print(f"  - PID: {pid}, 进程: {name}, 显存: {mem} MB")
            return has_new
        else:
            # 我们没有占用，检查是否有任何进程
            self.log_and_print(f"GPU {gpu_id}: 检测到其他进程:")
            for pid, name, mem in processes:
                self.log_and_print(f"  - PID: {pid}, 进程: {name}, 显存: {mem} MB")
            return True
    
    def get_gpu_memory_usage(self, gpu_id=None):
        """获取GPU显存使用情况（MB）"""
        try:
            result = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used,memory.total', 
                 '--format=csv,nounits,noheader'],
                encoding='utf-8'
            )
            lines = result.strip().split('\n')
            
            if gpu_id is not None:
                if gpu_id < len(lines):
                    used, total = map(int, lines[gpu_id].split(','))
                    return used, total
                else:
                    return None, None
            else:
                gpu_info = []
                for line in lines:
                    used, total = map(int, line.split(','))
                    gpu_info.append((used, total))
                return gpu_info
        except Exception as e:
            self.log_and_print(f"获取GPU信息失败: {e}", 'error')
            return None
    
    def is_gpu_idle(self, gpu_id, threshold_mb=100):
        """判断指定GPU是否空闲"""
        # 检查是否有其他/新进程
        if self.has_other_processes(gpu_id):
            return False
        
        # 检查显存占用
        used, total = self.get_gpu_memory_usage(gpu_id)
        if used is None:
            return False
        
        return used < threshold_mb
    
    def load_dummy_model(self, gpu_id):
        """启动子进程来占用指定GPU的显存"""
        try:
            self.log_and_print(f"GPU {gpu_id}: 启动子进程占用显存...")
            
            # 记录当前 GPU 上的进程（在我们占用之前）
            current_pids = self.get_gpu_pids(gpu_id)
            self.known_pids_before_occupy[gpu_id] = current_pids
            self.log_and_print(f"GPU {gpu_id}: 记录占用前的进程: {current_pids}")
            
            # 获取显存信息
            used, total = self.get_gpu_memory_usage(gpu_id)
            if total is None:
                return False
            
            # 占用约50%的显存
            target_mb = int(total * 0.5)
            
            # 创建停止事件
            self.stop_events[gpu_id] = multiprocessing.Event()
            
            # 启动子进程
            process = multiprocessing.Process(
                target=gpu_occupier_process,
                args=(gpu_id, target_mb, self.stop_events[gpu_id], self.compute_interval)
            )
            process.start()
            
            # 等待子进程启动并获取其 PID
            time.sleep(3)  # 给一些时间让子进程启动并分配显存
            
            if process.is_alive():
                self.occupier_processes[gpu_id] = process
                self.child_pids[gpu_id] = process.pid
                self.models_loaded[gpu_id] = True
                
                # 更新已知进程列表（包含我们的子进程创建的所有 GPU 进程）
                # 等待一下让 nvidia-smi 能看到新进程
                time.sleep(1)
                new_pids = self.get_gpu_pids(gpu_id)
                # 记录所有当前进程为"已知"，这样之后的检测就能正确识别新进程
                # 但不要把这次占用添加的进程加入 known_pids_before_occupy
                # known_pids_before_occupy 保持不变，这样我们能在 has_new_processes 中排除自己
                
                self.log_and_print(f"GPU {gpu_id}: 子进程启动成功 (PID: {process.pid})")
                self.log_and_print(f"GPU {gpu_id}: 当前GPU进程: {new_pids}")
                return True
            else:
                self.log_and_print(f"GPU {gpu_id}: 子进程启动失败", 'error')
                return False
            
        except Exception as e:
            self.log_and_print(f"GPU {gpu_id}: 启动子进程失败: {e}", 'error')
            return False
    
    def release_model(self, gpu_id):
        """终止子进程，完全释放GPU显存"""
        if self.models_loaded[gpu_id]:
            self.log_and_print(f"GPU {gpu_id}: 终止子进程，释放资源...")
            
            if self.stop_events[gpu_id]:
                self.stop_events[gpu_id].set()
            
            process = self.occupier_processes.get(gpu_id)
            if process:
                try:
                    process.join(timeout=3)
                    if process.is_alive():
                        self.log_and_print(f"GPU {gpu_id}: 子进程未响应，强制终止...")
                        process.terminate()
                        process.join(timeout=2)
                        if process.is_alive():
                            process.kill()
                    
                    self.log_and_print(f"GPU {gpu_id}: 子进程已终止 (PID: {self.child_pids[gpu_id]})")
                except Exception as e:
                    self.log_and_print(f"GPU {gpu_id}: 终止子进程时出错: {e}", 'error')
            
            self.occupier_processes[gpu_id] = None
            self.stop_events[gpu_id] = None
            self.child_pids[gpu_id] = None
            self.models_loaded[gpu_id] = False
            self.known_pids_before_occupy[gpu_id] = set()
    
    def release_all_models(self):
        """释放所有GPU的显存"""
        for gpu_id in self.gpu_ids:
            if self.models_loaded[gpu_id]:
                self.release_model(gpu_id)
    
    def run(self):
        """主循环"""
        self.log_and_print("显存监控脚本启动...")
        self.log_and_print(f"配置: 空闲{self.idle_threshold/60:.0f}分钟后占用显存，每{self.check_interval}秒检查一次")
        self.log_and_print("-" * 60)
        
        try:
            while True:
                current_time = time.time()
                
                for gpu_id in self.gpu_ids:
                    # 检查子进程是否还活着
                    if self.models_loaded[gpu_id]:
                        process = self.occupier_processes.get(gpu_id)
                        if process and not process.is_alive():
                            self.log_and_print(f"GPU {gpu_id}: 检测到子进程意外退出，重置状态")
                            self.models_loaded[gpu_id] = False
                            self.occupier_processes[gpu_id] = None
                            self.child_pids[gpu_id] = None
                            self.known_pids_before_occupy[gpu_id] = set()
                    
                    is_idle = self.is_gpu_idle(gpu_id)
                    
                    if not self.models_loaded[gpu_id]:
                        if is_idle:
                            if self.idle_start_times[gpu_id] is None:
                                self.idle_start_times[gpu_id] = current_time
                                self.log_and_print(f"GPU {gpu_id}: 开始空闲...")
                            else:
                                idle_duration = current_time - self.idle_start_times[gpu_id]
                                remaining = self.idle_threshold - idle_duration
                                
                                if idle_duration >= self.idle_threshold:
                                    if self.load_dummy_model(gpu_id):
                                        self.idle_start_times[gpu_id] = None
                                else:
                                    self.log_and_print(f"GPU {gpu_id}: 空闲中，还需 {remaining/60:.1f} 分钟后占用显存")
                        else:
                            if self.idle_start_times[gpu_id] is not None:
                                self.log_and_print(f"GPU {gpu_id}: 检测到显存被占用，重置计时")
                            self.idle_start_times[gpu_id] = None
                    
                    else:
                        # 已经占用该GPU显存的状态
                        # 只有当有新进程加入时才释放
                        has_new, new_procs = self.has_new_processes(gpu_id)
                        if has_new:
                            self.log_and_print(f"GPU {gpu_id}: 有新进程需要使用GPU，释放资源让出...")
                            self.release_model(gpu_id)
                        else:
                            used, total = self.get_gpu_memory_usage(gpu_id)
                            self.log_and_print(f"GPU {gpu_id}: 显存占用中: {used}/{total} MB (子进程 PID: {self.child_pids[gpu_id]})")
                
                time.sleep(self.check_interval)
                
        except KeyboardInterrupt:
            self.log_and_print("\n接收到中断信号，清理资源...")
            self.release_all_models()
            self.log_and_print("程序退出")
            sys.exit(0)


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    
    monitor = VRAMMonitor(
        idle_threshold_minutes=1, 
        check_interval_seconds=60,
        gpu_ids=None,
        compute_interval_seconds=300,
        log_file='vram_monitor.log'
    )
    monitor.run()
