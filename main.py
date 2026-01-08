import torch
import time
import subprocess
import sys
import os
import logging
from datetime import datetime

class VRAMMonitor:
    def __init__(self, idle_threshold_minutes=30, check_interval_seconds=60, 
                 gpu_ids=None, compute_interval_seconds=300, log_file='vram_monitor.log'):
        """
        初始化显存监控器
        :param idle_threshold_minutes: 空闲多少分钟后开始占用显存
        :param check_interval_seconds: 检查间隔（秒）
        :param gpu_ids: 要监控的GPU ID列表，None表示监控所有GPU
        :param compute_interval_seconds: 每隔多少秒执行一次GPU计算以保持利用率
        :param log_file: 日志文件路径
        """
        self.idle_threshold = idle_threshold_minutes * 60  # 转换为秒
        self.check_interval = check_interval_seconds
        self.compute_interval = compute_interval_seconds
        self.gpu_ids = gpu_ids
        self.num_gpus = self.get_num_gpus()
        
        # 设置日志
        self.setup_logging(log_file)
        
        # 如果未指定GPU ID，则监控所有GPU
        if self.gpu_ids is None:
            self.gpu_ids = list(range(self.num_gpus))
        
        # 为每个GPU维护独立的状态
        self.idle_start_times = {gpu_id: None for gpu_id in self.gpu_ids}
        self.models_loaded = {gpu_id: False for gpu_id in self.gpu_ids}
        self.dummy_tensors = {gpu_id: None for gpu_id in self.gpu_ids}
        self.last_compute_times = {gpu_id: None for gpu_id in self.gpu_ids}
        
        self.log_and_print(f"检测到 {self.num_gpus} 张GPU")
        self.log_and_print(f"将监控以下GPU: {self.gpu_ids}")
        self.log_and_print(f"每 {compute_interval_seconds} 秒执行一次GPU计算以保持利用率")
        self.log_and_print(f"日志保存到: {log_file}")
    
    def setup_logging(self, log_file):
        """配置日志系统"""
        # 创建logger
        self.logger = logging.getLogger('VRAMMonitor')
        self.logger.setLevel(logging.INFO)
        
        # 清除已有的handlers
        self.logger.handlers = []
        
        # 文件handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # 控制台handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        # 设置格式
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s',
                                     datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def log_and_print(self, message, level='info'):
        """同时输出到日志和控制台"""
        if level == 'info':
            self.logger.info(message)
        elif level == 'warning':
            self.logger.warning(message)
        elif level == 'error':
            self.logger.error(message)
        
    def get_num_gpus(self):
        """获取GPU数量"""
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
        """
        获取指定GPU上运行的进程信息
        返回: 进程列表，每个进程包含 (pid, process_name, used_memory)
        """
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
            # 没有计算进程时会返回非零退出码
            return []
        except Exception as e:
            self.log_and_print(f"获取GPU {gpu_id} 进程信息失败: {e}", 'error')
            return []
    
    
    def perform_dummy_computation(self, gpu_id):
        """
        在指定GPU上执行一些计算操作以保持GPU利用率
        执行矩阵乘法等操作
        """
        try:
            if not self.models_loaded[gpu_id] or self.dummy_tensors[gpu_id] is None:
                return
            
            with torch.cuda.device(gpu_id):
                # 创建两个较小的张量进行计算
                size = 2048  # 矩阵大小
                a = torch.randn(size, size, device=f'cuda:{gpu_id}')
                b = torch.randn(size, size, device=f'cuda:{gpu_id}')
                
                # 执行矩阵乘法
                c = torch.matmul(a, b)
                
                # 确保计算完成
                torch.cuda.synchronize(gpu_id)
                
                # 清理临时张量
                del a, b, c
                
            self.last_compute_times[gpu_id] = time.time()
            self.log_and_print(f"GPU {gpu_id}: 执行计算以保持利用率")
            
        except Exception as e:
            self.log_and_print(f"GPU {gpu_id}: 执行计算失败: {e}", 'error')
    
    def has_other_processes(self, gpu_id):
        """
        判断GPU上是否有其他进程（排除自己的进程）
        """
        processes = self.get_gpu_processes(gpu_id)
        current_pid = os.getpid()
        
        # 过滤掉自己的进程
        other_processes = [p for p in processes if p[0] != current_pid]
        
        if other_processes:
            self.log_and_print(f"GPU {gpu_id}: 检测到其他进程:")
            for pid, name, mem in other_processes:
                self.log_and_print(f"  - PID: {pid}, 进程: {name}, 显存: {mem} MB")
            return True
        
        return False
    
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
                # 获取指定GPU的信息
                if gpu_id < len(lines):
                    used, total = map(int, lines[gpu_id].split(','))
                    return used, total
                else:
                    return None, None
            else:
                # 返回所有GPU的信息
                gpu_info = []
                for line in lines:
                    used, total = map(int, line.split(','))
                    gpu_info.append((used, total))
                return gpu_info
        except Exception as e:
            self.log_and_print(f"获取GPU信息失败: {e}", 'error')
            return None
    
    
    
    def is_gpu_idle(self, gpu_id, threshold_mb=100):
        """
        判断指定GPU是否空闲
        现在主要基于是否有其他计算进程来判断
        """
        # 首先检查是否有其他进程在运行
        if self.has_other_processes(gpu_id):
            return False
        
        # 如果没有其他进程，再检查显存占用（作为备用检查）
        used, total = self.get_gpu_memory_usage(gpu_id)
        if used is None:
            return False
        
        # 如果已经加载了模型，需要排除自己占用的显存
        if self.models_loaded[gpu_id]:
            try:
                with torch.cuda.device(gpu_id):
                    self_usage = torch.cuda.memory_allocated() / (1024 ** 2)
                actual_used = used - self_usage
                return actual_used < threshold_mb
            except:
                return used < threshold_mb
        
        return used < threshold_mb
    
    
    def load_dummy_model(self, gpu_id):
        """在指定GPU上加载一个占用显存的张量"""
        try:
            if not torch.cuda.is_available():
                self.log_and_print("CUDA不可用", 'error')
                return False
            
            if gpu_id >= torch.cuda.device_count():
                self.log_and_print(f"GPU {gpu_id} 不存在", 'error')
                return False
            
            self.log_and_print(f"GPU {gpu_id}: 开始占用显存...")
            
            # 获取可用显存
            used, total = self.get_gpu_memory_usage(gpu_id)
            if total is None:
                return False
            
            # 占用约50%的显存（预留一些空间）
            target_mb = int(total * 0.5)
            target_bytes = target_mb * 1024 * 1024
            
            # 创建大张量占用显存
            tensor_size = target_bytes // 4  # float32占4字节
            with torch.cuda.device(gpu_id):
                self.dummy_tensors[gpu_id] = torch.randn(tensor_size, dtype=torch.float32, device=f'cuda:{gpu_id}')
            
            self.models_loaded[gpu_id] = True
            self.last_compute_times[gpu_id] = time.time()  # 记录加载时间
            with torch.cuda.device(gpu_id):
                actual_used = torch.cuda.memory_allocated() / (1024 ** 2)
            self.log_and_print(f"GPU {gpu_id}: 显存占用成功，已占用约 {actual_used:.0f} MB")
            return True
            
        except Exception as e:
            self.log_and_print(f"GPU {gpu_id}: 加载模型失败: {e}", 'error')
            return False
    
    
    def release_model(self, gpu_id):
        """释放指定GPU的显存"""
        if self.models_loaded[gpu_id]:
            self.log_and_print(f"GPU {gpu_id}: 检测到其他程序占用显存，释放资源...")
            self.dummy_tensors[gpu_id] = None
            if torch.cuda.is_available():
                with torch.cuda.device(gpu_id):
                    torch.cuda.empty_cache()
            self.models_loaded[gpu_id] = False
    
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
                any_gpu_occupied = False
                
                for gpu_id in self.gpu_ids:
                    is_idle = self.is_gpu_idle(gpu_id)
                    
                    # 如果GPU已被占用，检查是否需要执行计算
                    if self.models_loaded[gpu_id]:
                        # 检查距离上次计算的时间
                        time_since_last_compute = current_time - self.last_compute_times[gpu_id]
                        
                        if time_since_last_compute >= self.compute_interval:
                            # 执行计算以保持GPU利用率
                            self.perform_dummy_computation(gpu_id)
                    
                    if not self.models_loaded[gpu_id]:
                        # 还未占用该GPU显存的状态
                        if is_idle:
                            if self.idle_start_times[gpu_id] is None:
                                self.idle_start_times[gpu_id] = current_time
                                self.log_and_print(f"GPU {gpu_id}: 开始空闲...")
                            else:
                                idle_duration = current_time - self.idle_start_times[gpu_id]
                                remaining = self.idle_threshold - idle_duration
                                
                                if idle_duration >= self.idle_threshold:
                                    # 空闲时间达到阈值，开始占用
                                    if self.load_dummy_model(gpu_id):
                                        self.idle_start_times[gpu_id] = None
                                        any_gpu_occupied = True
                                else:
                                    # 显示倒计时
                                    self.log_and_print(f"GPU {gpu_id}: 空闲中，还需 {remaining/60:.1f} 分钟后占用显存")
                        else:
                            # GPU被占用，重置计时
                            if self.idle_start_times[gpu_id] is not None:
                                self.log_and_print(f"GPU {gpu_id}: 检测到显存被占用，重置计时")
                            self.idle_start_times[gpu_id] = None
                    
                    else:
                        # 已经占用该GPU显存的状态
                        any_gpu_occupied = True
                        if not is_idle:
                            # 检测到其他程序占用显存，释放该GPU
                            self.release_model(gpu_id)
                        else:
                            used, total = self.get_gpu_memory_usage(gpu_id)
                            self.log_and_print(f"GPU {gpu_id}: 显存占用中: {used}/{total} MB")
                
                time.sleep(self.check_interval)
                
        except KeyboardInterrupt:
            self.log_and_print("\n接收到中断信号，清理资源...")
            self.release_all_models()
            self.log_and_print("程序退出")
            sys.exit(0)

if __name__ == "__main__":
    # 可以修改这些参数
    # idle_threshold_minutes: 空闲多少分钟后开始占用
    # check_interval_seconds: 多少秒检查一次
    # gpu_ids: 要监控的GPU列表，None表示监控所有GPU
    #          例如: gpu_ids=[0, 1] 只监控GPU 0和1
    #          例如: gpu_ids=None 监控所有GPU
    # compute_interval_seconds: 每隔多少秒执行一次GPU计算以保持利用率
    # log_file: 日志文件路径
    monitor = VRAMMonitor(
        idle_threshold_minutes=1, 
        check_interval_seconds=60,
        gpu_ids=None,  # 监控所有GPU，也可以指定如 [0, 1, 2]
        compute_interval_seconds=300,  # 每5分钟执行一次计算
        log_file='vram_monitor.log'  # 日志文件路径
    )
    monitor.run()
