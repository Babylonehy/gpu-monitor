#!/usr/bin/env python3
"""
GPU Monitor 功能测试脚本
测试 VRAMMonitor 类的各项功能是否正常
"""

import sys
import os
import traceback
from loguru import logger

# 配置 loguru
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{file}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    colorize=True
)


def test_import():
    """测试模块导入"""
    logger.info("测试模块导入...")
    try:
        from main import VRAMMonitor
        logger.success("✓ VRAMMonitor 导入成功")
        return True
    except Exception as e:
        logger.error(f"✗ 模块导入失败")
        traceback.print_exc()
        raise


def test_gpu_detection():
    """测试 GPU 检测"""
    logger.info("测试 GPU 检测...")
    try:
        import torch
        
        # 检查 CUDA 是否可用
        if not torch.cuda.is_available():
            logger.warning("⚠ CUDA 不可用，跳过 GPU 相关测试")
            return False
        
        gpu_count = torch.cuda.device_count()
        logger.success(f"✓ 检测到 {gpu_count} 张 GPU")
        
        for i in range(gpu_count):
            name = torch.cuda.get_device_name(i)
            logger.info(f"  GPU {i}: {name}")
        
        return True
    except Exception as e:
        logger.error(f"✗ GPU 检测失败")
        traceback.print_exc()
        raise


def test_vram_monitor_init():
    """测试 VRAMMonitor 类初始化"""
    logger.info("测试 VRAMMonitor 初始化...")
    try:
        from main import VRAMMonitor
        
        # 使用临时日志文件
        test_log_file = '/tmp/test_vram_monitor.log'
        
        monitor = VRAMMonitor(
            idle_threshold_minutes=1,
            check_interval_seconds=60,
            gpu_ids=None,
            compute_interval_seconds=300,
            log_file=test_log_file
        )
        
        # 验证属性
        assert monitor.idle_threshold == 60, f"idle_threshold 应该是 60 秒，实际是 {monitor.idle_threshold}"
        assert monitor.check_interval == 60, f"check_interval 应该是 60 秒，实际是 {monitor.check_interval}"
        assert monitor.compute_interval == 300, f"compute_interval 应该是 300 秒，实际是 {monitor.compute_interval}"
        
        logger.success(f"✓ VRAMMonitor 初始化成功")
        logger.info(f"  检测到 {monitor.num_gpus} 张 GPU")
        logger.info(f"  监控 GPU IDs: {monitor.gpu_ids}")
        
        # 清理测试日志文件
        if os.path.exists(test_log_file):
            os.remove(test_log_file)
        
        return monitor
    except Exception as e:
        logger.error(f"✗ VRAMMonitor 初始化失败")
        traceback.print_exc()
        raise


def test_get_num_gpus():
    """测试获取 GPU 数量"""
    logger.info("测试获取 GPU 数量 (nvidia-smi)...")
    try:
        from main import VRAMMonitor
        
        monitor = VRAMMonitor(log_file='/tmp/test_vram_monitor.log')
        num_gpus = monitor.get_num_gpus()
        
        if num_gpus > 0:
            logger.success(f"✓ 获取 GPU 数量成功: {num_gpus}")
        else:
            logger.warning(f"⚠ 未检测到 GPU (返回值: {num_gpus})")
        
        return num_gpus
    except Exception as e:
        logger.error(f"✗ 获取 GPU 数量失败")
        traceback.print_exc()
        raise


def test_get_gpu_memory_usage():
    """测试获取 GPU 显存使用情况"""
    logger.info("测试获取 GPU 显存使用情况...")
    try:
        from main import VRAMMonitor
        
        monitor = VRAMMonitor(log_file='/tmp/test_vram_monitor.log')
        
        # 测试获取所有 GPU 的显存
        all_gpu_info = monitor.get_gpu_memory_usage()
        
        if all_gpu_info is None:
            logger.warning("⚠ 无法获取 GPU 显存信息")
            return False
        
        logger.success(f"✓ 获取全部 GPU 显存信息成功")
        for i, (used, total) in enumerate(all_gpu_info):
            usage_percent = (used / total) * 100 if total > 0 else 0
            logger.info(f"  GPU {i}: {used}/{total} MB ({usage_percent:.1f}%)")
        
        # 测试获取单个 GPU 的显存
        if monitor.num_gpus > 0:
            used, total = monitor.get_gpu_memory_usage(0)
            logger.success(f"✓ 获取 GPU 0 显存信息成功: {used}/{total} MB")
        
        return True
    except Exception as e:
        logger.error(f"✗ 获取 GPU 显存信息失败")
        traceback.print_exc()
        raise


def test_get_gpu_processes():
    """测试获取 GPU 进程信息"""
    logger.info("测试获取 GPU 进程信息...")
    try:
        from main import VRAMMonitor
        
        monitor = VRAMMonitor(log_file='/tmp/test_vram_monitor.log')
        
        if monitor.num_gpus == 0:
            logger.warning("⚠ 没有 GPU，跳过进程检测测试")
            return False
        
        for gpu_id in monitor.gpu_ids:
            processes = monitor.get_gpu_processes(gpu_id)
            logger.success(f"✓ 获取 GPU {gpu_id} 进程信息成功")
            if processes:
                for pid, name, mem in processes:
                    logger.info(f"  PID: {pid}, 进程: {name}, 显存: {mem} MB")
            else:
                logger.info(f"  GPU {gpu_id} 上没有计算进程")
        
        return True
    except Exception as e:
        logger.error(f"✗ 获取 GPU 进程信息失败")
        traceback.print_exc()
        raise


def test_has_other_processes():
    """测试检查是否有其他进程"""
    logger.info("测试 has_other_processes 方法...")
    try:
        from main import VRAMMonitor
        
        monitor = VRAMMonitor(log_file='/tmp/test_vram_monitor.log')
        
        if monitor.num_gpus == 0:
            logger.warning("⚠ 没有 GPU，跳过测试")
            return False
        
        # 检查方法是否存在
        if not hasattr(monitor, 'has_other_processes'):
            logger.error("✗ VRAMMonitor 缺少 has_other_processes 方法！")
            logger.error("  这可能是代码中的 bug：has_other_processes 方法可能被错误地定义在了其他方法内部")
            raise AttributeError("VRAMMonitor 缺少 has_other_processes 方法")
        
        for gpu_id in monitor.gpu_ids:
            has_others = monitor.has_other_processes(gpu_id)
            logger.success(f"✓ GPU {gpu_id}: has_other_processes = {has_others}")
        
        return True
    except AttributeError as e:
        logger.error(f"✗ has_other_processes 方法检测失败")
        traceback.print_exc()
        raise
    except Exception as e:
        logger.error(f"✗ 测试失败")
        traceback.print_exc()
        raise


def test_is_gpu_idle():
    """测试 GPU 空闲检测"""
    logger.info("测试 GPU 空闲检测...")
    try:
        from main import VRAMMonitor
        
        monitor = VRAMMonitor(log_file='/tmp/test_vram_monitor.log')
        
        if monitor.num_gpus == 0:
            logger.warning("⚠ 没有 GPU，跳过测试")
            return False
        
        for gpu_id in monitor.gpu_ids:
            is_idle = monitor.is_gpu_idle(gpu_id)
            status = "空闲" if is_idle else "忙碌"
            logger.success(f"✓ GPU {gpu_id}: {status}")
        
        return True
    except Exception as e:
        logger.error(f"✗ GPU 空闲检测失败")
        traceback.print_exc()
        raise


def test_load_and_release_model():
    """测试加载和释放显存"""
    logger.info("测试加载和释放显存...")
    try:
        import torch
        from main import VRAMMonitor
        
        if not torch.cuda.is_available():
            logger.warning("⚠ CUDA 不可用，跳过测试")
            return False
        
        monitor = VRAMMonitor(log_file='/tmp/test_vram_monitor.log')
        
        if monitor.num_gpus == 0:
            logger.warning("⚠ 没有 GPU，跳过测试")
            return False
        
        gpu_id = monitor.gpu_ids[0]
        
        # 测试加载模型
        logger.info(f"  在 GPU {gpu_id} 上加载测试张量...")
        success = monitor.load_dummy_model(gpu_id)
        
        if success:
            logger.success(f"✓ 成功在 GPU {gpu_id} 上加载张量")
            
            # 验证张量确实被创建了
            assert monitor.models_loaded[gpu_id] == True, "models_loaded 状态应该为 True"
            assert monitor.dummy_tensors[gpu_id] is not None, "dummy_tensor 不应该为 None"
            
            with torch.cuda.device(gpu_id):
                allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            logger.info(f"  GPU {gpu_id} 已分配显存: {allocated:.0f} MB")
            
            # 测试释放模型
            logger.info(f"  释放 GPU {gpu_id} 上的张量...")
            monitor.release_model(gpu_id)
            
            assert monitor.models_loaded[gpu_id] == False, "models_loaded 状态应该为 False"
            assert monitor.dummy_tensors[gpu_id] is None, "dummy_tensor 应该为 None"
            
            logger.success(f"✓ 成功释放 GPU {gpu_id} 上的张量")
        else:
            logger.warning(f"⚠ 无法在 GPU {gpu_id} 上加载张量")
        
        return success
    except Exception as e:
        logger.error(f"✗ 加载/释放显存测试失败")
        traceback.print_exc()
        raise


def test_perform_dummy_computation():
    """测试执行 GPU 计算"""
    logger.info("测试执行 GPU 计算...")
    try:
        import torch
        from main import VRAMMonitor
        
        if not torch.cuda.is_available():
            logger.warning("⚠ CUDA 不可用，跳过测试")
            return False
        
        monitor = VRAMMonitor(log_file='/tmp/test_vram_monitor.log')
        
        if monitor.num_gpus == 0:
            logger.warning("⚠ 没有 GPU，跳过测试")
            return False
        
        gpu_id = monitor.gpu_ids[0]
        
        # 首先加载模型（perform_dummy_computation 需要模型已加载）
        success = monitor.load_dummy_model(gpu_id)
        if not success:
            logger.warning(f"⚠ 无法加载模型，跳过计算测试")
            return False
        
        # 测试计算
        logger.info(f"  在 GPU {gpu_id} 上执行计算...")
        monitor.perform_dummy_computation(gpu_id)
        
        # 验证 last_compute_times 已更新
        assert monitor.last_compute_times[gpu_id] is not None, "last_compute_times 应该已更新"
        logger.success(f"✓ GPU 计算执行成功")
        
        # 清理
        monitor.release_model(gpu_id)
        
        return True
    except Exception as e:
        logger.error(f"✗ GPU 计算测试失败")
        traceback.print_exc()
        raise


def run_all_tests():
    """运行所有测试"""
    logger.info("=" * 60)
    logger.info("GPU Monitor 功能测试")
    logger.info("=" * 60)
    
    tests = [
        ("模块导入", test_import),
        ("GPU 检测", test_gpu_detection),
        ("VRAMMonitor 初始化", test_vram_monitor_init),
        ("获取 GPU 数量", test_get_num_gpus),
        ("获取 GPU 显存使用情况", test_get_gpu_memory_usage),
        ("获取 GPU 进程信息", test_get_gpu_processes),
        ("has_other_processes 方法", test_has_other_processes),
        ("GPU 空闲检测", test_is_gpu_idle),
        ("加载和释放显存", test_load_and_release_model),
        ("执行 GPU 计算", test_perform_dummy_computation),
    ]
    
    passed = 0
    failed = 0
    skipped = 0
    
    for name, test_func in tests:
        logger.info("-" * 60)
        try:
            result = test_func()
            if result is False:
                skipped += 1
            else:
                passed += 1
        except Exception as e:
            failed += 1
            logger.error(f"测试失败: {name}")
    
    logger.info("=" * 60)
    logger.info("测试结果汇总")
    logger.info("=" * 60)
    logger.info(f"通过: {passed}")
    logger.info(f"失败: {failed}")
    logger.info(f"跳过: {skipped}")
    
    if failed > 0:
        logger.error("⚠ 存在失败的测试！")
        sys.exit(1)
    else:
        logger.success("✓ 所有测试通过！")
        sys.exit(0)


if __name__ == "__main__":
    run_all_tests()
