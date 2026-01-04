# CSTAT+ 数值验证脚本
# 用于验证 MXNet 版本和 PyTorch 版本的计算结果是否一致
# 作者: PyTorch 迁移版本

import numpy as np
import pandas as pd
import os


def compare_csv_files(mxnet_file, pytorch_file, tolerance=1e-4, verbose=True):
    """
    比较 MXNet 和 PyTorch 版本输出的 CSV 文件

    参数:
        mxnet_file: MXNet 版本输出的 CSV 文件路径
        pytorch_file: PyTorch 版本输出的 CSV 文件路径
        tolerance: 容忍的数值差异（默认 1e-4）
        verbose: 是否打印详细信息

    返回:
        (is_valid, max_diff, report) - (是否验证通过, 最大差异, 详细报告)
    """
    if not os.path.exists(mxnet_file):
        return (False, None, f"MXNet 文件不存在: {mxnet_file}")
    if not os.path.exists(pytorch_file):
        return (False, None, f"PyTorch 文件不存在: {pytorch_file}")

    # 读取 CSV 文件
    try:
        df_mxnet = pd.read_csv(mxnet_file, index_col=0)
        df_pytorch = pd.read_csv(pytorch_file, index_col=0)
    except Exception as e:
        return (False, None, f"读取 CSV 文件失败: {e}")

    # 检查形状是否一致
    if df_mxnet.shape != df_pytorch.shape:
        return (False, None,
                f"形状不一致: MXNet {df_mxnet.shape} vs PyTorch {df_pytorch.shape}")

    # 检查列名是否一致
    if not all(df_mxnet.columns == df_pytorch.columns):
        return (False, None, "列名不一致")

    # 检查索引是否一致
    if not all(df_mxnet.index == df_pytorch.index):
        return (False, None, "行名不一致")

    # 数值比较
    diff = np.abs(df_mxnet.values - df_pytorch.values)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    median_diff = np.median(diff)

    # 统计超出容差的单元格数量
   超出_容差_单元格数 = np.sum(diff > tolerance)
    总单元格数 = diff.size

    # 生成报告
    report = f"""
=== 验证报告 ===
文件对比:
  MXNet:   {mxnet_file}
  PyTorch: {pytorch_file}

形状: {df_mxnet.shape}

统计信息:
  最大差异:   {max_diff:.8f}
  平均差异:   {mean_diff:.8f}
  中位数差异: {median_diff:.8f}

容差检查 (tolerance={tolerance}):
  超出容差的单元格: {超出_容差_单元格数} / {总单元格数}
  通过率: {(1 - 超出_容差_单元格数/总单元格数)*100:.2f}%

验证结果: {'✓ 通过' if 超出_容差_单元格数 == 0 else '✗ 失败'}
"""

    if verbose:
        print(report)

    # 如果有超出容差的值，打印具体位置
    if 超出_容差_单元格数 > 0 and verbose:
        indices = np.where(diff > tolerance)
        print("\n超出容差的具体位置 (前10个):")
        count = 0
        for i, j in zip(indices[0], indices[1]):
            if count >= 10:
                break
            row_name = df_mxnet.index[i]
            col_name = df_mxnet.columns[j]
            mxnet_val = df_mxnet.values[i, j]
            pytorch_val = df_pytorch.values[i, j]
            diff_val = diff[i, j]
            print(f"  [{row_name}, {col_name}]: MXNet={mxnet_val:.6f}, PyTorch={pytorch_val:.6f}, 差异={diff_val:.6f}")
            count += 1

    is_valid = (超出_容差_单元格数 == 0)
    return (is_valid, max_diff, report)


def validate_omni_results(mxnet_prefix="", pytorch_prefix="", tolerance=1e-4):
    """
    验证 OMNI 版本的结果

    参数:
        mxnet_prefix: MXNet 版本输出文件前缀
        pytorch_prefix: PyTorch 版本输出文件前缀
        tolerance: 容忍的数值差异
    """
    print("=" * 60)
    print("验证 CSTAT+ OMNI 版本")
    print("=" * 60)

    # 验证 taoh 结果文件
    print("\n--- 验证 taoh_W 结果 ---")
    mxnet_taoh = mxnet_prefix + "results_taoh.csv"
    pytorch_taoh = pytorch_prefix + "results_taoh.csv"
    valid_taoh, max_diff_taoh, report_taoh = compare_csv_files(
        mxnet_taoh, pytorch_taoh, tolerance=tolerance
    )

    # 验证 CARD 结果文件
    print("\n--- 验证 CARD 直方图结果 ---")
    mxnet_card = mxnet_prefix + "results_CARD.csv"
    pytorch_card = pytorch_prefix + "results_CARD.csv"
    valid_card, max_diff_card, report_card = compare_csv_files(
        mxnet_card, pytorch_card, tolerance=tolerance
    )

    # 总体结果
    overall_valid = valid_taoh and valid_card

    print("\n" + "=" * 60)
    if overall_valid:
        print("✓ OMNI 版本验证通过！两个版本结果一致。")
    else:
        print("✗ OMNI 版本验证失败！两个版本存在差异。")
    print("=" * 60)

    return overall_valid


def validate_topo_results(mxnet_prefix="", pytorch_prefix="", tolerance=1e-4):
    """
    验证 TOPO 版本的结果

    参数:
        mxnet_prefix: MXNet 版本输出文件前缀
        pytorch_prefix: PyTorch 版本输出文件前缀
        tolerance: 容忍的数值差异
    """
    print("=" * 60)
    print("验证 CSTAT+ TOPO 版本")
    print("=" * 60)

    # 验证 taoh 结果文件
    print("\n--- 验证 taoh_W 结果 ---")
    mxnet_taoh = mxnet_prefix + "results_taoh.csv"
    pytorch_taoh = pytorch_prefix + "results_taoh.csv"
    valid_taoh, max_diff_taoh, report_taoh = compare_csv_files(
        mxnet_taoh, pytorch_taoh, tolerance=tolerance
    )

    # 验证 CARD 结果文件
    print("\n--- 验证 CARD 直方图结果 ---")
    mxnet_card = mxnet_prefix + "results_CARD.csv"
    pytorch_card = pytorch_prefix + "results_CARD.csv"
    valid_card, max_diff_card, report_card = compare_csv_files(
        mxnet_card, pytorch_card, tolerance=tolerance
    )

    # 总体结果
    overall_valid = valid_taoh and valid_card

    print("\n" + "=" * 60)
    if overall_valid:
        print("✓ TOPO 版本验证通过！两个版本结果一致。")
    else:
        print("✗ TOPO 版本验证失败！两个版本存在差异。")
    print("=" * 60)

    return overall_valid


def compare_computing_time(mxnet_time_file, pytorch_time_file):
    """
    比较两个版本的计算时间

    参数:
        mxnet_time_file: MXNet 版本的时间文件
        pytorch_time_file: PyTorch 版本的时间文件
    """
    print("\n--- 计算时间对比 ---")
    try:
        mxnet_time = np.loadtxt(mxnet_time_file)
        pytorch_time = np.loadtxt(pytorch_time_file)

        print(f"MXNet 版本耗时:   {mxnet_time:.2f} 秒")
        print(f"PyTorch 版本耗时: {pytorch_time:.2f} 秒")

        if pytorch_time < mxnet_time:
            speedup = mxnet_time / pytorch_time
            print(f"PyTorch 版本快 {speedup:.2f}x")
        else:
            slowdown = pytorch_time / mxnet_time
            print(f"PyTorch 版本慢 {slowdown:.2f}x")
    except Exception as e:
        print(f"读取时间文件失败: {e}")


if __name__ == '__main__':
    import sys

    # 使用示例
    print("""
CSTAT+ 数值验证脚本

使用方法:
1. 先运行 MXNet 版本生成结果文件
2. 再运行 PyTorch 版本生成结果文件
3. 运行此脚本进行对比

或者直接指定文件路径进行验证:
    python validate_results.py <version> <mxnet_prefix> <pytorch_prefix>

示例:
    python validate_results.py omni mxnet_ pytorch_
    python validate_results.py topo mxnet_ pytorch_
""")

    if len(sys.argv) >= 4:
        version = sys.argv[1].lower()
        mxnet_prefix = sys.argv[2]
        pytorch_prefix = sys.argv[3]

        tolerance = 1e-4
        if len(sys.argv) >= 5:
            tolerance = float(sys.argv[4])

        if version == "omni":
            validate_omni_results(mxnet_prefix, pytorch_prefix, tolerance)
        elif version == "topo":
            validate_topo_results(mxnet_prefix, pytorch_prefix, tolerance)
        else:
            print(f"未知版本: {version}，请使用 'omni' 或 'topo'")
    else:
        print("\n请提供正确的参数:")
        print("  python validate_results.py <omni|topo> <mxnet_prefix> <pytorch_prefix> [tolerance]")
        print("\n示例:")
        print("  python validate_results.py omni mxnet_ pytorch_")
        print("  python validate_results.py topo mxnet_ pytorch_ 1e-5")
