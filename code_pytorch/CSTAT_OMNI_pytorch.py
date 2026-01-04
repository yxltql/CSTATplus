# CSTAT+ PyTorch版本 - GPU加速的高分辨率2D/3D水文连通性空间模式分析算法
# 原作者: Feng Yu, Jonathan M. Harbor
# Department of Earth, Atmospheric and Planetary Sciences, Purdue University
# Email: yu172@purdue.edu; Alternative: fyu18@outlook.com
#
# PyTorch 版本作者: Jacob
# PyTorch 迁移和 GUI 开发: 2024-2025
# 从 MXNet 迁移至 PyTorch，新增 PyQt6 GUI 界面，支持 rasterio/gdal 双后端
#
# 这是全方向版本: CSTAT+/OMNI

import os
# 尝试导入 rasterio，如果失败则使用 gdal
try:
    import rasterio
    from rasterio.transform import Affine
    USE_RASTERIO = True
except ImportError:
    from osgeo import gdal
    USE_RASTERIO = False

import numpy as np
import copy as cp
from numpy import genfromtxt as gft
from scipy.ndimage.measurements import label
from itertools import combinations_with_replacement, product
import torch
import torch.nn.functional as F
from timeit import default_timer as timer
import pandas as pd

# 检查 CUDA 是否可用
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    print("警告: CUDA 不可用，使用 CPU 计算（速度较慢）")

# 二值化模式
def prep(expe0, threshold, NoData):
    # 提供高/低阈值，通常是浅层片流的深度
    expe1 = cp.deepcopy(expe0)
    expe2 = cp.deepcopy(expe0)
    expe1[(expe1 >= threshold)] = 1
    expe1[(expe1 < threshold)] = 0
    expe2[(expe2 == NoData)] = -1
    expe2[(expe2 > 0)] = 0
    connection_structure = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    expela, num_features = label(expe1, structure=connection_structure)
    expe3 = expe2 + expela
    return (expe3)


def itercontrol(regions, k, bins, dibins, dibins4, binnum):
    # 初始化空数组用于存储方向、距离和每个距离范围内的计数对
    co0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    codi0 = torch.zeros((4, binnum - 1), device=device, dtype=torch.float32)
    count0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    count4 = torch.zeros((4, binnum - 1), device=device, dtype=torch.float32)
    co4 = torch.zeros((4, binnum - 1), device=device, dtype=torch.float32)
    bins_tensor = torch.tensor(bins, device=device, dtype=torch.float32)
    dibins_tensor = torch.tensor(dibins, device=device, dtype=torch.float32)
    dibins4_tensor = torch.tensor(dibins4, device=device, dtype=torch.float32)

    if k == 2:
        # 创建输入数组分段索引以满足内存要求
        imax = list(range(int(regions.shape[0] / broadcdp) + (regions.shape[0] % broadcdp != 0)))

        # 带重复索引的组合
        iterator = list(combinations_with_replacement(imax, 2))
        for i in iterator:
            if i[0] == i[1]:
                vout = distanceAA2(regions, i, binnum, dibins_tensor, dibins4_tensor)
                co0 += vout[0]
                codi0 += vout[1]
                count0 += vout[2]
                co4 += vout[3]
                count4 += vout[4]
            else:
                vout = distanceAA1(regions, i, binnum, dibins_tensor, dibins4_tensor)
                co0 += vout[0]
                codi0 += vout[1]
                count0 += vout[2]
                co4 += vout[3]
                count4 += vout[4]
        return (co0.cpu().numpy(), codi0.cpu().numpy(), count0.cpu().numpy(),
                co4.cpu().numpy(), count4.cpu().numpy())
    elif k == 1:
        # 创建输入数组分段索引以满足内存要求
        imax = list(range(int(regions.shape[0] / broadcdp) + (regions.shape[0] % broadcdp != 0)))

        # 带重复索引的组合
        iterator = list(combinations_with_replacement(imax, 2))
        for i in iterator:
            if i[0] == i[1]:
                count0 += distance2(regions, i, binnum, bins_tensor)
            else:
                count0 += distance1(regions, i, binnum, bins_tensor)
        return (count0.cpu().numpy())
    else:
        # 解包元组
        regions_high, regions_low = regions
        # 创建输入数组分段索引以满足内存要求
        imax_high = list(range(int(regions_high.shape[0] / broadcdp) + (regions_high.shape[0] % broadcdp != 0)))
        imax_low = list(range(int(regions_low.shape[0] / broadcdp) + (regions_low.shape[0] % broadcdp != 0)))
        # 带重复索引的组合
        iterator = list(product(imax_high, imax_low))
        for i in iterator:
            count0 += distance11(regions_high, regions_low, i, binnum, bins_tensor)
        return (count0.cpu().numpy())


def distanceAA1(regions, i, binnum, dibins, dibins4):
    # 初始化空数组用于存储方向、距离和每个距离范围内的计数对
    co0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    codi0 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)
    count0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    count4 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)
    co4 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)

    # 按块计算索引坐标和方向
    a = regions[i[0] * broadcdp:min((i[0] + 1) * broadcdp, regions.shape[0]), :]
    b = regions[i[1] * broadcdp:min((i[1] + 1) * broadcdp, regions.shape[0]), :]
    a1 = torch.from_numpy(a).to(device)
    b1 = torch.from_numpy(b).to(device)
    a1_b1 = (a1.unsqueeze(1) - b1).reshape((-1, 2))
    x1_x2 = a1_b1[:, 0]
    y1_y2 = a1_b1[:, 1]
    labels = torch.zeros(x1_x2.shape[0], device=device, dtype=torch.float32)
    sdi0 = (torch.degrees(torch.arctan((y1_y2) / (x1_x2))) + 90).reshape((-1,))
    ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
    # 将 0 改为 180 以便在应用布尔掩码求和时不丢失值
    sdi0 = torch.where(sdi0 == 0, labels + 180, sdi0)
    # 存储每个范围 bin 内的距离总和 co0 和方向直方图
    for p in range(0, binnum - 1):
        booleanmask = ((ldis >= bins_tensor[p]) == (ldis < bins_tensor[p + 1]))
        count0[p] += torch.nansum(booleanmask.to(torch.float32))
        co0[p] += torch.nansum(ldis * booleanmask.to(torch.float32))
        # 排除不在距离范围内的值
        sdi1 = torch.where(booleanmask == 0, labels - 1, sdi0)
        for q in range(0, 5):
            booleanmaskdi = ((sdi1 >= dibins[q]) == (sdi1 < dibins[q + 1]))
            codi0[q, p] += torch.nansum(booleanmaskdi.to(torch.float32))

    for k in range(0, 5):
        booleanmaskdi = ((sdi0 >= dibins4[k]) == (sdi0 < dibins4[k + 1]))
        ldis0 = ldis * booleanmaskdi.to(torch.float32)
        for l in range(0, binnum - 1):
            booleanmask = ((ldis0 >= bins_tensor[l]) == (ldis0 < bins_tensor[l + 1]))
            count4[k, l] += torch.nansum(booleanmask.to(torch.float32))
            co4[k, l] += torch.nansum(ldis0 * booleanmask.to(torch.float32))

    codi0[0, :] += codi0[4, :]
    codi0 = codi0[0:4, :]
    count4[0, :] += count4[4, :]
    count4 = count4[0:4, :]
    co4[0, :] += co4[4, :]
    co4 = co4[0:4, :]
    return (co0, codi0, count0, co4, count4)


def distanceAA2(regions, i, binnum, dibins, dibins4):
    # 初始化空数组用于存储方向、距离和每个距离范围内的计数对
    co0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    codi0 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)
    count0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    count4 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)
    co4 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)
    seed = torch.zeros((1, 2), device=device, dtype=torch.float32)
    # 按块计算索引坐标和方向
    a = regions[i[0] * broadcdp:min((i[0] + 1) * broadcdp, regions.shape[0]), :]
    b = regions[i[1] * broadcdp:min((i[1] + 1) * broadcdp, regions.shape[0]), :]
    a1 = torch.from_numpy(a).to(device)
    b1 = torch.from_numpy(b).to(device)

    for ii in range(a1.shape[0] - 1):
        a1_b1 = (a1[ii].reshape((1, 2)).unsqueeze(1) - b1[ii + 1:, :]).reshape((a1[ii + 1:, :].shape[0], 2))
        seed = torch.cat([seed, a1_b1], dim=0)
    if seed.shape[0] > 1:
        x1_x2 = seed[1:, 0]
        y1_y2 = seed[1:, 1]
        labels = torch.zeros(x1_x2.shape[0], device=device, dtype=torch.float32)
        sdi0 = (torch.degrees(torch.arctan((y1_y2) / (x1_x2))) + 90).reshape((-1,))
        ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))

        # 将 0 改为 180 以便在应用布尔掩码求和时不丢失值
        sdi0 = torch.where(sdi0 == 0, labels + 180, sdi0)

        # 存储每个范围 bin 内的距离总和 co0 和方向直方图
        for p in range(0, binnum - 1):
            booleanmask = ((ldis >= bins_tensor[p]) == (ldis < bins_tensor[p + 1]))
            count0[p] += torch.nansum(booleanmask.to(torch.float32))
            co0[p] += torch.nansum(ldis * booleanmask.to(torch.float32))

            # 排除不在距离范围内的值
            sdi1 = torch.where(booleanmask == 0, labels - 1, sdi0)
            for q in range(0, 5):
                booleanmaskdi = ((sdi1 >= dibins[q]) == (sdi1 < dibins[q + 1]))
                codi0[q, p] += torch.nansum(booleanmaskdi.to(torch.float32))

        for k in range(0, 5):
            booleanmaskdi = ((sdi0 >= dibins4[k]) == (sdi0 < dibins4[k + 1]))
            ldis0 = ldis * booleanmaskdi.to(torch.float32)
            for l in range(0, binnum - 1):
                booleanmask = ((ldis0 >= bins_tensor[l]) == (ldis0 < bins_tensor[l + 1]))
                count4[k, l] += torch.nansum(booleanmask.to(torch.float32))
                co4[k, l] += torch.nansum(ldis0 * booleanmask.to(torch.float32))

    codi0[0, :] += codi0[4, :]
    codi0 = codi0[0:4, :]
    count4[0, :] += count4[4, :]
    count4 = count4[0:4, :]
    co4[0, :] += co4[4, :]
    co4 = co4[0:4, :]
    return (co0, codi0, count0, co4, count4)


# 全排列距离计算
def distance1(regions, i, binnum, bins):
    # 初始化空数组用于存储每个距离范围内的计数对
    count0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)

    # 按块计算索引坐标和方向
    a = regions[i[0] * broadcdp:min((i[0] + 1) * broadcdp, regions.shape[0]), :]
    b = regions[i[1] * broadcdp:min((i[1] + 1) * broadcdp, regions.shape[0]), :]
    a1 = torch.from_numpy(a).to(device)
    b1 = torch.from_numpy(b).to(device)
    a1_b1 = (a1.unsqueeze(1) - b1).reshape((-1, 2))
    x1_x2 = a1_b1[:, 0]
    y1_y2 = a1_b1[:, 1]
    ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
    for p in range(0, binnum - 1):
        booleanmask = ((ldis >= bins[p]) == (ldis < bins[p + 1]))
        count0[p] += torch.nansum(booleanmask.to(torch.float32))
    return (count0)


# 不同区域间的全排列距离计算: 高和低
def distance11(regions_high, regions_low, i, binnum, bins):
    # 初始化空数组用于存储每个距离范围内的计数对
    count0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    # 按块计算索引坐标和方向
    a = regions_high[i[0] * broadcdp:min((i[0] + 1) * broadcdp, regions_high.shape[0]), :]
    b = regions_low[i[1] * broadcdp:min((i[1] + 1) * broadcdp, regions_low.shape[0]), :]
    a1 = torch.from_numpy(a).to(device)
    b1 = torch.from_numpy(b).to(device)
    a1_b1 = (a1.unsqueeze(1) - b1).reshape((-1, 2))
    x1_x2 = a1_b1[:, 0]
    y1_y2 = a1_b1[:, 1]
    ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
    for p in range(0, binnum - 1):
        booleanmask = ((ldis >= bins[p]) == (ldis < bins[p + 1]))
        count0[p] += torch.nansum(booleanmask.to(torch.float32))
    return (count0)


# 全组合距离计算
def distance2(regions, i, binnum, bins):
    # 初始化空数组用于存储每个距离范围内的计数对
    count0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    seed = torch.zeros((1, 2), device=device, dtype=torch.float32)
    # 按块计算索引坐标和方向
    a = regions[i[0] * broadcdp:min((i[0] + 1) * broadcdp, regions.shape[0]), :]
    b = regions[i[1] * broadcdp:min((i[1] + 1) * broadcdp, regions.shape[0]), :]
    a1 = torch.from_numpy(a).to(device)
    b1 = torch.from_numpy(b).to(device)
    for ii in range(a1.shape[0] - 1):
        a1_b1 = (a1[ii].reshape((1, 2)).unsqueeze(1) - b1[ii + 1:, :]).reshape((a1[ii + 1:, :].shape[0], 2))
        seed = torch.cat([seed, a1_b1], dim=0)
    if seed.shape[0] > 1:
        x1_x2 = seed[1:, 0]
        y1_y2 = seed[1:, 1]
        ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
        for p in range(0, binnum - 1):
            booleanmask = ((ldis >= bins[p]) == (ldis < bins[p + 1]))
            count0[p] += torch.nansum(booleanmask.to(torch.float32))
    return (count0)


def omni(taoh_W, mean_d, cardh_his, taoh_W4, mean_d4, binnum):
    # 计算 OMNI
    OMNIW = np.zeros(binnum, dtype="float32")
    OMNIW4 = np.zeros((4, binnum), dtype="float32")

    # 将 NaN 转换为零以避免问题
    taoh_W1 = np.nan_to_num(taoh_W)
    mean_d1 = np.nan_to_num(mean_d)
    taoh_W41 = np.nan_to_num(taoh_W4)
    mean_d41 = np.nan_to_num(mean_d4)

    for j in range(binnum - 1):
        if taoh_W1[j + 1] != 0:
            OMNIW[0] += (taoh_W1[j] + taoh_W1[j + 1]) * (mean_d1[j + 1] - mean_d1[j]) * 0.5

    for k in range(4):
        for l in range(binnum - 1):
            if taoh_W41[k, l + 1] != 0:
                OMNIW4[k, 0] += (taoh_W41[k, l] + taoh_W41[k, l + 1]) * (
                        mean_d41[k, l + 1] - mean_d41[k, l]) * 0.5
    results = np.vstack((taoh_W1, mean_d1, OMNIW, cardh_his))
    results4 = np.vstack((taoh_W41, mean_d41, OMNIW4))
    return (results, results4)


def compu(flowpattern, bins, dibins, dibins4, binnum, gt):
    # 初始化空数组用于存储方向、距离和每个距离范围内的计数对
    coAA = np.zeros((1, binnum - 1), dtype="float32")
    codiAA = np.zeros((4, binnum - 1), dtype="float32")
    countAA = np.zeros(binnum - 1)
    countAZ = np.zeros(binnum - 1)
    count4AA = np.zeros((4, binnum - 1), dtype="float32")
    co4AA = np.zeros((4, binnum - 1), dtype="float32")
    # 为每个区域创建坐标数组并计算距离和方向
    # 所有域区域排除 NoData
    # 高值区域
    k = 1
    regionA = np.asarray(np.where(flowpattern > 0), dtype="int32").T
    if regionA.shape[0] != 0:
        countA = itercontrol(regionA, k, bins, dibins, dibins4, binnum)
        k = 0
        regionZ = np.asarray(np.where(flowpattern == 0), dtype="int32").T
        if regionZ.shape[0] != 0:
            countAZ = itercontrol((regionA, regionZ), k, bins, dibins, dibins4, binnum)
    # 高值区域中的每个连通区域
        k = 2  # 开关
        for i in range(1, np.int32(np.amax(flowpattern) + 1)):
            regionAA = np.asarray(np.where(flowpattern == i), dtype="int32").T
            outAA = itercontrol(regionAA, k, bins, dibins, dibins4, binnum)
            coAA += outAA[0];
            codiAA += outAA[1];
            countAA += outAA[2];
            co4AA += outAA[3];
            count4AA += outAA[4]

    # 计算连通性指标
    if np.sum(countAZ) == 0:
        taoh_W = np.append(1, (countAA / (countA + countAZ)))
    else:
        taoh_W = np.append(1, (countAA * 2 / (countA + countAZ)))
    # 每个范围内的平均连通距离
    mean_d = np.append(0, (coAA * gt[1] / countAA))
    # 每个范围内连通方向（从东开始共4个）的直方图
    cardh_his = np.append(np.zeros((4, 1), dtype="float32") + regionA.shape[0], codiAA, axis=1)
    # 每个基本方向（共4个：W-E, NE-SW, N-S, NW-SE）的 Tao(h) 和平均连通距离
    taoh_W4 = np.append(np.zeros((4, 1), dtype="float32") + 1, count4AA / (countA + countAZ), axis=1)
    mean_d4 = np.append(np.zeros((4, 1), dtype="float32"), co4AA * gt[1] / count4AA, axis=1)
    return (taoh_W, mean_d, cardh_his, taoh_W4, mean_d4)


def prires(results, results4, bins, gt):
    # 将结果打印为 Pandas dataframe 并写入文本文件
    rowlabel = np.array(["taoh_W", "mean_distance", "OMNIW", "CARD_Histogram_WE",
                         "NE_SW", "NS", "NW_SE"]).reshape(7, 1)
    colabel = np.empty(binnum, dtype="U30")
    binslabel = np.around(bins * gt[1], decimals=3)
    for i in range(binnum - 1):
        colabel[i + 1] = "Lag " + str(binslabel[i]) + "-" + str(binslabel[i + 1])
    colabel[0] = "Lag 0"
    results_df = pd.DataFrame(results, columns=colabel)
    results_df.insert(0, "Variables", rowlabel)
    results_df = results_df.round(6)
    rowlabel4 = np.array(["taoh_W_WE", "taoh_W_NE_SW", "taoh_W_NS", "taoh_W_NW_SE",
                          "mean_distance_WE", "mean_distance_NE_SW", "mean_distance_NS",
                          "mean_distance_NW_SE",
                          "OMNIW_WE", "OMNIW_NE_SW", "OMNIW_NS", "OMNIW_NW_SE",
                          ]).reshape(12, 1)
    results_df4 = pd.DataFrame(results4, columns=colabel)
    results_df4.insert(0, "Variables", rowlabel4)
    results_df4 = results_df4.round(6)
    return (results_df, results_df4)


if __name__ == '__main__':
    # 设置变量
    broadcdp = 1500
    threshold = 0.5
    NoData = 0
    binnum = 20

    # 为每个到达距离范围内的4个基本方向初始化 bin
    dibins = np.array([0, 22.5, 67.5, 112.5, 157.5, 181])
    # 为使用4个基本方向提取连通性函数初始化 bin
    dibins4 = np.array([0, 22.5, 67.5, 112.5, 157.5, 181])

    # 输入文件和参数
    filename = 'inputfilename'
    path = os.path.join('inputdirectory', filename)

    # 读取栅格数据（支持 rasterio 和 gdal）
    if USE_RASTERIO:
        with rasterio.open(path) as src:
            expe = src.read(1).astype(np.float32)
            gt = src.transform.to_gdal()  # 获取仿射变换参数
    else:
        ds = gdal.Open(path)
        gt = ds.GetGeoTransform()
        expe = np.array(ds.GetRasterBand(1).ReadAsArray(), dtype="float32")

    rows = expe.shape[0]
    cols = expe.shape[1]
    maxd = ((rows - 1) ** 2 + (cols - 1) ** 2) ** 0.5
    bins = np.linspace(1, maxd, num=binnum, endpoint=True)
    # 创建全局 bins_tensor 供函数使用
    bins_tensor = torch.tensor(bins, device=device, dtype=torch.float32)
    start = timer()

    flowpattern = prep(expe, threshold, NoData)
    results, results4 = omni(*compu(flowpattern, bins, dibins, dibins4, binnum, gt), binnum)
    results_df, results4_df = prires(results, results4, bins, gt)

    end = timer()

    # 保存结果到 txt 文件
    results_df.to_csv(filename + "results_taoh.csv", index=True, header=True)
    results4_df.to_csv(filename + "results_CARD.csv", index=True, header=True)
    np.savetxt(filename + "computingtime.csv", [end - start], delimiter=",")

    print(f"计算完成! 耗时: {end - start:.2f} 秒")
