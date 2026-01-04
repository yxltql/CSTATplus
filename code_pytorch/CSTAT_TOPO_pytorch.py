# CSTAT+ PyTorch版本 - GPU加速的高分辨率2D/3D水文连通性空间模式分析算法
# 原作者: Feng Yu, Jonathan M. Harbor
# Department of Earth, Atmospheric and Planetary Sciences, Purdue University
# Email: yu172@purdue.edu; Alternative: fyu18@outlook.com
#
# PyTorch 版本作者: Jacob
# PyTorch 迁移和 GUI 开发: 2024-2025
# 从 MXNet 迁移至 PyTorch，新增 PyQt6 GUI 界面，支持 rasterio/gdal 双后端
#
# 这是方向性版本: CSTAT+/TOPO

import numpy as np
import heapq as pq
import os
from itertools import chain
import copy as cp
from scipy.ndimage.measurements import label
from scipy.ndimage.morphology import binary_dilation
import math as ma

# 尝试导入 rasterio，如果失败则使用 gdal
try:
    import rasterio
    from rasterio.transform import Affine
    USE_RASTERIO = True
except ImportError:
    from osgeo import gdal
    USE_RASTERIO = False

from scipy.ndimage.measurements import label
from itertools import combinations, combinations_with_replacement, product
import torch
import torch.nn.functional as F
from timeit import default_timer as timer
import pandas as pd

# 检查 CUDA 是否可用
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    print("警告: CUDA 不可用，使用 CPU 计算（速度较慢）")

# 处理 DEM 并为多重流向方法修正流向
def demprocess(dem_ori, NoData, rows, cols):
    dem_fill = priorityqueue(rows, cols, dem_ori)
    edgecells, pourpoints = depressions(dem_fill, dem_ori)
    switch = 1
    flatdep, flowdir, d_flat = flowdr(dem_fill, NoData, rows, cols, switch)
    flatregion = np.asarray(np.where(flatdep >= -3), dtype="int32").T  # 所有平坦区域
    flatregion_exlow = np.asarray(np.where((flatdep == -2) + (flatdep == -3)), dtype="int32").T
    highedges = np.asarray(np.where(flatdep == -3), dtype="int32").T
    lowedges = np.asarray(np.where(flatdep == -1), dtype="int32").T
    kernel_dict = dictionary(1)
    if lowedges.shape[0] > 0:
        flatlabel = findregions(flatregion, rows, cols, kernel_dict, d_flat)  # 将平坦区域标记为相同高程的相邻区域
        flatmask, flatheight, kernel_awayfrom = awayfromhigher(highedges, kernel_dict, rows, cols, flatlabel,
                                                                 flatregion_exlow, flowdir)
        flatmask = awayfromlower(lowedges, kernel_dict, rows, cols, flatlabel, flatregion, flatmask, flatheight,
                                  kernel_awayfrom, flowdir)
        switch = 3
        flowdir_flat = flowdr(flatmask, NoData, rows, cols, switch)
        flowdir_amend = ((flowdir != -1) * (flowdir != -999)) * flowdir + ((flowdir == -1) + (flowdir == -999)) * flowdir_flat
        return (flowdir_amend, edgecells, pourpoints, kernel_dict)
    else:
        return (flowdir, edgecells, pourpoints, kernel_dict)


def priorityqueue(rows, cols, dem_ori):
    Closed = np.zeros((rows, cols), dtype="int32")
    dem_fill = cp.deepcopy(dem_ori)
    # 在边缘创建坐标
    width = list(range(cols))
    height = list(range(1, rows - 1))
    zero_w, zero_h = [0 for i in range(cols)], [0 for i in range(rows - 2)]
    max_w, max_h = [cols - 1 for i in range(cols)], [rows - 1 for i in range(rows)]
    firstrow = list(zip(zero_w, width))
    lastrow = list(zip(max_h, width))
    firstcol = list(zip(height, zero_h))
    lastcol = list(zip(height, max_w))
    edgecoor = list(chain(firstrow, lastrow, firstcol, lastcol))

    # 优先队列
    Open = []
    pq.heapify(Open)

    # 普通队列（非优先级）
    Pit = []

    for i in edgecoor:
        Closed[i] = 1
        element = [dem_fill[i], i]
        Open.append(element)

    # 生成从 E 开始逆时针的核结构
    k = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]

    # 当 Open 或 Pit 不为空时
    # 如果 Pit 不为空
    # c<-pop(Pit)
    # 否则
    # c<-pop(Open)
    while len(Open) > 0 or len(Pit) > 0:
        if len(Pit) > 0:
            c = Pit.pop(0)
        else:
            c = pq.heappop(Open)

        # 对于 c 的所有邻居 n
        # 如果 Closed(n) 则重复循环
        # Closed(n)<-TRUE

        for i in k:
            nx = c[1][0] + i[0]
            ny = c[1][1] + i[1]
            if (nx >= 0) * (nx <= rows - 1) * (ny >= 0) * (ny <= cols - 1) == 1:
                if Closed[nx, ny] == 0:
                    Closed[nx, ny] = 1
                    if dem_fill[nx, ny] <= c[0] and dem_fill[nx, ny] != NoData:
                        if dem_fill[nx, ny] < c[0]:
                            dem_fill[nx, ny] = c[0]
                        Pit.append([dem_fill[nx, ny], (nx, ny)])
                    else:
                        Open.append([dem_fill[nx, ny], (nx, ny)])
    return (dem_fill)


def depressions(dem, dem_ori):
    # 定位每个凹陷集水区的边缘单元和溢出点
    internal = dem - dem_ori
    connection_structure = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    dpregions_internal, num_features = label(internal, structure=connection_structure)
    dpregions_full = binary_dilation(internal, structure=connection_structure) * 1
    dpregions_full, num_features = label(dpregions_full, structure=connection_structure)
    dpregions_edge = dpregions_full - dpregions_internal

    min_edge_coor = []
    coor_edge = []

    for i in range(1, np.amax(dpregions_edge) + 1):
        coor_edge_region = np.asarray(np.where(dpregions_edge == i), dtype="int32").T
        z_edge = []
        min_edge_coor_region = []
        for j in range(coor_edge_region.shape[0]):
            z_edge.append(dem_ori[coor_edge_region[j, 0], coor_edge_region[j, 1]])
        z_edge = np.array(z_edge)
        min_edge = np.amin(z_edge)
        min_edge_coor_1D = np.asarray(np.where(z_edge == min_edge), dtype="int32")[0]
        min_edge_coor_region = coor_edge_region[min_edge_coor_1D]
        min_edge_coor.append(min_edge_coor_region)
        coor_edge.append(coor_edge_region)
    return (coor_edge, min_edge_coor)


def flowdr(dem_fill, NoData, rows, cols, switch):
    ingrid = np.indices((rows, cols))
    ingrid[0]  # 行索引
    ingrid[1]  # 列索引
    ingridx_tensor = torch.from_numpy(ingrid[1]).to(device).reshape((1, 1, rows, cols))
    ingridy_tensor = torch.from_numpy(ingrid[0]).to(device).reshape((1, 1, rows, cols))
    dem_tensor = torch.from_numpy(dem_fill).to(device)
    dem_tensor_4d = dem_tensor.reshape((1, 1, rows, cols))
    res = 1
    l = [0, 1, 2, 3, 4, 5, 6, 7, 0]
    direct = [1, 2, 4, 8, 16, 32, 64, 128]
    direct_d = [[1, 3], [2, 6], [4, 12], [8, 24], [16, 48], [32, 96], [64, 192], [128, 129]]
    weight = [None] * 8
    weight1 = [None] * 8
    convx = [None] * 8
    convy = [None] * 8
    convz = [None] * 8
    runlen = [1, ma.pow(2, 0.5), 1, ma.pow(2, 0.5), 1, ma.pow(2, 0.5), 1, ma.pow(2, 0.5)] * res
    n = [[[] for x in range(3)] for x in range(8)]  # 创建列表存储每个面的法向量
    s = [None] * 8
    d = [None] * 8

    weight[0] = torch.tensor([[0, 0, 0], [0, 1, -1], [0, 0, 0]], device=device, dtype=torch.float32)
    weight[1] = torch.tensor([[0, 0, -1], [0, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight[2] = torch.tensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight[3] = torch.tensor([[-1, 0, 0], [0, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight[4] = torch.tensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight[5] = torch.tensor([[0, 0, 0], [0, 1, 0], [-1, 0, 0]], device=device, dtype=torch.float32)
    weight[6] = torch.tensor([[0, 0, 0], [0, 1, 0], [0, -1, 0]], device=device, dtype=torch.float32)
    weight[7] = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, -1]], device=device, dtype=torch.float32)

    weight1[0] = torch.tensor([[0, 0, 0], [0, 1, -10], [0, 0, 0]], device=device, dtype=torch.float32)
    weight1[1] = torch.tensor([[0, 0, -10], [0, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight1[2] = torch.tensor([[0, -10, 0], [0, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight1[3] = torch.tensor([[-10, 0, 0], [0, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight1[4] = torch.tensor([[0, 0, 0], [-10, 1, 0], [0, 0, 0]], device=device, dtype=torch.float32)
    weight1[5] = torch.tensor([[0, 0, 0], [0, 1, 0], [-10, 0, 0]], device=device, dtype=torch.float32)
    weight1[6] = torch.tensor([[0, 0, 0], [0, 1, 0], [0, -10, 0]], device=device, dtype=torch.float32)
    weight1[7] = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, -10]], device=device, dtype=torch.float32)

    d0 = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    dd = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    d_flat = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    flat = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    dep = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    high = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    fd = torch.zeros((rows, cols), device=device, dtype=torch.float32) - 999
    d_compact = torch.zeros((rows, cols), device=device, dtype=torch.float32) - 1

    for i in range(0, 8):
        w = weight[i].reshape((1, 1, 3, 3))
        convz[i] = F.conv2d(dem_tensor_4d, w, padding=1, bias=None)
        convz[i] = convz[i][0, 0, :, :]
        if switch == 1 or switch == 3:
            convx[i] = F.conv2d(ingridx_tensor, w, padding=1, bias=None)
            convy[i] = F.conv2d(ingridy_tensor, w, padding=1, bias=None)

            convx[i] = convx[i][0, 0, :, :]
            convy[i] = convy[i][0, 0, :, :]

    if switch == 1 or switch == 3:
        for p in range(0, 8):  # 8个面，从 N-NE 顺时针
            l0 = l[p]
            l1 = l[p + 1]
            d[l0] = d0 - 999  # Nodata值
            dmax = d0 - 999
            smax = d0 - 999
            n[l0][0] = convz[l0] * convy[l1] - convz[l1] * convy[l0]  # nx
            n[l0][1] = convz[l0] * convx[l1] - convz[l1] * convx[l0]  # ny
            n[l0][2] = convy[l0] * convx[l1] - convy[l1] * convx[l0]  # nz
            # 创建布尔掩码来确定方向 d 和坡度 s
            d[l0] = torch.where((n[l0][0] == 0) * (n[l0][1] >= 0), d0, d[l0])

            d[l0] = torch.where((n[l0][0] == 0) * (n[l0][1]) < 0, d0 + ma.pi, d[l0])

            d[l0] = torch.where(n[l0][0] > 0, ma.pi / 2 - torch.arctan(n[l0][1] / n[l0][0]), d[l0])

            d[l0] = torch.where(n[l0][0] < 0, 3 * ma.pi / 2 - torch.arctan(n[l0][1] / n[l0][0]), d[l0])

            d[l0] = torch.where((convz[l0] <= 0) * (convz[l1] <= 0), dmax, d[l0])

            s[l0] = -torch.tan(torch.arccos(
                n[l0][2] / (torch.sqrt(torch.square(n[l0][0]) + torch.square(n[l0][1]) + torch.square(n[l0][2])))))  # 三角形面的坡度
            s[l0] = torch.where((convz[l0] <= 0) * (convz[l1] <= 0), smax, s[l0])
            # 修改当最陡坡度在每个面的45度范围之外时的情景
            dmax = torch.where(
                ((convz[l0] / runlen[l0] >= convz[l1] / runlen[l0]) * (convz[l0] > 0)), d0 + ma.pi * l0 / 4,
                dmax)
            dmax = torch.where(
                ((convz[l0] / runlen[l0] < convz[l1] / runlen[l0]) * (convz[l1] > 0)), d0 + ma.pi * (l0 + 1) / 4,
                dmax)

            smax = torch.where(((convz[l0] >= convz[l1]) * (convz[l0] > 0)), convz[l0] / runlen[l0], smax)
            smax = torch.where(((convz[l0] < convz[l1]) * (convz[l1] > 0)), convz[l1] / runlen[l1], smax)
            d[l0] = torch.where(((d[l0] < ma.pi * l0 / 4) + (d[l0] > ma.pi * l1 / 4)), dmax, d[l0])

            s[l0] = torch.where(((d[l0] < ma.pi * l0 / 4) + (d[l0] > ma.pi * l1 / 4)), smax, s[l0])

            if switch == 1:
                # 平坦和凹陷区域指示网格
                flat = (convz[l0] == 0) + flat
                dep = (convz[l0] < 0) + dep
                high = (convz[l0] > 0) + high

        for q in range(0, 8):  # 检查是否需要保持45度范围角度，否则删除（设为 NoData）
            l0 = l[q]
            l1 = l[q + 1]
            l2 = l[q - 1]
            dmax = d0 - 999
            if q == 0:
                dmax = torch.where(d[0] == d[1], d[0], dmax)
                dmax = torch.where(d[0] == d[7], d[0], dmax)
                d[0] = torch.where(((d[0] == ma.pi * l0 / 4) + (d[0] == ma.pi * l1 / 4)), dmax, d[0])
            else:
                dmax = torch.where(d[l0] == d[l1], d[l0], dmax)
                dmax = torch.where(d[l0] == d[l2], d[l0], dmax)
                d[l0] = torch.where(((d[l0] == ma.pi * l0 / 4) + (d[l0] == ma.pi * l1 / 4)), dmax, d[l0])
    # 检查是否为平坦或表面凹陷区域，然后标记为 -1 或 -10

    if switch == 1:
        fd = torch.where(flat == 8, d0 - 2, fd)  # 平坦区

        fd = torch.where((dep >= 1) * (high == 0), d0 - 3, fd)  # 高边缘

        high_zero = torch.where(high == 0, d0 + 1, d0)

    for j in range(0, 8):
        if switch == 1 or switch == 2:
            d_flat = torch.where(convz[j] == 0, d0 + direct[j], d0) + d_flat

        if switch == 1:
            flat_near = torch.where(convz[j] == 0, d0 + 5, d0)
            dd1 = high_zero + flat_near
            w = weight1[j].reshape((1, 1, 3, 3))
            dd1 = dd1.reshape((1, 1, rows, cols))
            conv_near = F.conv2d(dd1, w, padding=1, bias=None)
            conv_near = conv_near[0, 0, :, :]
            dd = torch.where(
                (conv_near == -5) + (conv_near == -59) + (conv_near == -54) + (conv_near == -4), d0 + 1,
                d0) + dd

        if switch == 1 or switch == 3:
            d_compact = torch.where(d[j] == ma.pi * j / 4, d0 + direct_d[j][0], d_compact)
            d_compact = torch.where((d[j] > j * ma.pi / 4) * (d[j] < (j + 1) * ma.pi / 4), d0 + direct_d[j][1],
                                    d_compact)

    if switch == 1 or switch == 3:
        d_compact = torch.where(dem_tensor == d0 + NoData, d0 - 999, d_compact)  # NoData

    if switch == 1:
        fd = torch.where((dd >= 1) * (high >= 1), d0 - 1, fd)  # 低边缘
        fd = torch.where(dep == 8, d0 - 10, fd)  # 凹陷中的最低点
        return (fd.cpu().numpy(), d_compact.cpu().numpy(), d_flat.cpu().numpy())

    if switch == 2:
        return (d_flat.cpu().numpy())
    if switch == 3:
        return (d_compact.cpu().numpy())


def dictionary(dictype):  # 创建字典来确定每个单元的8个基本方向

    kernel_label = [1, 2, 4, 8, 16, 32, 64, 128]
    kernel_shift = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]
    kl = []
    ks = []
    kl_sum = []
    for i in range(1, 9):
        kl += list(combinations(kernel_label, i))
        ks += list(combinations(kernel_shift, i))
    for i in kl:
        kl_sum.append(sum(i))
    kernel_dict = dict(zip(kl_sum, ks))
    return (kernel_dict)


def findregions(region, rows, cols, kernel_dict, di):
    label_array = np.zeros((rows, cols), dtype="int32")
    region_num = 0
    s = set(tuple(map(tuple, region)))
    marker = []
    for i in region:
        if tuple(i) not in marker:
            region_num += 1
            stack = [tuple(i)]
            label_array[tuple(i)] = region_num
            while stack:
                x, y = stack.pop(0)
                kernel = kernel_dict.get(di[x, y])
                if (x <= label_array.shape[0] - 1 and x >= 0) * (y <= label_array.shape[1] - 1 and y >= 0) * (
                        kernel != None):
                    for i in kernel:
                        xx = x + i[0]
                        yy = y + i[1]
                        if (xx, yy) not in marker and (xx, yy) in s:
                            label_array[xx, yy] = region_num
                            stack.append((xx, yy))
                            marker.append((xx, yy))
    return (label_array)


def awayfromhigher(highedges, kernel_dict, rows, cols, flatlabel, region_excludelow, flowdir):
    flatmask = np.zeros((rows, cols), dtype="int32")
    flatheight = [None] * np.amax(flatlabel)
    loops = 1
    switch = 2
    kernel_awayfrom = flowdr(flatlabel, NoData, rows, cols, switch)
    l = list(tuple(map(tuple, highedges)))
    s = set(tuple(map(tuple, region_excludelow)))
    endmarker = (-1, -1)
    l.append(endmarker)
    marker = []
    while len(l) > 1:
        c = l.pop(0)
        if c == endmarker:
            loops += 1
            l.append(endmarker)
        else:
            if flatmask[c] == 0:
                flatmask[c] = loops
                flatheight[flatlabel[c] - 1] = loops
                kernel = kernel_dict.get(kernel_awayfrom[c])
                if kernel != None:
                    x, y = c
                    for i in kernel:
                        xx = x + i[0]
                        yy = y + i[1]
                        if (xx, yy) in s:
                            if flatlabel[xx, yy] == flatlabel[x, y] and (xx, yy) not in marker and flowdir[
                                xx, yy] == -1:
                                l.append((xx, yy))
                                marker.append((xx, yy))
    return (flatmask, flatheight, kernel_awayfrom)


def awayfromlower(lowedges, kernel_dict, rows, cols, flatlabel, region, flatmask, flatheight, kernel_awayfrom,
                   flowdir):
    flatmask = flatmask * -1
    loops = 1
    l = list(tuple(map(tuple, lowedges)))
    s = set(tuple(map(tuple, region)))
    endmarker = (-1, -1)
    l.append(endmarker)
    marker = []
    while len(l) > 1:
        c = l.pop(0)
        if c == endmarker:
            loops += 1
            l.append(endmarker)
        else:
            if flatmask[c] < 0:
                flatmask[c] = 2 * loops + flatheight[flatlabel[c] - 1] + flatmask[c]
                kernel = kernel_dict.get(kernel_awayfrom[c])
                if kernel != None:
                    x, y = c
                    for i in kernel:
                        xx = x + i[0]
                        yy = y + i[1]
                        if (xx, yy) in s:
                            if flatlabel[xx, yy] == flatlabel[x, y] and (xx, yy) not in marker and flowdir[
                                xx, yy] == -1:
                                l.append((xx, yy))
                                marker.append((xx, yy))
            if flatmask[c] == 0:
                flatmask[c] = 2 * loops
                kernel = kernel_dict.get(kernel_awayfrom[c])
                if kernel != None:
                    x, y = c
                    for i in kernel:
                        xx = x + i[0]
                        yy = y + i[1]
                        if (xx, yy) in s:
                            if flatlabel[xx, yy] == flatlabel[x, y] and (xx, yy) not in marker and flowdir[
                                xx, yy] == -1:
                                l.append((xx, yy))
                                marker.append((xx, yy))
    flatmask[flatmask == 0] = np.amax(flatmask) + 2
    return (flatmask)


# 二值化模式
def prep(expe, threshold, NoData):
    # 提供高/低阈值，通常是浅层片流的深度
    expe1 = cp.deepcopy(expe)
    expe2 = cp.deepcopy(expe)
    expe1[(expe1 >= threshold)] = 1
    expe1[(expe1 < threshold)] = 0
    expe2[(expe2 == NoData)] = -1
    expe2[(expe2 > 0)] = 0
    connection_structure = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    expela, num_features = label(expe1, structure=connection_structure)
    expe3 = expe2 + expela
    return (expe3)


def itercontrol(regions, k, bins, dibins, dibins4, binnum, rows, cols, flowdir, kernel_dict):
    broadcdp1 = 1000000
    # 初始化空数组用于存储方向、距离和每个距离范围内的计数对
    co0 = np.zeros(binnum - 1, dtype="float32")
    codi0 = np.zeros((4, binnum - 1), dtype="float32")
    count0 = np.zeros(binnum - 1, dtype="float32")
    count4 = np.zeros((4, binnum - 1), dtype="float32")
    co4 = np.zeros((4, binnum - 1), dtype="float32")
    bins = np.array(bins)
    dibins = np.array(dibins)
    dibins4 = np.array(dibins4)
    rmrep = np.ones((rows, cols), dtype="int32")
    if k == 2:
        for t in regions:
            x, y = t
            rmrep[x, y] = 0
            if x >= 0 and y >= 0 and x < rows and y < cols:
                flowtrack = downslope(x, y, regions, rows, cols, flowdir, kernel_dict)
                flowtrack = flowtrack * rmrep
                flowpin = np.asarray(np.where(flowtrack == 1), dtype="int32").T
                if flowpin.shape[0] != 0:
                    # 创建输入数组分段索引以满足内存要求
                    imax = list(range(int(flowpin.shape[0] / broadcdp1) + (flowpin.shape[0] % broadcdp1 != 0)))
                    for i in imax:
                        vout = distanceAATOPO(flowpin, i, binnum, dibins, dibins4, x, y)
                        co0 += vout[0]
                        codi0 += vout[1]
                        count0 += vout[2]
                        co4 += vout[3]
                        count4 += vout[4]
        return (co0, codi0, count0, co4, count4)
    elif k == 1:
        # 创建输入数组分段索引以满足内存要求
        imax = list(range(int(regions.shape[0] / broadcdp) + (regions.shape[0] % broadcdp != 0)))
        # 带重复索引的组合
        iterator = list(combinations_with_replacement(imax, 2))
        for i in iterator:
            if i[0] == i[1]:
                count0 += distance2(regions, i, binnum, bins)
            else:
                count0 += distance1(regions, i, binnum, bins)
        return (count0)
    else:
        # 解包元组
        regions_high, regions_low = regions
        # 创建输入数组分段索引以满足内存要求
        imax_high = list(range(int(regions_high.shape[0] / broadcdp) + (regions_high.shape[0] % broadcdp != 0)))
        imax_low = list(range(int(regions_low.shape[0] / broadcdp) + (regions_low.shape[0] % broadcdp != 0)))
        # 带重复索引的组合
        iterator = list(product(imax_high, imax_low))
        for i in iterator:
            count0 += distance11(regions_high, regions_low, i, binnum, bins)
        return (count0)


def downslope(x, y, regions, rows, cols, flowdir, kernel_dict):
    flowtrack = np.zeros((rows, cols), dtype="int32")
    s = set(tuple(map(tuple, regions)))
    marker = [(x, y)]
    stack = [(x, y)]
    flowtrack[x, y] = 1
    while stack:
        c = stack.pop(0)
        if flowdir[c] != -1:
            kernel = kernel_dict.get(flowdir[c])
            x, y = c
            for i in kernel:
                xx = x + i[0]
                yy = y + i[1]
                if (xx, yy) in s and (xx, yy) not in marker:
                    flowtrack[xx, yy] = 1  # (xx<=rows-1 and xx>= 0) * (yy<=cols-1 and yy>=0):
                    stack.append((xx, yy))
                    marker.append((xx, yy))
    return (flowtrack)


def distanceAATOPO(regions, i, binnum, dibins, dibins4, x, y):
    # 初始化空数组用于存储方向、距离和每个距离范围内的计数对
    co0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    codi0 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)
    count0 = torch.zeros(binnum - 1, device=device, dtype=torch.float32)
    count4 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)
    co4 = torch.zeros((5, binnum - 1), device=device, dtype=torch.float32)

    # 按块计算索引坐标和方向
    a = regions[i * broadcdp:min((i + 1) * broadcdp, regions.shape[0]), :]
    a1 = torch.from_numpy(a).to(device)
    b1 = torch.tensor([x, y], device=device, dtype=torch.float32)
    a1_b1 = (a1.unsqueeze(1) - b1).reshape((-1, 2))
    x1_x2 = a1_b1[:, 0]
    y1_y2 = a1_b1[:, 1]
    # 找到所有等于零的行
    boolmask = (x1_x2 == 0) * (y1_y2 == 0)
    labels = torch.zeros(boolmask.shape[0], device=device, dtype=torch.float32)
    sdi0 = (torch.degrees(torch.arctan((y1_y2) / (x1_x2))) + 90).reshape((-1,))
    ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
    # 将零改为 -1
    sdi0 = torch.where(boolmask, labels - 1, sdi0)
    ldis = torch.where(boolmask, labels - 1, ldis)
    # 将 0 改为 180 以便在应用布尔掩码求和时不丢失值
    sdi0 = torch.where(sdi0 == 0, labels + 180, sdi0)
    # 存储每个范围 bin 内的距离总和 co0 和方向直方图
    for p in range(0, binnum - 1):
        booleanmask = ((ldis >= bins_tensor[p]) == (ldis < bins_tensor[p + 1]))
        count0[p] += torch.sum(booleanmask.to(torch.float32))
        co0[p] += torch.sum(ldis * booleanmask.to(torch.float32))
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
            count4[k, l] += torch.sum(booleanmask.to(torch.float32))
            co4[k, l] += torch.sum(ldis0 * booleanmask.to(torch.float32))

    codi0[0, :] += codi0[4, :]
    codi0 = codi0[0:4, :]
    count4[0, :] += count4[4, :]
    count4 = count4[0:4, :]
    co4[0, :] += co4[4, :]
    co4 = co4[0:4, :]
    return (co0.cpu().numpy(), codi0.cpu().numpy(), count0.cpu().numpy(), co4.cpu().numpy(),
            count4.cpu().numpy())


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
    # 找到所有等于零的行并赋值标签 -1
    boolmask = (x1_x2 == 0) * (y1_y2 == 0)
    labels = torch.zeros(boolmask.shape[0], device=device, dtype=torch.float32) - 1
    ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
    # 将零改为 -1
    ldis = torch.where(boolmask, labels, ldis)
    for p in range(0, binnum - 1):
        booleanmask = ((ldis >= bins[p]) == (ldis < bins[p + 1]))
        count0[p] += torch.sum(booleanmask.to(torch.float32))
    return (count0.cpu().numpy())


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
    # 找到所有等于零的行并赋值标签 -1
    boolmask = (x1_x2 == 0) * (y1_y2 == 0)
    labels = torch.zeros(boolmask.shape[0], device=device, dtype=torch.float32) - 1
    ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
    # 将零改为 -1
    ldis = torch.where(boolmask, labels, ldis)
    for p in range(0, binnum - 1):
        booleanmask = ((ldis >= bins[p]) == (ldis < bins[p + 1]))
        count0[p] += torch.sum(booleanmask.to(torch.float32))
    return (count0.cpu().numpy())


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
        # 找到所有等于零的行并赋值标签 -1
        boolmask = (x1_x2 == 0) * (y1_y2 == 0)
        labels = torch.zeros(boolmask.shape[0], device=device, dtype=torch.float32) - 1
        ldis = torch.hypot(x1_x2, y1_y2).reshape((-1,))
        # 将零改为 -1
        ldis = torch.where(boolmask, labels, ldis)
        for p in range(0, binnum - 1):
            booleanmask = ((ldis >= bins[p]) == (ldis < bins[p + 1]))
            count0[p] += torch.sum(booleanmask.to(torch.float32))
    return (count0.cpu().numpy())


def topo(taoh_W, mean_d, cardh_his, taoh_W4, mean_d4, binnum):
    # 计算 TOPO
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


def compu(expe, bins, dibins, dibins4, binnum, gt, rows, cols, flowdir, kernel_dict):
    # 初始化空数组用于存储方向、距离和每个距离范围内的计数对
    coAA = np.zeros((1, binnum - 1), dtype="float32")
    codiAA = np.zeros((4, binnum - 1), dtype="float32")
    countAA = np.zeros(binnum - 1)
    countAZ = np.zeros(binnum - 1)
    count4AA = np.zeros((4, binnum - 1), dtype="float32")
    co4AA = np.zeros((4, binnum - 1), dtype="float32")

    # 为每个区域创建坐标数组并计算距离和方向
    # 高值区域
    k = 1
    regionA = np.asarray(np.where(expe > 0), dtype="int32").T
    if regionA.shape[0] != 0:
        countA = itercontrol(regionA, k, bins, dibins, dibins4, binnum, rows, cols, flowdir, kernel_dict)
        k = 0
        regionZ = np.asarray(np.where(expe == 0), dtype="int32").T
        if regionZ.shape[0] != 0:
            countAZ = itercontrol((regionA, regionZ), k, bins, dibins, dibins4, binnum, rows, cols, flowdir,
                                  kernel_dict)
    # 高值区域中的每个连通区域
        k = 2  # 开关
        for i in range(1, np.amax(expe) + 1):
            regionAA = np.asarray(np.where(expe == i), dtype="int32").T
            outAA = itercontrol(regionAA, k, bins, dibins, dibins4, binnum, rows, cols, flowdir, kernel_dict)
            coAA += outAA[0];
            codiAA += outAA[1];
            countAA += outAA[2];
            co4AA += outAA[3];
            count4AA += outAA[4]

    # 计算连通性指标
    # 添加第一个元素
    taoh_W = np.append(1, (countAA / (countA + countAZ)))
    # 每个范围内的平均连通距离
    mean_d = np.append(0, (coAA * gt[1] / countAA))
    # 每个范围内连通方向（从东开始共4个）的直方图
    cardh_his = np.append(np.zeros((4, 1), dtype="float32") + regionA.shape[0], codiAA, axis=1)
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
    broadcdp = 1700
    threshold = 0.1
    NoData = -999
    binnum = 20

    # 为每个到达距离范围内的4个基本方向初始化 bin
    dibins = np.array([0, 22.5, 67.5, 112.5, 157.5, 181])
    # 为使用4个基本方向提取连通性函数初始化 bin
    dibins4 = np.array([0, 22.5, 67.5, 112.5, 157.5, 181])

    # DEM 输入文件和参数
    filenameFlow = 'flowpatterninput'
    path = os.path.join('inputdirectory', filenameFlow)

    # 读取流向模式栅格数据（支持 rasterio 和 gdal）
    if USE_RASTERIO:
        with rasterio.open(path) as src:
            flowpattern = src.read(1)
            gt = src.transform.to_gdal()  # 获取仿射变换参数
    else:
        ds = gdal.Open(path)
        gt = ds.GetGeoTransform()
        flowpattern = np.array(ds.GetRasterBand(1).ReadAsArray())

    rows = flowpattern.shape[0]
    cols = flowpattern.shape[1]
    maxd = ((rows - 1) ** 2 + (cols - 1) ** 2) ** 0.5
    bins = np.linspace(1, maxd, num=binnum, endpoint=True)
    bins_tensor = torch.from_numpy(bins).to(device).float()

    # 流向模式输入文件和参数
    filenameDEM = 'deminput'
    path = os.path.join('inputdirectory', filenameDEM)

    # 读取 DEM 栅格数据（支持 rasterio 和 gdal）
    if USE_RASTERIO:
        with rasterio.open(path) as src:
            dem_ori = src.read(1).astype(np.float32)
    else:
        ds = gdal.Open(path)
        gt = ds.GetGeoTransform()
        dem_ori = np.array(ds.GetRasterBand(1).ReadAsArray(), dtype="float32")

    dem_ori[dem_ori < 0] = NoData
    start = timer()

    flowdir_amend, edgecells, pourpoints, kernel_dict = demprocess(dem_ori, NoData, rows, cols)
    flowpattern = prep(flowpattern, threshold, NoData)
    results, results4 = topo(*compu(flowpattern, bins, dibins, dibins4, binnum, gt, rows, cols, flowdir_amend,
                                     kernel_dict), binnum)
    results_df, results4_df = prires(results, results4, bins, gt)

    end = timer()

    # 保存结果到 txt 文件
    results_df.to_csv(filenameFlow + filenameDEM + "results_taoh.csv", index=True, header=True)
    results4_df.to_csv(filenameFlow + filenameDEM + "results_CARD.csv", index=True, header=True)
    np.savetxt(filenameFlow + filenameDEM + "computingtime.csv", [end - start], delimiter=",")

    print(f"计算完成! 耗时: {end - start:.2f} 秒")
