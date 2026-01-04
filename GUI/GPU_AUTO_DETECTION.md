# CSTAT+ GPU 自动检测说明

## 作者信息

**原作者**:
- Feng Yu (Purdue University)
- Jonathan M. Harbor (Purdue University)

**PyTorch 版本作者**:
- Jacob (2024-2025)

---

## 快速答案

**是的！打包后的 exe 会自动检测 GPU**

- ✅ 有 NVIDIA GPU → 自动使用 GPU（10-20x 加速）
- ⚠️ 无 GPU / AMD GPU → 自动降级到 CPU（显示警告）

**用户无需任何配置**，软件会自动选择最优计算方式。

---

## 工作原理

软件启动时会自动执行以下代码：

```python
import torch

if torch.cuda.is_available():
    # 使用 GPU
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ CUDA 可用: {gpu_name}")
else:
    # 降级到 CPU
    print("⚠️ CUDA 不可用，使用 CPU 计算（速度较慢）")
```

这个检测在**运行时**动态执行，不是编译时。

---

## 不同场景的行为

| 打包环境 | 目标电脑 | 实际运行 |
|---------|---------|---------|
| CUDA 版本 | NVIDIA GPU | ✅ GPU 加速 |
| CUDA 版本 | AMD GPU | ⚠️ CPU 降级 |
| CUDA 版本 | 无 GPU | ⚠️ CPU 降级 |
| CPU 版本 | NVIDIA GPU | ❌ 只能用 CPU |
| CPU 版本 | 无 GPU | ⚠️ CPU 降级 |

---

## 重要：打包前检查

**必须确保打包环境使用 CUDA 版本的 PyTorch**：

```bash
# 1. 检查 PyTorch 版本
python -c "import torch; print(torch.__version__)"

# 2. 检查 CUDA 可用性
python -c "import torch; print(torch.cuda.is_available())"
```

**正确输出**:
```
2.1.0+cu118    ← 必须包含 "cu" 字样
True           ← 应该显示 True
```

**错误输出**:
```
2.1.0+cpu      ❌ 这是 CPU 版本，需要重新安装
False          ❌ 检查 NVIDIA 驱动
```

### 安装 CUDA 版本 PyTorch

```bash
# 卸载 CPU 版本
pip uninstall torch

# 安装 CUDA 版本（CUDA 11.8）
pip install torch --index-url https://download.pytorch.org/whl/cu118

# 或 CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## 目标电脑要求

### 有 GPU 的电脑

**必需**:
- ✅ NVIDIA 显卡（任意型号）
- ✅ NVIDIA GPU 驱动（最新版本）

**不需要**:
- ❌ 不需要安装 CUDA Toolkit
- ❌ 不需要安装 Python
- ❌ 不需要安装 PyTorch

**验证驱动**:
```cmd
nvidia-smi
```

预期输出:
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 531.18       Driver Version: 531.18       CUDA Version: 12.1     |
+-------------------------------+----------------------+----------------------+
```

### 无 GPU 的电脑

- ✅ 软件仍可正常运行
- ⚠️ 自动使用 CPU（速度较慢）
- ⚠️ 启动时会显示警告提示

---

## 用户体验

### 启动时显示

**有 GPU**:
```
[10:30:15] ✅ CUDA 可用: NVIDIA GeForce RTX 3060 (12.0 GB)
[10:30:15] 就绪
```

**无 GPU**:
```
[10:30:15] ⚠️ CUDA 不可用，将使用 CPU 计算（速度较慢）
[10:30:15] 就绪
```

### 性能对比

| 数据规模 | CPU | GPU (RTX 3060) |
|----------|-----|----------------|
| 1000×1000 | ~60s | ~5s (12x) |
| 2000×2000 | ~240s | ~15s (16x) |
| 5000×5000 | ~1500s | ~90s (17x) |

---

## 常见问题

### Q: 目标电脑是 AMD 显卡，能用吗？

**A**: 可以，但只能用 CPU 计算。PyTorch 的 CUDA 只支持 NVIDIA。

### Q: 能否在打包时同时支持 CPU 和 GPU？

**A**: 可以！打包 CUDA 版本后：
- 有 GPU → 自动用 GPU
- 无 GPU → 自动用 CPU
- **用户无需选择**

### Q: 如何知道软件是否在使用 GPU？

**A**:
1. 启动软件查看日志
2. 运行任务时打开任务管理器
3. 查看 GPU 使用率是否上升

### Q: 打包后在没有 GPU 的电脑上能用吗？

**A**: 完全可以！软件会自动降级到 CPU 模式。

---

## 分发建议

### 推荐：打包 CUDA 版本

**优点**:
- ✅ 有 GPU 的用户享受加速
- ✅ 无 GPU 的用户也能用（自动降级）
- ✅ 一个版本适用于所有用户

**注意**:
- ⚠️ 打包前务必检查 PyTorch 是 CUDA 版本
- ⚠️ 文件较大（~600MB）

### 文件名建议

```
CSTAT_GUI_v2.0.0_Win_x64.exe
CSTAT_GUI_v2.0.0_Win_x64_Portable.zip   # 包含整个 dist 文件夹
```

---

## 技术细节

### GPU 检测代码位置

文件: `code_pytorch/cstat_gui.py`

```python
def get_gpu_status(self):
    """获取 GPU 状态信息"""
    try:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            return f"CUDA 可用: {gpu_name} ({gpu_memory:.1f} GB)"
        else:
            return None
    except Exception:
        return None

# 在界面初始化时调用
def init_ui(self):
    gpu_status = self.get_gpu_status()
    if gpu_status:
        self.log(f"✅ {gpu_status}")
    else:
        self.log("⚠️ CUDA 不可用，将使用 CPU 计算（速度较慢）")
```

### 运行时检测 vs 编译时检测

| 特性 | 说明 |
|------|------|
| 检测时机 | 软件启动时 |
| 检测方法 | PyTorch API 调用 |
| 配置要求 | 用户无需配置 |
| 失败处理 | 自动降级到 CPU |

---

## 总结

✅ **打包后的 exe 会自动检测 GPU**
✅ **用户无需任何配置**
✅ **有 GPU 自动加速，无 GPU 自动降级**
⚠️ **打包时必须使用 CUDA 版本 PyTorch**

---

**如有问题，请参考**:
- `BUILD_GUIDE.md` - 完整打包指南
- `GUI_USAGE.md` - GUI 使用说明
