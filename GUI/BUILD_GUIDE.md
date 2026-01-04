# CSTAT+ GUI 打包指南

## 作者信息

**原作者**:
- Feng Yu (Purdue University)
- Jonathan M. Harbor (Purdue University)

**PyTorch 版本作者**:
- Jacob (2024-2025)

---

## 目录
- [快速开始](#快速开始)
- [详细步骤](#详细步骤)
- [打包选项](#打包选项)
- [常见问题](#常见问题)
- [高级配置](#高级配置)

---

## 快速开始

### 一键打包（Windows）

```bash
# 在项目根目录运行
X:\CSTAT+\build.bat
```

完成后可执行文件位于：`dist\CSTAT_GUI.exe`

### 手动打包（跨平台）

```bash
# 1. 安装 PyInstaller
pip install pyinstaller

# 2. 进入项目目录
cd X:\CSTAT+\

# 3. 运行打包命令
pyinstaller build_exe.spec
```

---

## 详细步骤

### 步骤 1: 准备环境

确保已安装所有依赖：

```bash
# 激活您的环境
.venv\Scripts\activate

# 安装 PyInstaller
pip install pyinstaller

# 验证依赖
python check_dependencies.py
```

### 步骤 2: 执行打包

**Windows 用户**（推荐）:
```bash
build.bat
```

**Linux/Mac 用户**:
```bash
# 创建打包脚本
cat > build.sh << 'EOF'
#!/bin/bash
echo "清理旧文件..."
rm -rf build dist

echo "开始打包..."
pyinstaller build_exe.spec --clean

echo "打包完成！"
echo "可执行文件: dist/CSTAT_GUI"
EOF

chmod +x build.sh
./build.sh
```

### 步骤 3: 测试可执行文件

```bash
# 进入 dist 目录
cd dist

# 运行可执行文件
./CSTAT_GUI.exe      # Windows
./CSTAT_GUI          # Linux/Mac
```

### 步骤 4: 分发使用

打包后的文件可以：
- ✅ 直接复制到其他电脑使用
- ✅ 发送给其他用户
- ✅ 创建桌面快捷方式
- ✅ 不需要安装 Python

**注意**: 目标电脑仍需要：
- NVIDIA GPU 驱动（如果使用 GPU）
- 相同的操作系统架构（Windows x64 → Windows x64）

---

## 打包选项

### 单文件模式 vs 文件夹模式

#### 文件夹模式（默认）

```
dist/
└── CSTAT_GUI.exe          # 主程序（~50MB）
├── _internal/             # 依赖库（~500MB）
│   ├── torch/
│   ├── rasterio/
│   ├── PyQt6/
│   └── ...
```

**优点**:
- ✅ 启动速度快
- ✅ 文件体积较小（主程序）
- ✅ 便于调试

**缺点**:
- ❌ 分发时需要整个文件夹

#### 单文件模式

修改 `build_exe.spec`:

```python
# 启用单文件模式
exe = EXE(
    # ...
    one_file=True,          # 添加此行
)
```

**优点**:
- ✅ 只有一个 .exe 文件
- ✅ 便于分发

**缺点**:
- ❌ 启动较慢（需要解压临时文件）
- ❌ 文件体积更大（~600MB）

---

## 常见问题

### Q1: 打包后体积太大（~600MB）

**原因**: PyTorch 是大型库

**解决方法**:

1. **使用文件夹模式**（已默认）
2. **启用 UPX 压缩**（已启用）
3. **排除不需要的模块**:

```python
# 在 build_exe.spec 中添加
excludes=[
    'matplotlib',
    'IPython',
    'jupyter',
    'tensorflow',
],
```

### Q2: 运行时提示缺少 DLL

**原因**: GDAL/rasterio 的 DLL 未包含

**解决方法**:

```python
# 在 build_exe.spec 中添加
binaries=[
    ('C:/path/to/gdal/bin/*.dll', '.'),
],
```

或使用环境安装 GDAL:
```bash
conda install -c conda-forge gdal
```

### Q3: 启动后闪退

**原因**: 控制台输出被隐藏

**解决方法**:

**临时方案** - 显示控制台：
```python
# 在 build_exe.spec 中修改
console=True,  # 改为 True，查看错误信息
```

**永久方案** - 确保所有异常被捕获：
```python
# 在 cstat_gui.py 的 main() 函数中
def main():
    try:
        app = QApplication(sys.argv)
        window = CSTATGui()
        window.show()
        sys.exit(app.exec())
    except Exception as e:
        QMessageBox.critical(None, "错误", f"启动失败: {e}")
        sys.exit(1)
```

### Q4: 打包后无法读取栅格文件

**原因**: rasterio 的数据文件未包含

**解决方法**:

```python
# 在 build_exe.spec 中添加
datas=[
    ('code_pytorch/*.py', 'code_pytorch'),
    # 添加 rasterio 数据
    ('path/to/rasterio/**/*.gdal', 'rasterio'),
],
```

### Q5: GPU 加速不工作

**原因**: CUDA DLL 未包含

**解决方法**:

确保目标电脑安装了：
1. NVIDIA GPU 驱动
2. CUDA Toolkit（与 PyTorch 版本匹配）

---

## 高级配置

### 添加程序图标

准备 `.ico` 文件（Windows）或 `.icns` 文件（Mac）：

```python
# 在 build_exe.spec 中
exe = EXE(
    # ...
    icon='assets/cstat_icon.ico',  # Windows
    # icon='assets/cstat_icon.icns', # Mac
)
```

**创建图标**:
- 使用在线工具: https://www.favicon-generator.org/
- 或 GIMP / Photoshop

### 添加版本信息

创建 `version_info.txt` (Windows):

```
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers=(2, 0, 0, 0),
    prodvers=(2, 0, 0, 0),
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
      StringTable(
        u'040904B0',
        [StringStruct(u'CompanyName', u'Purdue University'),
        StringStruct(u'FileDescription', u'CSTAT+ - 水文连通性分析工具'),
        StringStruct(u'FileVersion', u'2.0.0.0'),
        StringStruct(u'InternalName', u'CSTAT_GUI'),
        StringStruct(u'LegalCopyright', u'Apache License 2.0'),
        StringStruct(u'OriginalFilename', u'CSTAT_GUI.exe'),
        StringStruct(u'ProductName', u'CSTAT+'),
        StringStruct(u'ProductVersion', u'2.0.0.0')])
      ]),
    VarFileInfo([VarStruct(u'Translation', [1033, 1200])])
  ]
)
```

在 `build_exe.spec` 中引用:
```python
exe = EXE(
    # ...
    version_file='version_info.txt',
)
```

### 减小文件体积

#### 方法 1: 排除不需要的 PyTorch 组件

```python
# 在 build_exe.spec 中
hiddenimports=[
    'torch',
    # 排除 torch.optim、torch.nn 等大型模块
],
```

#### 方法 2: 使用虚拟环境打包

```bash
# 创建最小化环境
python -m venv venv_build
venv_build\Scripts\activate
pip install pyinstaller
pip install torch rasterio PyQt6 numpy pandas scipy

# 在最小环境中打包
pyinstaller build_exe.spec
```

---

## 分发建议

### Windows

1. **压缩分发**:
```bash
# 使用 7-Zip 或 WinRAR 压缩 dist 文件夹
# 压缩后约 200-300MB
```

2. **创建安装程序** (可选):
```bash
# 使用 NSIS 或 Inno Setup 创建安装程序
# 提供更专业的安装体验
```

3. **依赖说明**:
```
系统要求:
- Windows 10/11 (64-bit)
- 4GB+ RAM
- (可选) NVIDIA GPU + CUDA

无需安装 Python！
```

### 添加自动更新功能

在 `cstat_gui.py` 中添加:

```python
import requests

def check_for_updates():
    """检查新版本"""
    try:
        response = requests.get('https://api.github.com/repos/your-org/cstat-pytorch/releases/latest')
        latest_version = response.json()['tag_name']
        current_version = '2.0.0'
        if latest_version > current_version:
            QMessageBox.information(None, "更新",
                f"发现新版本: {latest_version}\n请访问 GitHub 下载")
    except:
        pass

# 在启动时调用
check_for_updates()
```

---

## 性能对比

| 启动方式 | 首次启动时间 | 文件体积 | 分发难度 |
|---------|-------------|---------|---------|
| Python 脚本 | < 1s | 几 KB | 需要配置环境 |
| 文件夹模式 EXE | ~3s | ~600MB | 复制文件夹 |
| 单文件模式 EXE | ~10s | ~600MB | 复制单个文件 |

---

## 故障排除

### 查看详细日志

打包时添加 `--debug` 参数:

```bash
pyinstaller build_exe.spec --debug=all
```

### 分析打包内容

```bash
# 查看包含的模块
pyinstaller --analyze=cstat_gui.py
```

### 清理缓存

```bash
# 清理 PyInstaller 缓存
pip install pyinstaller --clean
```

---

## 总结

**推荐打包配置**:

| 场景 | 推荐方案 |
|------|---------|
| 个人使用 | 文件夹模式 + 桌面快捷方式 |
| 分发给同事 | 文件夹模式 + 压缩包 |
| 公开发布 | 单文件模式 + 安装程序 |

**最佳实践**:

1. ✅ 使用虚拟环境打包
2. ✅ 测试打包后的可执行文件
3. ✅ 包含使用说明文档
4. ✅ 提供源代码（开源许可）
5. ✅ 定期更新版本

---

## 联系支持

- **问题反馈**: GitHub Issues
- **原作者**: Feng Yu (yu172@purdue.edu)

---

**祝打包顺利！**
