# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller 配置文件 - 用于打包 CSTAT+ GUI
使用方法: pyinstaller build_exe.spec
"""

import sys
import os

block_cipher = None

# 收集所有需要的数据文件
datas = [
    ('code_pytorch/*.py', 'code_pytorch'),  # 计算模块
]

# 隐藏导入（PyInstaller 有时检测不到这些）
hiddenimports = [
    'rasterio',
    'osgeo',
    'osgeo._gdal',
    'osgeo._ogr',
    'PyQt6.QtCore',
    'PyQt6.QtGui',
    'PyQt6.QtWidgets',
    'torch',
    'torch.nn',
    'torch.nn.functional',
    'numpy',
    'pandas',
    'scipy',
    'scipy.ndimage',
    'scipy.ndimage.measurements',
    'scipy.ndimage.morphology',
]

a = Analysis(
    ['code_pytorch/cstat_gui.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='CSTAT_GUI',           # 可执行文件名
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,                    # 使用 UPX 压缩（减小文件大小）
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,               # 不显示控制台窗口（GUI应用）
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,                   # 可以添加 .ico 图标文件路径
    version_file=None,           # 可以添加版本信息文件
)

# 如果需要单文件模式（更慢但更简洁）
# exe = EXE(
#     pyz,
#     a.scripts,
#     [],
#     exclude_binaries=True,
#     name='CSTAT_GUI',
#     debug=False,
#     bootloader_ignore_signals=False,
#     strip=False,
#     upx=True,
#     console=False,
#     disable_windowed_traceback=False,
#     argv_emulation=False,
#     target_arch=None,
#     codesign_identity=None,
#     entitlements_file=None,
#     icon=None,
# )
# coll = COLLECT(
#     exe,
#     a.binaries,
#     a.zipfiles,
#     a.datas,
#     strip=False,
#     upx=True,
#     upx_exclude=[],
#     name='CSTAT_GUI',
# )
