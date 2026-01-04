"""
依赖检查脚本 - 检查当前环境是否满足 CSTAT+ 运行要求
"""

import sys

def check_dependency(package_name, import_name=None):
    """检查依赖是否已安装"""
    if import_name is None:
        import_name = package_name.lower()

    try:
        if package_name == "gdal/rasterio":
            # 检查 rasterio 或 gdal
            try:
                import rasterio
                version = rasterio.__version__
                name = "rasterio"
            except ImportError:
                from osgeo import gdal
                version = gdal.__version__
                name = "gdal"
            print(f"✅ {package_name:15} - {name} {version}")
            return True
        elif package_name == "PyQt5/PyQt6":
            # 检查 PyQt6 或 PyQt5
            try:
                from PyQt6.QtCore import PYQT_VERSION_STR
                version = PYQT_VERSION_STR
                name = "PyQt6"
            except ImportError:
                try:
                    from PyQt5.QtCore import PYQT_VERSION_STR
                    version = PYQT_VERSION_STR
                    name = "PyQt5"
                except ImportError:
                    raise ImportError
            print(f"✅ {package_name:15} - {name} {version}")
            return True
        else:
            module = __import__(import_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✅ {package_name:15} - {version}")
            return True
    except ImportError:
        print(f"❌ {package_name:15} - 未安装")
        return False

def main():
    print("=" * 60)
    print("CSTAT+ PyTorch 依赖检查")
    print("=" * 60)
    print()

    # 必需依赖
    print("【核心依赖】")
    core_deps = [
        ("Python", None),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("torch", "torch"),
        ("gdal/rasterio", None),  # 支持两者之一
        ("PyQt5/PyQt6", None),  # 支持两者之一
    ]

    missing = []
    for pkg, imp in core_deps:
        if pkg == "Python":
            print(f"✅ {pkg:15} - {sys.version.split()[0]}")
        elif not check_dependency(pkg, imp):
            missing.append(pkg)

    print()
    print("=" * 60)

    # 检查 CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA 可用: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  CUDA 不可用，将使用 CPU 计算（速度较慢）")
    except:
        print("⚠️  无法检查 CUDA 状态")

    print("=" * 60)
    print()

    # 总结
    if missing:
        print("【缺失的依赖】")
        for pkg in missing:
            print(f"  - {pkg}")
        print()
        print("【安装命令】")
        print(f"  uv pip install {' '.join(missing)}")
        print()
        return 1
    else:
        print("✅ 所有依赖已满足！可以运行 CSTAT+")
        print()
        print("【运行命令】")
        print("  GUI 模式:  python code_pytorch/cstat_gui.py")
        print("  OMNI 模式: python code_pytorch/CSTAT+OMNI_pytorch.py")
        print("  TOPO 模式: python code_pytorch/CSTAT+TOPO_pytorch.py")
        return 0

if __name__ == '__main__':
    sys.exit(main())
