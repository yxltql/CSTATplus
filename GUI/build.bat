@echo off
REM CSTAT+ GUI 打包脚本
REM 使用 PyInstaller 将 PyQt6 应用打包为独立可执行文件

echo ========================================
echo   CSTAT+ GUI 打包工具
echo ========================================
echo.

REM 检查 PyInstaller 是否安装
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo [1/3] 安装 PyInstaller...
    pip install pyinstaller
) else (
    echo [1/3] PyInstaller 已安装
)

echo.
echo [2/3] 清理旧的打包文件...
if exist "build" rmdir /s /q build
if exist "dist" rmdir /s /q dist

echo.
echo [3/3] 开始打包...
echo 这可能需要几分钟，请耐心等待...
echo.

REM 使用 spec 文件打包
pyinstaller build_exe.spec --clean

if errorlevel 1 (
    echo.
    echo ❌ 打包失败！请检查错误信息。
    pause
    exit /b 1
)

echo.
echo ========================================
echo   ✅ 打包成功！
echo ========================================
echo.
echo 可执行文件位置:
echo   dist\CSTAT_GUI.exe
echo.
echo 您可以:
echo   1. 直接双击 dist\CSTAT_GUI.exe 运行
echo   2. 将 CSTAT_GUI.exe 复制到任何位置使用
echo   3. 创建桌面快捷方式
echo.
pause
