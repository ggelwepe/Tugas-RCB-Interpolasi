@echo off
REM Launcher for upscaling_demo.ipynb
REM Sets KMP_DUPLICATE_LIB_OK to resolve OpenMP runtime conflict
REM between conda MKL (numpy/scipy) and pip opencv-python.

set KMP_DUPLICATE_LIB_OK=TRUE

echo === Running upscaling_demo.ipynb ===
C:\Users\ardian\miniconda3\envs\citra\python.exe -m jupyter nbconvert --to notebook --execute upscaling_demo.ipynb --output upscaling_demo.ipynb --ExecutePreprocessor.timeout=7200

if %errorlevel% equ 0 (
    echo === Notebook executed successfully ===
) else (
    echo === Execution failed ===
)
pause
