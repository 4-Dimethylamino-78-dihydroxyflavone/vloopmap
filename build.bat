@echo off
setlocal
cd /d "%~dp0"

REM   build.bat            kernels, then the executable
REM   build.bat kernels    kernels only (kernels\loopmap.fatbin)
REM   cargo build --release --features vulkan    the executable with the Vulkan
REM                        backend as well (after the kernels are built)
REM
REM The kernels need the CUDA toolkit (nvcc) and MSVC at build time only. The
REM executable that comes out needs neither: it loads the fatbin it carries
REM through nvcuda.dll, which is part of the NVIDIA driver.

if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
if not exist "%CUDA_PATH%\bin\nvcc.exe" ( echo error: nvcc not found under %CUDA_PATH% ^(set CUDA_PATH^) & exit /b 1 )

where cl >nul 2>&1
if errorlevel 1 (
  set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
  for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
)
if not defined VSDIR if not exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" goto :havecl
if not defined VSDIR set "VSDIR=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
where cl >nul 2>&1
if errorlevel 1 call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
:havecl
where cl >nul 2>&1
if errorlevel 1 ( echo error: cl.exe not found ^(install the MSVC build tools^) & exit /b 1 )

echo === kernels\loopmap.fatbin (sm_80, sm_86, sm_89, and PTX for anything newer) ===
"%CUDA_PATH%\bin\nvcc.exe" -fatbin kernels\loopmap.cu -o kernels\loopmap.fatbin ^
  -O3 -std=c++17 -allow-unsupported-compiler ^
  -gencode arch=compute_80,code=sm_80 ^
  -gencode arch=compute_86,code=sm_86 ^
  -gencode arch=compute_89,code=sm_89 ^
  -gencode arch=compute_80,code=compute_80 ^
  -Xcompiler "/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
if errorlevel 1 ( echo === kernels FAILED === & exit /b 1 )
if /i "%~1"=="kernels" goto :done

echo === target\release\vloopmap.exe ===
cargo build --release
if errorlevel 1 ( echo === cargo FAILED === & exit /b 1 )
:done
endlocal
