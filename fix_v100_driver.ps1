# fix_v100_driver.ps1 - 热绑定/重装 Driver Store 中已有的 NVIDIA 驱动到 Tesla V100
# 适用现象：设备管理器中 V100 变成“3D 视频控制器”（未绑定驱动）、Code 10 或驱动丢失。
# 本脚本不会修改或下载驱动，只把本机 Driver Store 已有的 nv_dispwi.inf 重新绑定到设备。

$ErrorActionPreference = 'Continue'

function Show-NvidiaDevices($title) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    $devs = Get-PnpDevice | Where-Object { $_.InstanceId -like '*VEN_10DE*' }
    if (-not $devs) {
        Write-Host "未在 PCI 总线上找到 NVIDIA (VEN_10DE) 设备！请检查硬件/供电/PCIe 连接。" -ForegroundColor Red
        return @()
    }
    foreach ($d in $devs) {
        $drv = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_DriverVersion' -ErrorAction SilentlyContinue).Data
        $inf = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_DriverInfPath' -ErrorAction SilentlyContinue).Data
        $code = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName 'DEVPKEY_Device_ProblemCode' -ErrorAction SilentlyContinue).Data
        Write-Host ("  [{0}] {1} | Class={2} | ProblemCode={3} | Drv={4} | INF={5}`n      {6}" -f `
            $d.Status, $d.FriendlyName, $d.Class, $code, $drv, $inf, $d.InstanceId)
    }
    return @($devs)
}

$null = Show-NvidiaDevices "绑定前状态"

# 1. 在 Driver Store 里定位 nv_dispwi.inf（若有多个版本目录，取修改时间最新的）
$infDirs = Get-ChildItem "C:\Windows\System32\DriverStore\FileRepository\nv_dispwi.inf_amd64_*" -Directory -ErrorAction SilentlyContinue |
           Sort-Object LastWriteTime -Descending
if (-not $infDirs) {
    Write-Host "`n未在 Driver Store 找到 nv_dispwi.inf，请先用官方安装包安装一次驱动（让它进 Driver Store）。" -ForegroundColor Red
    exit 1
}
$inf = Join-Path $infDirs[0].FullName "nv_dispwi.inf"
Write-Host "`n使用驱动 INF: $inf" -ForegroundColor Yellow

# 2. 安装驱动包并应用到匹配设备，再扫描总线
Write-Host "`n--- 执行 pnputil /add-driver /install ---"
& pnputil.exe /add-driver "$inf" /install

Write-Host "`n--- 执行 pnputil /scan-devices ---"
& pnputil.exe /scan-devices

# 3. 轮询等待驱动绑定完成（最多 60 秒）
$deadline = (Get-Date).AddSeconds(60)
$allOk = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 5
    $devs = @(Get-PnpDevice | Where-Object { $_.InstanceId -like '*VEN_10DE*' })
    $okList = @($devs | Where-Object { $_.Status -eq 'OK' -and $_.Class -eq 'Display' })
    if ($devs.Count -gt 0 -and $okList.Count -eq $devs.Count) {
        $allOk = $true
        break
    }
}
Start-Sleep -Seconds 5
$null = Show-NvidiaDevices "绑定后状态"

# 4. 用 CUDA Driver API 实测能否枚举设备
$cuCode = @"
using System;
using System.Runtime.InteropServices;
public static class NvCudaCheck {
    [DllImport("nvcuda.dll")] public static extern int cuInit(uint flags);
    [DllImport("nvcuda.dll")] public static extern int cuDeviceGetCount(out int count);
}
"@
try {
    Add-Type -TypeDefinition $cuCode -ErrorAction Stop
    $rcInit = [NvCudaCheck]::cuInit(0)
    $cnt = 0
    $rcCnt = [NvCudaCheck]::cuDeviceGetCount([ref]$cnt)
    Write-Host "`nCUDA Driver API 检测: cuInit=$rcInit, cuDeviceGetCount=$rcCnt, 识别到 GPU 数量=$cnt" -ForegroundColor $(if ($rcInit -eq 0 -and $cnt -gt 0) { 'Green' } else { 'Yellow' })
} catch {
    Write-Host "`nCUDA Driver API 检测异常（nvcuda.dll 未加载）: $($_.Exception.Message)" -ForegroundColor Yellow
}

if ($allOk) {
    Write-Host "`n[成功] 驱动已绑定且设备状态正常，可以直接启动模型服务。" -ForegroundColor Green
    exit 0
} else {
    Write-Host "`n[未完全恢复] 驱动热绑定后仍有设备未就绪。建议完全断电（拔电源 10~20 秒）后再开机。" -ForegroundColor Red
    exit 2
}
