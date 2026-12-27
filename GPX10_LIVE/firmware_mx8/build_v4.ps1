<#
.SYNOPSIS
  Build GPX10PRO v4 pure-C firmware (v4_mlp_dsp40 + db4 N=32 EMG + realistic N,1 noise + safe N,0 boot default).
  Does NOT overwrite the tested v1 MX8 binary (UNIFIED_DASHBOARD/firmware/gpx10_ecg_demo.*).
#>
$ErrorActionPreference = "Stop"

$Here     = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $Here "..\..")
$OutDir   = Join-Path $RepoRoot "UNIFIED_DASHBOARD\firmware"
$BuildDir = Join-Path $Here "build_v4"

$SdkRoot  = "C:/AmbientScientific/setup/chip/fw"
$GccBin   = "C:\xPacks\@xpack-dev-tools\arm-none-eabi-gcc\9.2.1-1.1.1\.content\bin"
$CC       = Join-Path $GccBin "arm-none-eabi-gcc.exe"
$OBJCOPY  = Join-Path $GccBin "arm-none-eabi-objcopy.exe"
$SIZE     = Join-Path $GccBin "arm-none-eabi-size.exe"

if (-not (Test-Path $CC)) { throw "arm-none-eabi-gcc not found at $CC" }
if (-not (Test-Path "$SdkRoot/ldscript.ld")) { throw "SDK linker script not found at $SdkRoot/ldscript.ld" }

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir   | Out-Null

$IncFlags = @(
    "-I$($Here.Replace('\','/'))/inc",
    "-I$SdkRoot/startup/inc",
    "-I$SdkRoot/common/inc",
    "-I$SdkRoot/drivers/GPX10PRO_CPU_Drivers/hal/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/ai-core/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/fft/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/gpio/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/i2c/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/low_power/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/sar-adc/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/tmbuffer/inc",
    "-I$SdkRoot/drivers/GPX10PRO_SOC_Drivers/uart/inc",
    "-I$SdkRoot/drivers/Peripheral_Device_Drivers/i2c_mc3419/inc",
    "-I$SdkRoot/drivers/Peripheral_Device_Drivers/trace/inc",
    "-I$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1",
    "-I$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/include",
    "-I$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/portable/GCC/ARM_CM4F"
)

$CommonFlags = @(
    "-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16",
    "-O2", "-fmessage-length=0", "-fsigned-char",
    "-ffunction-sections", "-fdata-sections", "-g3",
    "-DTRACE_ON", "-DUSE_V4_MODEL=1", "-DUSE_DB4_FAST=1", "-DMX8_SELFTEST=0"
)

# Application sources (EXCLUDE mx8_noise_classifier.c and gc_driver_rt.c)
$AppSrc = @(
    "src/main.c",
    "src/ecg_hardware_io.c",
    "src/ecg_filter_chain.c",
    "src/ecg_wavelet_emg.c",
    "src/ecg_test_noise.c",
    "src/closed_loop_ai.c",
    "src/dsp_biquad_q15.c",
    "src/v4_mlp_classifier.c"
) | ForEach-Object { Join-Path $Here $_ }

# SDK sources (matched to Eclipse Debug/sources.mk)
$SdkSrc = @(
    "$SdkRoot/drivers/GPX10PRO_SOC_Drivers/ai-core/src/ai_core.c",
    "$SdkRoot/drivers/GPX10PRO_SOC_Drivers/gpio/src/gpio.c",
    "$SdkRoot/drivers/GPX10PRO_SOC_Drivers/i2c/src/i2c.c",
    "$SdkRoot/drivers/Peripheral_Device_Drivers/i2c_mc3419/src/i2c_mc3419.c",
    "$SdkRoot/drivers/GPX10PRO_SOC_Drivers/tmbuffer/src/tm_buffer.c",
    "$SdkRoot/drivers/Peripheral_Device_Drivers/trace/src/trace.c",
    "$SdkRoot/drivers/GPX10PRO_SOC_Drivers/uart/src/uart.c",
    "$SdkRoot/startup/src/sys_clk.c",
    "$SdkRoot/startup/src/system_ambs_m4fxx.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/portable/GCC/ARM_CM4F/port.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/portable/MemMang/heap_4.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/croutine.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/event_groups.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/hook.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/list.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/queue.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/stream_buffer.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/tasks.c",
    "$SdkRoot/middleware/FreeRTOS_10.2.1/FreeRTOS-Kernel-10.2.1/timers.c"
)

$AsmSrc = @("$SdkRoot/startup/src/startup_ambs_m4fxx.S")

$Objs = @()
$idx = 0
foreach ($src in $AppSrc) {
    $name = [IO.Path]::GetFileNameWithoutExtension($src)
    $obj = Join-Path $BuildDir ("app_{0}_{1}.o" -f $idx, $name)
    Write-Host "CC [app] $name.c"
    & $CC @CommonFlags @IncFlags "-std=gnu99" "-Wall" "-Wextra" "-Wno-unused-parameter" "-c" $src "-o" $obj
    if ($LASTEXITCODE -ne 0) { throw "Compile failed: $src" }
    $Objs += $obj
    $idx++
}
foreach ($src in $SdkSrc) {
    $name = [IO.Path]::GetFileNameWithoutExtension($src)
    $obj = Join-Path $BuildDir ("sdk_{0}_{1}.o" -f $idx, $name)
    Write-Host "CC [sdk] $name.c"
    & $CC @CommonFlags @IncFlags "-std=gnu99" "-c" $src "-o" $obj
    if ($LASTEXITCODE -ne 0) { throw "Compile failed: $src" }
    $Objs += $obj
    $idx++
}
foreach ($src in $AsmSrc) {
    $name = [IO.Path]::GetFileNameWithoutExtension($src)
    $obj = Join-Path $BuildDir ("asm_{0}_{1}.o" -f $idx, $name)
    Write-Host "AS [sdk] $name.S"
    & $CC @CommonFlags @IncFlags "-x" "assembler-with-cpp" "-c" $src "-o" $obj
    if ($LASTEXITCODE -ne 0) { throw "Assemble failed: $src" }
    $Objs += $obj
    $idx++
}

$Elf = Join-Path $OutDir "gpx10_ecg_v4.elf"
$Bin = Join-Path $OutDir "gpx10_ecg_v4.bin"
$Map = Join-Path $BuildDir "gpx10_ecg_v4.map"
$Meta = Join-Path $OutDir "gpx10_ecg_v4.json"

Write-Host "LD gpx10_ecg_v4.elf"
$LinkArgs = @(
    "-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16",
    "-O2", "-fmessage-length=0", "-fsigned-char",
    "-ffunction-sections", "-fdata-sections", "-g3",
    "-T", "$SdkRoot/ldscript.ld",
    "-Xlinker", "--gc-sections",
    "-Wl,-Map,$($Map.Replace('\','/'))",
    "--specs=nano.specs", "-u", "_printf_float", "-u", "_scanf_float",
    "--specs=nosys.specs", "-u", "_vprintf_float",
    "-o", $Elf
) + $Objs + @("-lm")

& $CC @LinkArgs
if ($LASTEXITCODE -ne 0) { throw "Link failed" }

& $OBJCOPY -O binary $Elf $Bin
if ($LASTEXITCODE -ne 0) { throw "objcopy failed" }

Write-Host ""
& $SIZE --format=berkeley $Elf

# Extract SP (word 0) and PC/Reset_Handler (word 1) from vector table in .bin
$bytes = [IO.File]::ReadAllBytes($Bin)
$sp = [BitConverter]::ToUInt32($bytes, 0)
$pc = [BitConverter]::ToUInt32($bytes, 4)
$built = Get-Date -Format "yyyy-MM-dd HH:mm"

$metaObj = [ordered]@{
    sp     = ("0x{0:X8}" -f $sp)
    pc     = ("0x{0:X8}" -f $pc)
    built  = $built
    model  = "v4_mlp_dsp40"
    notes  = "Pure Cortex-M4F v4_mlp_dsp40 (exact 384-pt rFFT + db4 DWT + 40->64->32->4 MLP, 0 dropped samples) + fast db4 N=32 H=8 EMG (125 ms delay) + realistic N,1 test noise (persistent 50 Hz PLI, random BW/EMG/MA, safe N,0 boot default), 128 Hz, 9600 baud"
    source = "GPX10_LIVE/firmware_mx8 (build: GPX10_LIVE/firmware_mx8/build_v4.ps1)"
}
$jsonText = $metaObj | ConvertTo-Json
[System.IO.File]::WriteAllText($Meta, $jsonText, (New-Object System.Text.UTF8Encoding($false)))
Write-Host ""
Write-Host ("Built OK: {0}" -f $Elf)
Write-Host ("Vector  : sp={0}, pc={1}" -f $metaObj.sp, $metaObj.pc)
