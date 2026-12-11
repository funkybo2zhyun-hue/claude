# 하늘을 달리다 motion-graphics test runner (PC). Usage: powershell -File run_mg.ps1 -Base <dir> -Scripts <dir>
param([string]$Base, [string]$Scripts)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force -Path "$Base\blender","$Base\ae_out","$Base\out" | Out-Null
$blender = (Get-ChildItem 'C:\Program Files\Blender Foundation' -Recurse -Filter blender.exe -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1).FullName
"blender=$blender" | Out-File "$Base\run_log.txt"
$env:CYC_DEVICE = 'GPU'; $env:CYC_SAMPLES = '32'
$t0 = Get-Date
& $blender -b --factory-startup -P "$Scripts\haneul_bl.py" -- "$Base\blender" 2640 960 360 CYCLES clouds,road,streaks all *>> "$Base\blender_log.txt"
"blender done $((Get-Date)-$t0)" | Out-File -Append "$Base\run_log.txt"
# AE: build project headless, then aerender
$aeDir = (Get-ChildItem 'C:\Program Files\Adobe' -Directory -Filter 'Adobe After Effects*' | Sort-Object Name -Descending | Select-Object -First 1).FullName + '\Support Files'
[IO.File]::WriteAllText("$Scripts\haneul_ae_base.txt", ($Base -replace "\\","/"))
$t1 = Get-Date
$p = Start-Process -FilePath "$aeDir\AfterFX.exe" -ArgumentList '-noui','-r',"`"$Scripts\haneul_ae.jsx`"" -PassThru
$p | Wait-Process -Timeout 600 -ErrorAction SilentlyContinue
Get-Process AfterFX -ErrorAction SilentlyContinue | Stop-Process -Force
"ae build done $((Get-Date)-$t1)" | Out-File -Append "$Base\run_log.txt"
if (Test-Path "$Base\haneul_chorus_test.aep") {
  & "$aeDir\aerender.exe" -project "$Base\haneul_chorus_test.aep" *>> "$Base\aerender_log.txt"
  "aerender done $((Get-Date)-$t1)" | Out-File -Append "$Base\run_log.txt"
}
Get-Process aerender,AfterFX -ErrorAction SilentlyContinue | Stop-Process -Force
"ALL DONE" | Out-File -Append "$Base\run_log.txt"
