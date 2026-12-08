$env:PYTHONUTF8='1'; Set-Location C:\gl\code_pc
$py='C:\Users\JAEHYUN\video-tools\venv\Scripts\python.exe'
foreach($pr in @(@(0,300,'p0'),@(300,600,'p1'))){
  $t0=Get-Date
  $p=Start-Process -FilePath $py -ArgumentList @('v03_03_render.py',"E:\gugak_tmp\v03_03\$($pr[2]).mkv",$pr[0],$pr[1]) -NoNewWindow -PassThru -RedirectStandardError "E:\gugak_tmp\v03_03\$($pr[2]).err"
  $p.PriorityClass='BelowNormal'; $p.WaitForExit()
  "$($pr[2]) exit $($p.ExitCode) $([int]((Get-Date)-$t0).TotalSeconds)s"
}
