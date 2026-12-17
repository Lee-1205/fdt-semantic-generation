$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$py=Join-Path $root '.venv\Scripts\python.exe'
$owner=Join-Path $PSScriptRoot 'supervise_ed_v1343_gpu.py'
$out=Join-Path $root 'runs\ed_v1343_dec17'
$plan=Join-Path $out 'plan.json'
function Get-StudyNative {
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
    Where-Object { $_.CommandLine -match '(?i)^(?:(?!\.py\b).)*\b(?:run|supervise)_ed_v1343_gpu\.py\b' -or ($seen -and $seen.ContainsKey([string]$_.ProcessId)) } |
    Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine,ExecutablePath
}
$seen=@{}
if (@(Get-StudyNative).Count -gt 0) { throw "duplicate" }
$hash=& $py -B -X utf8 scripts\prepare_ed_v1343.py seal
if ($LASTEXITCODE -ne 0 -or $hash -cne (Get-FileHash -LiteralPath $plan).Hash.ToLowerInvariant()) {throw "seal"}
$env:FDT_ED_V1343_PLAN=$hash
$records=@()
$proc=Start-Process -FilePath $py -ArgumentList @('-B','-X','utf8',$owner,'--plan',$plan) -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput "$out\supervisor.stdout.log" -RedirectStandardError "$out\supervisor.stderr.log" -PassThru
try {
    $nativeProc=[System.Diagnostics.Process]::GetProcessById($proc.Id)
    $handle=$nativeProc.Handle
    while (-not $proc.HasExited) {
        foreach($item in @(Get-StudyNative)) {
            $key=[string]$item.ProcessId
            if ($item.CommandLine -and $item.ExecutablePath -and -not $seen.ContainsKey($key)) { $seen[$key]=$item }
        }
        $progress=$null
        if (Test-Path -LiteralPath "$out\progress.json") { $progress=Get-Content -LiteralPath "$out\progress.json" -Raw | ConvertFrom-Json }
        $durable=$null
        if (Test-Path -LiteralPath "$out\latest.json") { $durable=(Get-Content -LiteralPath "$out\latest.json" -Raw | ConvertFrom-Json).updates }
        $records+=@{time=(Get-Date -Format o);count=$seen.Count;progress=$progress;durable=$durable}
        Start-Sleep -Milliseconds 300
    }
} catch {
    if (-not $proc.HasExited) { New-Item -ItemType File -Path "$out\STOP" -ErrorAction SilentlyContinue | Out-Null }
    Write-Warning $_
}
if (-not $proc.WaitForExit(900000)) {throw 'UNCONFIRMED'}
$proc.Refresh()
$ownerStatus=$proc.ExitCode
if ($nativeProc -and $nativeProc.WaitForExit(1000)) { $ownerStatus=$nativeProc.ExitCode }
$remaining=@(Get-StudyNative)
$end=Get-Content -LiteralPath "$out\final_status.json" -Raw | ConvertFrom-Json
$evidence=@{sha=$hash;ownerProxy=$proc.Id;ownerExit=$ownerStatus;seen=$seen;records=$records;remaining=$remaining;time=(Get-Date -Format o)}
$evidence | ConvertTo-Json -Depth 10 | Out-File -LiteralPath "$out\root_terminal_native.json" -Encoding utf8 -NoClobber
$seen.Values | Select-Object ProcessId,ParentProcessId,CreationDate
Write-Output @($end.status,$end.exit_code,$ownerStatus,$remaining.Count)
if ($remaining.Count -or $end.status -ne 'COMPLETE' -or $ownerStatus -ne 0 -or -not $end.exit.all_owned_processes_gone -or $seen.Count -ne 4) {throw 'verify actual tree'}

