# 即時顯示 RWF-2000 + UCF-Crime 雙人模型（5 個種子）訓練進度（每 3 秒更新，Ctrl+C 結束；只讀取，不影響訓練）
# 用法：powershell -NoExit -ExecutionPolicy Bypass -File STGCN\scripts\watch_training.ps1
param([string]$Tag = "rwfucf", [int]$Seeds = 5, [int]$MaxEpoch = 80, [int]$Patience = 20)
$ErrorActionPreference = "SilentlyContinue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $root "logs"
$host.UI.RawUI.WindowTitle = "訓練進度（$Tag）"

function Show-Bar([double]$ratio, [int]$width = 40) {
    $n = [math]::Max(0, [math]::Min($width, [int][math]::Round($ratio * $width)))
    return ("█" * $n) + ("░" * ($width - $n))
}

while ($true) {
    $lines = @()
    $lines += "  訓練進度：雙人互動模型（$Tag），$Seeds 個隨機種子    $(Get-Date -Format 'HH:mm:ss')"
    $lines += "  " + ("─" * 78)
    $finished = 0
    for ($s = 1; $s -le $Seeds; $s++) {
        $log = Join-Path $logs "train_pair_${Tag}_s$s.log"
        if (-not (Test-Path $log)) { $lines += ("  種子 {0}  {1}  等待中" -f $s, (Show-Bar 0)); continue }
        $text = Get-Content $log -Encoding UTF8
        $ep = @($text | Select-String -Pattern '^Epoch \[(\d+)/(\d+)\].*F1=([0-9.]+)')
        $done = $text | Select-String -Pattern 'Training finished\. Best epoch (\d+), score ([0-9.]+)'
        if ($done) {
            $finished++
            $m = $done.Matches[0]
            $lines += ("  種子 {0}  {1}  ✅ 完成  最佳 epoch {2}，驗證 F1 {3}" -f $s, (Show-Bar 1), $m.Groups[1].Value, $m.Groups[2].Value)
            continue
        }
        if ($ep.Count -eq 0) { $lines += ("  種子 {0}  {1}  載入資料中…" -f $s, (Show-Bar 0)); continue }
        $cur = [int]$ep[-1].Matches[0].Groups[1].Value
        $f1s = $ep | ForEach-Object { [double]$_.Matches[0].Groups[3].Value }
        $best = ($f1s | Measure-Object -Maximum).Maximum
        $bestEp = [array]::IndexOf([double[]]$f1s, $best) + 1
        $wait = $cur - $bestEp
        $lines += ("  種子 {0}  {1}  ⏳ epoch {2}/{3}  目前 F1 {4:N3}  最佳 {5:N3}（epoch {6}，已 {7}/{8} 輪未進步）" -f `
            $s, (Show-Bar ($cur / $MaxEpoch)), $cur, $MaxEpoch, $f1s[-1], $best, $bestEp, $wait, $Patience)
    }
    $lines += "  " + ("─" * 78)
    $lines += ("  整體  {0}  {1}/{2} 個種子完成" -f (Show-Bar ($finished / $Seeds)), $finished, $Seeds)
    $fusion = Join-Path $logs "fusion_eval_rwf_ucf.json"
    if (Test-Path $fusion) { $lines += "  ✅ 合併評估完成 → logs\fusion_eval_rwf_ucf.json" }
    elseif ($finished -eq $Seeds) { $lines += "  ⏳ 合併評估中…" }
    $lines += ""
    $lines += "  ※ 80 是上限：驗證分數連續 $Patience 輪沒進步就會提前停止（正常現象），保留最佳那一輪的模型"
    Clear-Host
    $lines | ForEach-Object { Write-Host $_ }
    Start-Sleep 3
}
