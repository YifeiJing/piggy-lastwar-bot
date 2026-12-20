<#
.SYNOPSIS
    Cleanly stop and restart piggy-lastwar-bot (supervisor.py -s) on Windows.

.EXAMPLE
    .\reboot_lastwar_bot.ps1
    Stops any running bot processes and starts supervisor.py -s in the current terminal (Ctrl+C to stop).

.EXAMPLE
    .\reboot_lastwar_bot.ps1 -Background
    Stops any running bot processes, starts supervisor.py -s in a detached minimized window, and verifies startup logs.

.EXAMPLE
    .\reboot_lastwar_bot.ps1 -StopOnly
    Stops all running supervisor.py / main.py / alt_main.py processes without restarting.
#>
[CmdletBinding()]
param(
    [Alias('Bg')]
    [switch]$Background,
    [switch]$StopOnly,
    [switch]$NoAutoStart
)

$ErrorActionPreference = 'Stop'

$RepoRoot = $PSScriptRoot
$PythonExe = Join-Path $RepoRoot 'venv\Scripts\python.exe'
$SupervisorScript = Join-Path $RepoRoot 'supervisor.py'

if (-not (Test-Path $PythonExe)) {
    throw "Python venv not found: $PythonExe"
}
if (-not (Test-Path $SupervisorScript)) {
    throw "supervisor.py not found: $SupervisorScript"
}

$SupervisorPattern = '(^|[\s"\\/])supervisor\.py($|[\s"])'
$ChildPattern = '(^|[\s"\\/])(main|alt_main)\.py($|[\s"])'
$AllPattern = '(^|[\s"\\/])(supervisor|main|alt_main)\.py($|[\s"])'

function Get-BotProcesses {
    param([string]$Pattern = $AllPattern)
    return @(
        Get-CimInstance Win32_Process | Where-Object {
            $_.Name -like 'python*' -and $_.CommandLine -and ($_.CommandLine -match $Pattern)
        }
    )
}

function Stop-BotProcesses {
    $existing = Get-BotProcesses -Pattern $AllPattern
    if ($existing.Count -eq 0) {
        Write-Host '[reboot] No existing bot processes found.'
        return
    }

    Write-Host "[reboot] Stopping $($existing.Count) existing bot process(es)..."

    # Stop supervisor.py first so it does not respawn children.
    $supProcs = Get-BotProcesses -Pattern $SupervisorPattern
    foreach ($p in $supProcs) {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
    if ($supProcs.Count -gt 0) {
        Start-Sleep -Seconds 1
    }

    # Stop any remaining main.py / alt_main.py processes.
    $childProcs = Get-BotProcesses -Pattern $ChildPattern
    foreach ($p in $childProcs) {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }

    # Wait briefly for processes to exit cleanly.
    $deadline = (Get-Date).AddSeconds(5)
    do {
        $leftover = Get-BotProcesses -Pattern $AllPattern
        if ($leftover.Count -eq 0) {
            break
        }
        Start-Sleep -Milliseconds 300
    } while ((Get-Date) -lt $deadline)

    $leftover = Get-BotProcesses -Pattern $AllPattern
    if ($leftover.Count -gt 0) {
        $leftover | Select-Object ProcessId, Name, CommandLine | Format-Table -AutoSize -Wrap
        throw "Failed to stop $($leftover.Count) leftover bot process(es)."
    }

    Write-Host '[reboot] All old bot processes stopped cleanly.'
}

Push-Location $RepoRoot
try {
    Stop-BotProcesses

    if ($StopOnly) {
        return
    }

    $supArgs = @('supervisor.py')
    if (-not $NoAutoStart) {
        $supArgs += '-s'
    }

    if ($Background) {
        Write-Host "[reboot] Launching in background: $PythonExe $($supArgs -join ' ')"
        Start-Process -FilePath $PythonExe -ArgumentList $supArgs -WorkingDirectory $RepoRoot -WindowStyle Minimized | Out-Null
        Start-Sleep -Seconds 5

        Write-Host "`n--- Running bot processes ---"
        Get-BotProcesses -Pattern $AllPattern | Select-Object ProcessId, CommandLine | Format-Table -AutoSize -Wrap

        $botLog = Join-Path $RepoRoot 'logs\bot.log'
        if (Test-Path $botLog) {
            Write-Host '--- logs/bot.log (tail 10) ---'
            Get-Content $botLog -Tail 10 -Encoding UTF8
        }
        $altLog = Join-Path $RepoRoot 'logs_alt\alt_bot.log'
        if (Test-Path $altLog) {
            Write-Host '--- logs_alt/alt_bot.log (tail 10) ---'
            Get-Content $altLog -Tail 10 -Encoding UTF8
        }
    } else {
        Write-Host "[reboot] Starting in foreground (Ctrl+C to stop): $PythonExe $($supArgs -join ' ')"
        & $PythonExe @supArgs
    }
} finally {
    Pop-Location
}
