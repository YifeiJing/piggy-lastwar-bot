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

.EXAMPLE
    .\reboot_lastwar_bot.ps1 -MainOnly
    Signals the running supervisor.py to restart only main.py -s without touching tg_gateway.py or alt_main.py.
#>
[CmdletBinding()]
param(
    [Alias('Bg')]
    [switch]$Background,
    [switch]$StopOnly,
    [switch]$MainOnly,
    [switch]$NoAutoStart,
    [switch]$NoSync,
    [string]$Reason = 'manual'
)

$ErrorActionPreference = 'Stop'

$RepoRoot = $PSScriptRoot
$PythonExe = Join-Path $RepoRoot 'venv\Scripts\python.exe'
$SupervisorScript = Join-Path $RepoRoot 'supervisor.py'
$SupervisorLogDir = Join-Path $RepoRoot 'logs'
$SupervisorLogPath = Join-Path $SupervisorLogDir 'supervisor.log'
$SupervisorLogMaxBytes = 5MB
$SupervisorLogBackupCount = 5
$SupervisorLogRetentionDays = 30

function Invoke-SupervisorLogHousekeeping {
    try {
        if (-not (Test-Path $SupervisorLogDir)) {
            return
        }
        if (Test-Path $SupervisorLogPath) {
            $item = Get-Item $SupervisorLogPath -ErrorAction SilentlyContinue
            if ($null -ne $item -and $item.Length -ge $SupervisorLogMaxBytes) {
                $oldest = "$SupervisorLogPath.$SupervisorLogBackupCount"
                if (Test-Path $oldest) {
                    Remove-Item $oldest -Force -ErrorAction SilentlyContinue
                }
                for ($i = $SupervisorLogBackupCount - 1; $i -ge 1; $i--) {
                    $src = "$SupervisorLogPath.$i"
                    $dst = "$SupervisorLogPath.$($i + 1)"
                    if (Test-Path $src) {
                        Move-Item $src $dst -Force -ErrorAction SilentlyContinue
                    }
                }
                Move-Item $SupervisorLogPath "$SupervisorLogPath.1" -Force -ErrorAction SilentlyContinue
            }
        }
        $cutoff = (Get-Date).AddDays(-$SupervisorLogRetentionDays)
        Get-ChildItem -Path $SupervisorLogDir -Filter 'supervisor.log.*' -File -ErrorAction SilentlyContinue |
            Where-Object { ($_.Name -match '^supervisor\.log\.\d+$') -and ($_.LastWriteTime -lt $cutoff) } |
            Remove-Item -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Warning "Failed supervisor log housekeeping: $_"
    }
}

$script:LogHousekeepingDone = $false

function Write-RebootLog {
    param([string]$Message)
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    $line = "[$ts] [reboot] $Message"
    Write-Host "[reboot] $Message"
    try {
        if (-not (Test-Path $SupervisorLogDir)) {
            New-Item -ItemType Directory -Path $SupervisorLogDir -Force | Out-Null
        }
        if (-not $script:LogHousekeepingDone) {
            Invoke-SupervisorLogHousekeeping
            $script:LogHousekeepingDone = $true
        }
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::AppendAllText($SupervisorLogPath, "$line$([Environment]::NewLine)", $utf8NoBom)
    } catch {
        Write-Warning "Failed to append reboot log to ${SupervisorLogPath}: $_"
    }
}

if (-not (Test-Path $PythonExe)) {
    throw "Python venv not found: $PythonExe"
}
if (-not (Test-Path $SupervisorScript)) {
    throw "supervisor.py not found: $SupervisorScript"
}

$RepoRootEscaped = "$([regex]::Escape($RepoRoot.TrimEnd('\', '/')))([\\/]|$)"
$SupervisorPattern = '(^|[\s"\\/])supervisor\.py($|[\s"])'
$ChildPattern = '(^|[\s"\\/])(tg_gateway|main|alt_main)\.py($|[\s"])'
$AllPattern = '(^|[\s"\\/])(supervisor|tg_gateway|main|alt_main)\.py($|[\s"])'

function Get-BotProcesses {
    param([string]$Pattern = $AllPattern)
    return @(
        Get-CimInstance Win32_Process | Where-Object {
            $_.Name -like 'python*' -and
            $_.CommandLine -and
            ($_.CommandLine -match $Pattern) -and
            (
                ($_.CommandLine -match $RepoRootEscaped) -or
                ($_.ExecutablePath -and ($_.ExecutablePath -match $RepoRootEscaped))
            )
        }
    )
}

function Stop-BotProcesses {
    param([string]$ModeLabel)
    $existing = Get-BotProcesses -Pattern $AllPattern
    if ($existing.Count -eq 0) {
        Write-RebootLog "No existing bot processes found (mode=$ModeLabel, reason=$Reason)."
        return
    }

    $supProcs = @($existing | Where-Object { $_.CommandLine -match $SupervisorPattern })
    $childProcs = @($existing | Where-Object { $_.CommandLine -match $ChildPattern })
    $supPids = ($supProcs | ForEach-Object { $_.ProcessId }) -join ','
    $childPids = ($childProcs | ForEach-Object { $_.ProcessId }) -join ','
    Write-RebootLog "Intentional stop of $($existing.Count) existing bot process(es) (mode=$ModeLabel, reason=$Reason, supervisor_pids=[$supPids], child_pids=[$childPids])."

    # Stop supervisor.py first so it does not respawn children.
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
        $leftPids = ($leftover | ForEach-Object { $_.ProcessId }) -join ','
        Write-RebootLog "ERROR: Failed to stop $($leftover.Count) leftover bot process(es) (pids=[$leftPids])."
        $leftover | Select-Object ProcessId, Name, CommandLine | Format-Table -AutoSize -Wrap
        throw "Failed to stop $($leftover.Count) leftover bot process(es)."
    }

    Write-RebootLog 'All old bot processes stopped cleanly.'
}

$ModeLabel = if ($MainOnly) { 'MainOnly' } elseif ($StopOnly) { 'StopOnly' } elseif ($Background) { 'Background' } else { 'Foreground' }

Push-Location $RepoRoot
try {
    if ($MainOnly) {
        $supProcs = Get-BotProcesses -Pattern $SupervisorPattern
        if ($supProcs.Count -eq 0) {
            throw 'supervisor.py is not running — cannot perform -MainOnly restart. Run without -MainOnly to start supervisor.'
        }
        if (-not (Test-Path $SupervisorLogDir)) {
            New-Item -ItemType Directory -Path $SupervisorLogDir -Force | Out-Null
        }
        $mainTriggerMode = if ($NoAutoStart) { 'main_paused' } else { 'main_start' }
        $mainTriggerPath = Join-Path $SupervisorLogDir '.reboot_main'
        $tmpTriggerPath = "$mainTriggerPath.tmp.$PID"
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($tmpTriggerPath, "$mainTriggerMode`n", $utf8NoBom)
        Move-Item -Path $tmpTriggerPath -Destination $mainTriggerPath -Force
        Write-RebootLog "Requested main-only restart via supervisor (.reboot_main=$mainTriggerMode, reason=$Reason)."

        Start-Sleep -Seconds 3
        $running = Get-BotProcesses -Pattern $AllPattern
        Write-Host "`n--- Running bot processes ---"
        $running | Select-Object ProcessId, CommandLine | Format-Table -AutoSize -Wrap
        if (Test-Path $SupervisorLogPath) {
            Write-Host '--- logs/supervisor.log (tail 10) ---'
            Get-Content $SupervisorLogPath -Tail 10 -Encoding UTF8
        }
        $botLog = Join-Path $RepoRoot 'logs\bot.log'
        if (Test-Path $botLog) {
            Write-Host '--- logs/bot.log (tail 10) ---'
            Get-Content $botLog -Tail 10 -Encoding UTF8
        }
        return
    }

    Stop-BotProcesses -ModeLabel $ModeLabel

    if ($StopOnly) {
        return
    }

    $SyncScript = Join-Path $RepoRoot 'tools\sync_settings_to_config.py'
    if (-not $NoSync -and (Test-Path $SyncScript)) {
        Write-RebootLog 'Syncing runtime settings JSON changes into config.py (unchanged config fields only)...'
        $prevEap = $ErrorActionPreference
        $syncOutput = @()
        $syncExit = 0
        try {
            $ErrorActionPreference = 'Continue'
            $syncOutput = & $PythonExe $SyncScript 2>&1
            $syncExit = $LASTEXITCODE
        } catch {
            $syncOutput = @("$_")
            $syncExit = 1
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($syncExit -ne 0) {
            $errText = ($syncOutput | Out-String).Trim()
            Write-RebootLog "WARNING: settings-to-config sync failed (exit=$syncExit): $errText"
            Write-Warning "settings-to-config sync failed (continuing restart): $errText"
        } else {
            foreach ($syncLine in $syncOutput) {
                $trimmed = "$syncLine".TrimEnd()
                if ($trimmed) {
                    Write-RebootLog $trimmed
                }
            }
        }
    }

    $supArgs = @('supervisor.py')
    if (-not $NoAutoStart) {
        $supArgs += '-s'
    }

    if ($Background) {
        Write-RebootLog "Launching in background: $PythonExe $($supArgs -join ' ') (reason=$Reason)"
        Start-Process -FilePath $PythonExe -ArgumentList $supArgs -WorkingDirectory $RepoRoot -WindowStyle Minimized | Out-Null
        Start-Sleep -Seconds 5

        $running = Get-BotProcesses -Pattern $AllPattern
        $newSupProcs = @($running | Where-Object { $_.CommandLine -match $SupervisorPattern })
        if ($newSupProcs.Count -eq 0) {
            Write-RebootLog "ERROR: Background launch failed — no supervisor.py process is alive after 5s (total_procs=$($running.Count))."
            throw 'Background launch failed: no supervisor.py process is alive after 5s.'
        }
        $newSupPids = ($newSupProcs | ForEach-Object { $_.ProcessId }) -join ','
        Write-RebootLog "Background launch verified (supervisor_pids=[$newSupPids], total_procs=$($running.Count))."

        Write-Host "`n--- Running bot processes ---"
        $running | Select-Object ProcessId, CommandLine | Format-Table -AutoSize -Wrap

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
        Write-RebootLog "Starting in foreground (Ctrl+C to stop): $PythonExe $($supArgs -join ' ') (reason=$Reason)"
        & $PythonExe @supArgs
    }
} finally {
    Pop-Location
}
