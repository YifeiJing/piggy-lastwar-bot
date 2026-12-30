---
name: reboot_lastwar_bot
description: >-
  Restart the piggy-lastwar-bot process supervisor (supervisor.py -s) cleanly on Windows,
  stopping any existing supervisor/main/alt_main processes across sessions, launching a new
  persistent daemon, and verifying startup logs. Use when the user invokes /reboot_lastwar_bot
  or asks to restart the Last War bot supervisor.
---

# Reboot Last War Bot (`supervisor.py -s`)

Cleanly restart `supervisor.py -s` (which supervises `main.py -s` and, when configured, `alt_main.py`) in this workspace.

## Prerequisites & Notes

- Shell is **Windows PowerShell 5.1**: use `;` (not `&&`) to chain commands.
- Reuse `.\reboot_lastwar_bot.ps1 -StopOnly` for process cleanup, but **do NOT** use `-Background` inside a non-daemon `run_command` call — on Windows, non-daemon `run_command` exits reap child processes via Job Objects. Always launch `supervisor.py -s` with `run_command(..., IsDaemon=true)`.
- Never stage, commit, or push files as part of this skill.

## Steps

### 1. Stop any supervisor daemon owned by this conversation

1. Call `manage_task` with `Action: "list"`.
2. If any running task is executing `supervisor.py`, stop it with `manage_task(Action="kill", TaskId=...)`.

### 2. Stop any remaining bot processes across all sessions/terminals

Run the workspace script with `-StopOnly -Reason "agent reboot_lastwar_bot"` (writes an intentional-stop marker with PIDs to `logs/supervisor.log`, stops `supervisor.py` first, then any leftover `main.py` / `alt_main.py`, and verifies zero leftovers):

```powershell
.\reboot_lastwar_bot.ps1 -StopOnly -Reason "agent reboot_lastwar_bot"
```

### 3. Sync runtime settings JSON changes into `config.py`

After stopping old processes (so no running bot writes `settings_*.json` concurrently), run the 3-way config sync script. It checks each field in `logs/settings_<user_id>.json` and `logs_alt/alt_settings.json` against `config_baseline`: if `config.py` has **not** changed from baseline while the settings JSON **has** changed (e.g., via Telegram), it surgically syncs that field into `config.py` (preserving comments and formatting) and refreshes `config_baseline`; any field manually edited in `config.py` is left untouched:

```powershell
.\venv\Scripts\python.exe tools\sync_settings_to_config.py
```

### 4. Start `supervisor.py -s` as a daemon

Invoke `run_command` with `IsDaemon: true` and `WaitMsBeforeAsync: 6000`:

```powershell
.\venv\Scripts\python.exe supervisor.py -s
```

### 5. Verify processes and startup logs

Run a verification check to confirm child processes are alive and inspect the latest UTF-8 log lines:

```powershell
Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match '(^|[\s"\\/])(supervisor|main|alt_main)\.py($|[\s"])' } | Select-Object ProcessId, CommandLine | Format-Table -AutoSize -Wrap
Write-Output "--- logs/supervisor.log ---"
if (Test-Path logs\supervisor.log) { Get-Content logs\supervisor.log -Tail 12 -Encoding UTF8 }
Write-Output "--- logs/bot.log ---"
if (Test-Path logs\bot.log) { Get-Content logs\bot.log -Tail 12 -Encoding UTF8 }
Write-Output "--- logs_alt/alt_bot.log ---"
if (Test-Path logs_alt\alt_bot.log) { Get-Content logs_alt\alt_bot.log -Tail 12 -Encoding UTF8 }
```

### 6. Report to the user

Summarize concisely:
- Whether old processes were cleanly stopped with no leftovers.
- Which settings fields (if any) were synced from `logs/settings_*.json` / `logs_alt/alt_settings.json` into `config.py`.
- That `supervisor.py -s` is running as a background daemon, with `main.py -s` (and `alt_main.py` if configured) active.
- Key startup status observed in `logs/supervisor.log`, `logs/bot.log` (and `logs_alt/alt_bot.log` if present), highlighting any connection or startup errors immediately.

## Handling `supervisor.py` Daemon Exit Notifications (Agent Watchdog)

When an agent is running `supervisor.py -s` as a background daemon (`IsDaemon: true`) and receives a notification that the daemon task has exited:

1. **Check `logs/supervisor.log` and running processes** before taking any action:
   - Inspect the last ~20 lines of `logs/supervisor.log` and check if any `supervisor.py` process is currently running.
2. **Intentional stop/restart (do NOT restart)**:
   - If `logs/supervisor.log` has a recent `[reboot] Intentional stop ...` entry matching the exit timestamp/PID, **or** a newer `supervisor.py` process is already running, the exit was an intentional restart/stop (e.g., by the user or another session). Do **not** kill or restart the new supervisor; optionally note it briefly if relevant.
3. **Unexpected crash (investigate & restart)**:
   - If there is **no** matching `[reboot]` entry and no `supervisor.py` process is running, treat it as an unexpected crash:
     1. Inspect `logs/supervisor.log`, the exited daemon task log, `logs/bot.log`, and `logs_alt/alt_bot.log` to identify the root cause.
     2. Report the root cause clearly to the user.
     3. Cleanly restart `supervisor.py -s` following Steps 1–5 above (with `-Reason "agent crash recovery"`).
