# Registers HelpDesk to auto-start at boot — uvicorn + bot via a
# scheduled task, cloudflared via its own service installer.
# Run once as Administrator:
#   powershell -ExecutionPolicy Bypass -File deploy\windows\install-services.ps1

$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$bat  = Join-Path $repo "deploy\windows\start-helpdesk.bat"

$action  = New-ScheduledTaskAction -Execute "cmd.exe" `
    -Argument "/c `"$bat`"" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName "HelpDesk" -Action $action `
    -Trigger $trigger -Settings $settings -Force `
    -Description "uvicorn :8300 + telegram bot"

# cloudflared: named tunnel must exist first
#   cloudflared tunnel login
#   cloudflared tunnel create helpdesk
#   config.yml at %USERPROFILE%\.cloudflared\config.yml:
#     tunnel: <id>
#     credentials-file: <path>\<id>.json
#     ingress:
#       - hostname: house.agentmonger.com
#         service: http://localhost:8300
#       - service: http_status:404
#   cloudflared tunnel route dns helpdesk house.agentmonger.com
cloudflared service install
