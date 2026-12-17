# Run this in an elevated PowerShell on Windows. It publishes the loopback
# service on a LAN address. Docker stays bound to 127.0.0.1:8765.
# Set MOON_LAN_IP and MOON_LAN_SUBNET, or put them in the repository .env file.

$envFile = Join-Path $PSScriptRoot "..\.env"
if (Test-Path $envFile) {
  Get-Content $envFile | ForEach-Object {
    if ($_ -match '^\s*#' -or $_ -notmatch '=') { return }
    $name, $value = $_.Split('=', 2)
    if (-not (Test-Path "env:$($name.Trim())")) {
      Set-Item "env:$($name.Trim())" $value.Trim()
    }
  }
}
$ip = $env:MOON_LAN_IP
$subnet = $env:MOON_LAN_SUBNET
if (-not $ip -or -not $subnet) {
  throw "Set MOON_LAN_IP and MOON_LAN_SUBNET."
}

netsh interface portproxy add v4tov4 listenaddress=$ip listenport=8765 connectaddress=127.0.0.1 connectport=8765
New-NetFirewallRule -DisplayName "Moon Transcribe LAN" -Direction Inbound -Action Allow -Protocol TCP -LocalAddress $ip -LocalPort 8765 -RemoteAddress $subnet -Profile Private
netsh interface portproxy show v4tov4
