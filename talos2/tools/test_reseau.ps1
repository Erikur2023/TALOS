# Test du reseau d'equipe (sans droits administrateur, ne modifie rien).
# Usage :  powershell -ExecutionPolicy Bypass -File talos2\tools\test_reseau.ps1
function Check($ok, $txt, $hint) {
    if ($ok) { Write-Host "  OK   $txt" -ForegroundColor Green }
    else { Write-Host "  NON  $txt" -ForegroundColor Red; if ($hint) { Write-Host "       -> $hint" } }
}
$tsExe = "C:\Program Files\Tailscale\tailscale.exe"
Write-Host "Reseau d'equipe TALOS - $env:COMPUTERNAME`n"

Check (Test-Path $tsExe) "Tailscale installe" "lancer talos2\tools\setup_pc1.ps1 (PC 1) ou installer depuis tailscale.com"
if (Test-Path $tsExe) {
    $ip = (& $tsExe ip -4 2>$null) | Select-Object -First 1
    Check ([bool]$ip) "connecte a Tailscale : $ip" "lancer : & '$tsExe' up"
    Write-Host "`n  PC du reseau :"
    & $tsExe status 2>$null | ForEach-Object { "    $_" }
    $peers = (& $tsExe status --json 2>$null | ConvertFrom-Json).Peer.PSObject.Properties.Value
    foreach ($p in $peers) {
        $pip = $p.TailscaleIPs | Where-Object { $_ -like '100.*' } | Select-Object -First 1
        $r = & $tsExe ping --c 1 $pip 2>$null
        Check ($LASTEXITCODE -eq 0) ("joignable : " + $p.HostName + " ($pip)") "PC eteint, pas connecte, ou Wi-Fi qui bloque (essayer un partage 4G)"
    }
}
$sshd = Get-Service sshd -ErrorAction SilentlyContinue
Check ($sshd -and $sshd.Status -eq 'Running') "serveur SSH actif (PC 1 uniquement)" "normal sur les PC 2-4"
Check (Test-Path C:\talos_shared) "dossier C:\talos_shared present (PC 1 uniquement)" "normal sur les PC 2-4"
Check ([bool](Get-Command ssh -ErrorAction SilentlyContinue)) "client ssh disponible" ""
Write-Host "`nDepuis un autre PC :  ssh <ton_utilisateur>@<ip Tailscale du PC 1>   et   \\<ip Tailscale du PC 1>\talos_shared"
