# Installation du reseau d'equipe sur le PC 1 (celui avec le GPU) - voir TEAM.md.
# A lancer UNE fois, par toi, devant le PC :  clic droit > Executer avec PowerShell
#   ou :  powershell -ExecutionPolicy Bypass -File talos2\tools\setup_pc1.ps1
# Le script demande les droits administrateur (fenetre Windows) et explique chaque etape avant de la faire.
#
# Ce qu'il fait :
#   1. installe Tailscale (winget, paquet officiel Tailscale.Tailscale) et ouvre la connexion a ton compte ;
#   2. installe et demarre le serveur OpenSSH de Windows, connexion PAR CLE uniquement (mot de passe refuse) ;
#   3. n'ouvre le port SSH (22) et le partage de fichiers (445) QU'AUX adresses Tailscale (100.64.0.0/10) ;
#   4. cree le dossier partage C:\talos_shared (checkpoints, videos, bench) pour ton seul compte.
# Ce qu'il ne fait pas : creer de compte, choisir de mot de passe, ajouter les cles des autres (etape 5 de TEAM.md).

$ErrorActionPreference = "Stop"
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "Droits administrateur necessaires : Windows va te demander l'autorisation." -ForegroundColor Yellow
    Start-Process powershell -Verb RunAs -ArgumentList "-NoExit -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit
}

function Step($n, $txt) { Write-Host "`n[$n] $txt" -ForegroundColor Cyan }
function Ask($q) { (Read-Host "$q (o/n)") -match '^[oOyY]' }
$TS = "100.64.0.0/10"

# 1. Tailscale
Step 1 "Tailscale"
$tsExe = "C:\Program Files\Tailscale\tailscale.exe"
if (-not (Test-Path $tsExe)) {
    if (Ask "Installer Tailscale (paquet officiel via winget) ?") {
        winget install --id Tailscale.Tailscale -e --accept-source-agreements --accept-package-agreements
    }
} else { Write-Host "deja installe" }
if (Test-Path $tsExe) {
    Write-Host "Connexion : une page s'ouvre, connecte-toi avec le compte d'equipe (a faire toi-meme)."
    & $tsExe up
    & $tsExe ip -4
}

# 2. Serveur SSH (cle uniquement)
Step 2 "Serveur OpenSSH (pour lancer les entrainements a distance)"
if (Ask "Installer/activer le serveur SSH, connexion par cle seulement ?") {
    $cap = Get-WindowsCapability -Online | Where-Object Name -like 'OpenSSH.Server*'
    if ($cap.State -ne 'Installed') { Add-WindowsCapability -Online -Name $cap.Name | Out-Null }
    Start-Service sshd
    Set-Service sshd -StartupType Automatic
    $cfg = "$env:ProgramData\ssh\sshd_config"
    $c = Get-Content $cfg
    $c = $c -replace '^#?\s*PasswordAuthentication\s+\S+', 'PasswordAuthentication no'
    $c = $c -replace '^#?\s*PubkeyAuthentication\s+\S+', 'PubkeyAuthentication yes'
    if (-not ($c -match '^PasswordAuthentication')) { $c = @('PasswordAuthentication no') + $c }
    Set-Content $cfg $c -Encoding ascii
    Restart-Service sshd
    Write-Host "SSH actif, mots de passe refuses. Cles autorisees : $env:ProgramData\ssh\administrators_authorized_keys"
    Write-Host "(ton compte est administrateur : c'est ce fichier-la que Windows lit, pas ~\.ssh\authorized_keys)"
}

# 3. Pare-feu : seulement le reseau Tailscale
Step 3 "Pare-feu : SSH et partage ouverts uniquement aux PC Tailscale"
foreach ($r in @(@{n="TALOS SSH (Tailscale)"; p=22}, @{n="TALOS partage (Tailscale)"; p=445})) {
    Get-NetFirewallRule -DisplayName $r.n -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $r.n -Direction Inbound -Protocol TCP -LocalPort $r.p -RemoteAddress $TS -Action Allow | Out-Null
}
Get-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -ErrorAction SilentlyContinue | Disable-NetFirewallRule
Write-Host "regles creees ; la regle OpenSSH ouverte a tous est desactivee"

# 4. Dossier partage
Step 4 "Dossier partage C:\talos_shared"
foreach ($d in "checkpoints", "videos", "bench", "cles_ssh") { New-Item -ItemType Directory -Force "C:\talos_shared\$d" | Out-Null }
if (-not (Get-SmbShare -Name talos_shared -ErrorAction SilentlyContinue)) {
    New-SmbShare -Name talos_shared -Path C:\talos_shared -FullAccess "$env:USERDOMAIN\$env:USERNAME" | Out-Null
}
Write-Host "partage \\$env:COMPUTERNAME\talos_shared (ton compte seulement pour l'instant)"

Write-Host "`nTermine. Teste avec :  powershell -ExecutionPolicy Bypass -File talos2\tools\test_reseau.ps1" -ForegroundColor Green
