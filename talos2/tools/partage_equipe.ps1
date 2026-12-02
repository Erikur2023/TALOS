# Ouvre le partage C:\talos_shared aux coequipiers, via un compte local dedie (sans droits administrateur).
# A lancer par toi, en administrateur :  powershell -ExecutionPolicy Bypass -File talos2\tools\partage_equipe.ps1
# Ce qu'il fait :
#   1. cree le compte local "talos_equipe" (utilisateur standard) avec le mot de passe que TU tapes ;
#   2. donne a ce compte la modification du partage \\<PC>\talos_shared et du dossier C:\talos_shared, rien d'autre ;
#   3. ouvre le port 445 (partage) aux seules adresses Tailscale (100.64.0.0/10).
# Les coequipiers se connectent ensuite avec :  <NOM_DU_PC>\talos_equipe  +  ce mot de passe.
$ErrorActionPreference = "Stop"
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "Droits administrateur necessaires : Windows va te demander l'autorisation." -ForegroundColor Yellow
    Start-Process powershell -Verb RunAs -ArgumentList "-NoExit -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    exit
}
$user = "talos_equipe"
$dir = "C:\talos_shared"
foreach ($d in "checkpoints", "videos", "bench") { New-Item -ItemType Directory -Force "$dir\$d" | Out-Null }

Write-Host "`n[1] Compte local $user (utilisateur standard)" -ForegroundColor Cyan
$pw = Read-Host "Mot de passe a donner aux coequipiers (12 caracteres ou plus)" -AsSecureString
if (Get-LocalUser -Name $user -ErrorAction SilentlyContinue) {
    Set-LocalUser -Name $user -Password $pw
    Write-Host "compte existant : mot de passe mis a jour"
} else {
    New-LocalUser -Name $user -Password $pw -FullName "Equipe TALOS (partage)" -Description "Acces au partage talos_shared" `
        -PasswordNeverExpires -UserMayNotChangePassword | Out-Null
    Write-Host "compte cree"
}

Write-Host "`n[2] Droits : partage + dossier $dir uniquement" -ForegroundColor Cyan
if (-not (Get-SmbShare -Name talos_shared -ErrorAction SilentlyContinue)) {
    New-SmbShare -Name talos_shared -Path $dir -FullAccess "$env:USERDOMAIN\$env:USERNAME" | Out-Null
}
Grant-SmbShareAccess -Name talos_shared -AccountName "$env:COMPUTERNAME\$user" -AccessRight Change -Force | Out-Null
icacls $dir /grant "${env:COMPUTERNAME}\${user}:(OI)(CI)M" | Out-Null
Write-Host "talos_equipe peut lire et ecrire dans $dir, et nulle part ailleurs"

Write-Host "`n[3] Pare-feu : partage (445) ouvert aux seules adresses Tailscale" -ForegroundColor Cyan
$rule = "TALOS partage (Tailscale)"
Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName $rule -Direction Inbound -Protocol TCP -LocalPort 445 -RemoteAddress 100.64.0.0/10 -Action Allow | Out-Null

$ip = (& "C:\Program Files\Tailscale\tailscale.exe" ip -4 2>$null) | Select-Object -First 1
Write-Host "`nTermine." -ForegroundColor Green
Write-Host "Sur l'autre PC, dans l'Explorateur :  \\$ip\talos_shared"
Write-Host "Identifiant :  $env:COMPUTERNAME\$user     Mot de passe : celui que tu viens de taper"
