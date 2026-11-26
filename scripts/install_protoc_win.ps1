$url = 'https://github.com/protocolbuffers/protobuf/releases/download/v29.3/protoc-29.3-win64.zip'
$dest = 'C:\Users\Sanjay\AppData\Local\Programs\protoc'
if (-not (Test-Path $dest)) {
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
}
$zipPath = Join-Path $dest 'protoc.zip'
Write-Host "Downloading protoc from $url..."
Invoke-WebRequest -Uri $url -OutFile $zipPath
Write-Host "Extracting archive..."
Expand-Archive -Path $zipPath -DestinationPath $dest -Force
Remove-Item $zipPath

$binPath = Join-Path $dest 'bin'
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if ($userPath -notlike "*$binPath*") {
    [Environment]::SetEnvironmentVariable('Path', "$userPath;$binPath", 'User')
    Write-Host "Added $binPath to User PATH."
}

$exe = Join-Path $binPath 'protoc.exe'
& $exe --version
