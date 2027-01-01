# Zero-admin Windows installer for Project Elysium (PowerShell 5.1+).
# Downloads a SHA-256-verified release archive, extracts safely into a user-owned
# folder with app-local cuBLAS runtime DLLs in bin\, bootstraps pinned SHA-256-verified
# uv 0.12.19 if absent, syncs .venv, updates User PATH, and runs basalt doctor.
[CmdletBinding()]
param(
    [string]$Tag = 'latest',
    [string]$InstallDir = "$env:LOCALAPPDATA\ProjectElysium",
    [string]$Repo = 'NarwhaLIX/Project-Elysium',
    [switch]$NoPath,
    [switch]$DryRun
)

& {
param([string]$Tag, [string]$InstallDir, [string]$Repo, [switch]$NoPath, [switch]$DryRun)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$prevTls = [Net.ServicePointManager]::SecurityProtocol
try {
[Net.ServicePointManager]::SecurityProtocol = $prevTls -bor [Net.SecurityProtocolType]::Tls12

function Test-UnderPath([string]$Candidate, [string]$Base) {
    if ([string]::IsNullOrWhiteSpace($Base)) { return $false }
    $c = [IO.Path]::GetFullPath($Candidate).TrimEnd('\')
    $b = [IO.Path]::GetFullPath($Base).TrimEnd('\')
    return ($c -ieq $b) -or $c.StartsWith($b + '\', [StringComparison]::OrdinalIgnoreCase)
}

function Assert-SafeInstallDir([string]$Dir) {
    if ([string]::IsNullOrWhiteSpace($Dir)) { throw 'InstallDir cannot be empty.' }
    if ($Dir.Contains(';')) { throw "InstallDir cannot contain ';': $Dir" }
    if ($Dir -notmatch '^[A-Za-z]:[\\/]') { throw "InstallDir must be a drive-qualified path: $Dir" }
    $full = [IO.Path]::GetFullPath($Dir).TrimEnd('\')
    if ($full -ieq [IO.Path]::GetPathRoot($full).TrimEnd('\')) { throw "Refusing drive root: $full" }
    foreach ($sys in @($env:SystemRoot, $env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if (Test-UnderPath $full $sys) { throw "Refusing OS/system directory: $full" }
    }
    foreach ($seg in ($full -split '[\\/]')) {
        if ($seg -ieq 'System32' -or $seg -ieq 'SysWOW64') { throw "Refusing protected system path: $full" }
    }
    foreach ($own in @($env:USERPROFILE, $env:LOCALAPPDATA)) {
        if (-not [string]::IsNullOrWhiteSpace($own) -and $full -ieq [IO.Path]::GetFullPath($own).TrimEnd('\')) {
            throw "Refusing to install directly over $own; choose a subfolder."
        }
    }
    return $full
}

function Assert-Sha256([string]$FilePath, [string]$ExpectedHex, [string]$Label) {
    $actual = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $want = $ExpectedHex.ToLowerInvariant()
    if ($actual -ne $want) { throw "SHA-256 mismatch for ${Label}: expected $want, got $actual" }
}

function Expand-ZipSafe([string]$ZipPath, [string]$DestDir, [bool]$CheckForbidden) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Directory]::CreateDirectory($DestDir) | Out-Null
    $destFull = [IO.Path]::GetFullPath($DestDir).TrimEnd('\') + '\'
    $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $archive.Entries) {
            $raw = $entry.FullName
            if ([string]::IsNullOrEmpty($raw)) { throw 'Zip contains empty entry name.' }
            if ($raw.Contains(':')) { throw "Refusing zip entry containing ':': $raw" }
            if ($raw.StartsWith('/') -or $raw.StartsWith('\')) { throw "Refusing absolute zip entry: $raw" }
            $trimmed = $raw.TrimEnd('/', '\')
            if ([string]::IsNullOrEmpty($trimmed)) { throw "Refusing invalid zip entry: $raw" }
            $parts = $trimmed -split '[/\\]'
            foreach ($seg in $parts) {
                if ([string]::IsNullOrEmpty($seg) -or $seg -eq '.' -or $seg -eq '..') {
                    throw "Refusing unsafe zip entry path: $raw"
                }
            }
            $target = [IO.Path]::GetFullPath((Join-Path $destFull ($parts -join '\')))
            if (-not $target.StartsWith($destFull, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing zip-slip entry outside staging folder: $raw"
            }
            if ($entry.Name -eq '') { continue }
            $leaf = $parts[$parts.Length - 1]
            if ($CheckForbidden -and ($leaf -match '^(nvcuda\.dll|nvml\.dll|cudart64_.*\.dll|libcuda\.so.*|libnvidia-ml\.so.*|libcudart\.so.*)$')) {
                throw "Refusing forbidden binary in release archive: $raw"
            }
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
        }
    } finally { $archive.Dispose() }
}

function Invoke-Native([string]$Executable, [string[]]$Arguments, [string]$WorkDir = '') {
    $prevEap = $ErrorActionPreference
    $pushed = $false
    try {
        if (-not [string]::IsNullOrEmpty($WorkDir)) { Push-Location -LiteralPath $WorkDir; $pushed = $true }
        $ErrorActionPreference = 'Continue'
        & $Executable @Arguments | Out-Host
        return [int]$LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
        if ($pushed) { Pop-Location }
    }
}

# 1. Fail-closed input validation & WOW64-safe architecture detection
if ($Repo -cnotmatch '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') { throw "Invalid -Repo format: $Repo" }
if ($Tag -cnotmatch '^(latest|v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?)$') { throw "Invalid -Tag format: $Tag" }
$fullInstall = Assert-SafeInstallDir $InstallDir

$arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ([string]::IsNullOrWhiteSpace($arch)) { throw 'Unable to determine Windows CPU architecture.' }
switch ($arch.ToUpperInvariant()) {
    'AMD64' { $platform = 'windows-x64';   $uvTriple = 'x86_64-pc-windows-msvc';  $uvSha = '6dbb02d79e419522f1c500f0adb1cddcff0cda7d59b0d66ea7f5e3b4a1b2f5f0' }
    'ARM64' { $platform = 'windows-arm64'; $uvTriple = 'aarch64-pc-windows-msvc'; $uvSha = '115b54cb823bc48260670f5782001add6067ac8d98d18c8263a833704e287de9' }
    default { throw "Unsupported Windows architecture: $arch (expected AMD64 or ARM64)." }
}

# 2. Fetch and validate release.json
$manifestUrl = if ($Tag -eq 'latest') { "https://github.com/$Repo/releases/latest/download/release.json" } `
               else { "https://github.com/$Repo/releases/download/$Tag/release.json" }
Write-Host "[Project Elysium] Fetching release manifest: $manifestUrl"
$manifest = Invoke-RestMethod -Uri $manifestUrl -UseBasicParsing
if ($null -eq $manifest -or -not $manifest.PSObject.Properties['tag'] -or -not $manifest.PSObject.Properties['assets']) {
    throw 'Release manifest is missing required fields (tag, assets).'
}
$manifestTag = [string]$manifest.tag
if ($manifestTag -cnotmatch '^v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$') { throw "Invalid tag in release.json: $manifestTag" }
if ($Tag -ne 'latest' -and $manifestTag -cne $Tag) { throw "Manifest tag $manifestTag does not match -Tag $Tag." }

$matched = @($manifest.assets | Where-Object { $_.platform -ceq $platform })
if ($matched.Count -ne 1) { throw "Expected 1 asset for $platform in release.json, found $($matched.Count)." }
$assetName = [string]$matched[0].name
$assetSha = [string]$matched[0].sha256
if ($assetName -cnotmatch '^basalt-v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?-windows-(x64|arm64)\.zip$') { throw "Invalid asset name: $assetName" }
if ($assetSha -cnotmatch '^[0-9a-f]{64}$') { throw "Invalid SHA-256 in release.json: $assetSha" }
$archiveUrl = "https://github.com/$Repo/releases/download/$manifestTag/$assetName"

if ($DryRun) {
    Write-Host ("Platform   : $platform`nTag        : $manifestTag`nAsset      : $assetName`n" +
                "URL        : $archiveUrl`nSHA-256    : $assetSha`nInstallDir : $fullInstall")
    return
}

# 3. Same-volume staging, fail-closed SHA-256 check, Zip-Slip extraction & layout verification
$parent = Split-Path -Parent $fullInstall
[IO.Directory]::CreateDirectory($parent) | Out-Null
$tmp = Join-Path $parent ('.elysium-install-' + [Guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($tmp) | Out-Null
$preserveTmp = $false; $movedOld = $false; $movedModels = $false; $installSucceeded = $false
$backup = Join-Path $tmp 'prev'
try {
    $zipPath = Join-Path $tmp $assetName
    Write-Host "[Project Elysium] Downloading $assetName..."
    Invoke-WebRequest -Uri $archiveUrl -OutFile $zipPath -UseBasicParsing
    Assert-Sha256 $zipPath $assetSha $assetName

    $stageDir = Join-Path $tmp 'stage'
    Expand-ZipSafe $zipPath $stageDir $true

    $topDirs = @(Get-ChildItem -LiteralPath $stageDir -Directory)
    $topFiles = @(Get-ChildItem -LiteralPath $stageDir -File)
    if ($topDirs.Count -ne 1 -or $topFiles.Count -ne 0) { throw 'Release archive must contain exactly one top-level folder.' }
    $stagedRoot = $topDirs[0].FullName
    $stagedBin = Join-Path $stagedRoot 'bin'
    if (-not (Test-Path -LiteralPath (Join-Path $stagedBin 'basalt.exe') -PathType Leaf)) { throw 'Missing bin\basalt.exe.' }
    if (-not (Test-Path -LiteralPath (Join-Path $stagedRoot 'THIRD_PARTY_LICENSES') -PathType Leaf)) { throw 'Missing THIRD_PARTY_LICENSES.' }
    $cb = @(Get-ChildItem -LiteralPath $stagedBin -File | Where-Object { $_.Name -match '^cublas64_(\d+)\.dll$' })
    $lt = @(Get-ChildItem -LiteralPath $stagedBin -File | Where-Object { $_.Name -match '^cublasLt64_(\d+)\.dll$' })
    if ($cb.Count -ne 1 -or $lt.Count -ne 1) { throw 'Staged release must include app-local bin\cublas64_*.dll and bin\cublasLt64_*.dll.' }
    $cbMaj = [regex]::Match($cb[0].Name, '^cublas64_(\d+)\.dll$', 'IgnoreCase').Groups[1].Value
    $ltMaj = [regex]::Match($lt[0].Name, '^cublasLt64_(\d+)\.dll$', 'IgnoreCase').Groups[1].Value
    if ($cbMaj -ne $ltMaj) { throw "Staged cuBLAS major mismatch: $($cb[0].Name) vs $($lt[0].Name)." }

    # 4. Atomic swap preserving user config
    $prevItem = Get-Item -LiteralPath $fullInstall -Force -ErrorAction SilentlyContinue
    if ($null -ne $prevItem) {
        if (-not $prevItem.PSIsContainer -or ($prevItem.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing to replace non-directory or reparse point at $fullInstall."
        }
        $cfgNames = [System.Collections.Generic.List[string]]::new()
        foreach ($n in @('basalt_config.json', 'basalt_config.prev.json')) { $cfgNames.Add($n) }
        foreach ($tf in @(Get-ChildItem -LiteralPath $fullInstall -Filter 'basalt_config.totals*.json' -Force -ErrorAction SilentlyContinue)) {
            if ($null -ne $tf -and -not $cfgNames.Contains($tf.Name)) { $cfgNames.Add($tf.Name) }
        }
        foreach ($cfg in $cfgNames) {
            $srcCfg = Join-Path $fullInstall $cfg
            $cfgItem = Get-Item -LiteralPath $srcCfg -Force -ErrorAction SilentlyContinue
            if ($null -ne $cfgItem -and -not $cfgItem.PSIsContainer -and -not ($cfgItem.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                Copy-Item -LiteralPath $srcCfg -Destination (Join-Path $stagedRoot $cfg) -Force
            }
        }
        try {
            [IO.Directory]::Move($fullInstall, $backup)
        } catch {
            throw "Cannot replace $fullInstall because a file is in use; stop running basalt processes and close shells inside $fullInstall before upgrading: $($_.Exception.Message)"
        }
        $movedOld = $true
    }
    [IO.Directory]::Move($stagedRoot, $fullInstall)

    # 5. Pinned SHA-256-verified uv 0.12.19 bootstrap (zero remote script piping)
    $uvCmd = Get-Command uv -CommandType Application -TotalCount 1 -ErrorAction SilentlyContinue
    if ($uvCmd) {
        $uvExe = $uvCmd.Source
    } else {
        $uvZip = Join-Path $tmp "uv-$uvTriple.zip"
        Write-Host "[Project Elysium] Downloading pinned uv 0.12.19 ($uvTriple)..."
        Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/download/0.12.19/uv-$uvTriple.zip" -OutFile $uvZip -UseBasicParsing
        Assert-Sha256 $uvZip $uvSha "uv-$uvTriple.zip"
        $uvExtract = Join-Path $tmp 'uv'
        Expand-ZipSafe $uvZip $uvExtract $false
        $srcUv = Join-Path $uvExtract 'uv.exe'
        if (-not (Test-Path -LiteralPath $srcUv -PathType Leaf)) { throw 'uv.exe not found inside pinned uv archive.' }
        $uvDir = Join-Path $fullInstall 'tools\uv'
        [IO.Directory]::CreateDirectory($uvDir) | Out-Null
        $uvExe = Join-Path $uvDir 'uv.exe'
        Copy-Item -LiteralPath $srcUv -Destination $uvExe -Force
    }

    Write-Host '[Project Elysium] Syncing Python server environment (.venv)...'
    $prevUvEnv = $env:UV_PROJECT_ENVIRONMENT; $prevVenv = $env:VIRTUAL_ENV
    try {
        if (Test-Path Env:UV_PROJECT_ENVIRONMENT) { Remove-Item Env:UV_PROJECT_ENVIRONMENT }
        if (Test-Path Env:VIRTUAL_ENV) { Remove-Item Env:VIRTUAL_ENV }
        $rc = Invoke-Native $uvExe @('sync', '--locked', '--inexact', '--no-dev') $fullInstall
        if ($rc -ne 0) { throw "uv sync failed with exit code $rc." }
    } finally {
        if ($null -ne $prevUvEnv) { $env:UV_PROJECT_ENVIRONMENT = $prevUvEnv }
        if ($null -ne $prevVenv) { $env:VIRTUAL_ENV = $prevVenv }
    }
    if ($movedOld) {
        $prevModels = Join-Path $backup 'models'
        $newModels = Join-Path $fullInstall 'models'
        $pmItem = Get-Item -LiteralPath $prevModels -Force -ErrorAction SilentlyContinue
        if ($null -ne $pmItem -and $pmItem.PSIsContainer -and -not ($pmItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -and -not (Test-Path -LiteralPath $newModels)) {
            $movedModels = $true
            [IO.Directory]::Move($prevModels, $newModels)
        }
    }
    $installSucceeded = $true
} finally {
    if ($movedOld -and -not $installSucceeded) {
        $modelsOk = $true
        if ($movedModels) {
            $newModels = Join-Path $fullInstall 'models'
            $prevModels = Join-Path $backup 'models'
            if ((Test-Path -LiteralPath $newModels) -and -not (Test-Path -LiteralPath $prevModels)) {
                $modelsOk = $false
                for ($i = 0; $i -lt 3; $i++) {
                    try { [IO.Directory]::Move($newModels, $prevModels); $modelsOk = $true; break } catch { Start-Sleep -Milliseconds 250 }
                }
                if (-not $modelsOk) {
                    $preserveTmp = $true
                    Write-Warning "Rollback could not restore models\ from $newModels; preserving $fullInstall and $backup"
                }
            }
        }
        if ($modelsOk) {
            if (Test-Path -LiteralPath $fullInstall) {
                $failedDir = Join-Path $tmp 'failed'
                for ($i = 0; $i -lt 3; $i++) {
                    try { [IO.Directory]::Move($fullInstall, $failedDir); break } catch { Start-Sleep -Milliseconds 250 }
                }
                if (Test-Path -LiteralPath $fullInstall) {
                    Remove-Item -LiteralPath $fullInstall -Recurse -Force -ErrorAction SilentlyContinue
                }
            }
            $restored = $false
            if (Test-Path -LiteralPath $backup) {
                for ($i = 0; $i -lt 3; $i++) {
                    try { [IO.Directory]::Move($backup, $fullInstall); $restored = $true; break } catch { Start-Sleep -Milliseconds 250 }
                }
            }
            if (-not $restored) {
                $preserveTmp = $true
                Write-Warning "Rollback failed; previous installation preserved at $backup"
            }
        }
    }
    if (-not $preserveTmp) {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 6. User PATH update (zero admin) & doctor check
$binDir = Join-Path $fullInstall 'bin'
if (-not $NoPath) {
    $normBin = $binDir.TrimEnd('\')
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $parts = if ([string]::IsNullOrWhiteSpace($userPath)) { @() } else { @($userPath -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }) }
    $already = $false
    foreach ($p in $parts) { if ($p.Trim().Trim('"').TrimEnd('\') -ieq $normBin) { $already = $true; break } }
    if (-not $already) {
        [Environment]::SetEnvironmentVariable('Path', ((@($parts) + $binDir) -join ';'), 'User')
        Write-Host "[Project Elysium] Added $binDir to your User PATH (ready immediately in this shell when run in-session, and in all new terminals)."
    }
    $curParts = if ([string]::IsNullOrWhiteSpace($env:Path)) { @() } else { @($env:Path -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }) }
    if (-not ($curParts | Where-Object { $_.Trim().Trim('"').TrimEnd('\') -ieq $normBin })) { $env:Path = ((@($curParts) + $binDir) -join ';') }
}

$docRc = Invoke-Native (Join-Path $binDir 'basalt.exe') @('doctor') $fullInstall
if ($docRc -ne 0) { Write-Warning "basalt doctor exited with code $docRc (installation kept intact)." }
Write-Host ("`n[Project Elysium] Installed to $fullInstall`nNext steps:`n  basalt serve --open`n  basalt models`n  basalt connect claude --exec")
} finally {
[Net.ServicePointManager]::SecurityProtocol = $prevTls
}
} -Tag $Tag -InstallDir $InstallDir -Repo $Repo -NoPath:$NoPath -DryRun:$DryRun
