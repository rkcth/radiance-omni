# package_windows_zip.ps1 -- Assemble a relocatable Windows 11 x64 Radiance Omni .zip bundle + SHA256.
#
# OMNI-ONLY -- DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# Usage:
#   pwsh -File scripts/package_windows_zip.ps1 -BuildDir build -OutputZip dist\radiance-omni-v3.4.0-win64-cpu.zip -Variant cpu
#   pwsh -File scripts/package_windows_zip.ps1 -BuildDir build -OutputZip dist\radiance-omni-v3.4.0-win64-cuda12.zip -Variant cuda12
#   pwsh -File scripts/package_windows_zip.ps1 -BuildDir build -OutputZip dist\radiance-omni-v3.4.0-win64-rocm.zip -Variant rocm

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$BuildDir,

    [Parameter(Mandatory = $true)]
    [string]$OutputZip,

    [Parameter(Mandatory = $false)]
    [ValidateSet("cpu", "cuda12", "rocm")]
    [string]$Variant = "cpu",

    [Parameter(Mandatory = $false)]
    [string]$SourceDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"

$buildRoot = (Resolve-Path $BuildDir).Path
$srcRoot = (Resolve-Path $SourceDir).Path
# Normalize OutputZip against PowerShell $PWD (not .NET Environment.CurrentDirectory).
$OutputZip = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputZip)

$outDir = Split-Path -Parent $OutputZip
if (-not [string]::IsNullOrEmpty($outDir)) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}
$zipName = [System.IO.Path]::GetFileNameWithoutExtension($OutputZip)
$stageParent = Join-Path ([System.IO.Path]::GetTempPath()) ("rad-win-pkg-" + [System.Guid]::NewGuid().ToString("N"))
$stage = Join-Path $stageParent $zipName

try {
    $binDir = Join-Path $stage "bin"
    $libexecDir = Join-Path $stage "libexec\radiance"
    $shareDir = Join-Path $stage "share\radiance"
    $kernelsDir = Join-Path $shareDir "kernels"
    $quantDir = Join-Path $shareDir "quantizers"
    $archDir = Join-Path $shareDir "architectures"
    $mcpDir = Join-Path $shareDir "radiance_coproc_mcp"
    $tpDir = Join-Path $stage "third_party"

    New-Item -ItemType Directory -Force -Path `
        $binDir, $libexecDir, $kernelsDir, $quantDir, $archDir, $mcpDir, $tpDir | Out-Null

    # 1. Core executables & runtime DLLs in bin\
    $requiredExes = @("radiance.exe", "cos_exec_cli.exe", "rad-info.exe", "omni-pack.exe", "rad-schemas.exe")
    $optionalExes = @("omni-cvec.exe", "rad-convert.exe", "rad-graft-dflash2.exe", "bw_selftest.exe", "r4d_selftest.exe")
    foreach ($exe in $requiredExes) {
        $p = Join-Path $buildRoot "bin\$exe"
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            throw "Missing required executable: $p"
        }
        Copy-Item -LiteralPath $p -Destination $binDir
    }
    foreach ($exe in $optionalExes) {
        $p = Join-Path $buildRoot "bin\$exe"
        if (Test-Path -LiteralPath $p -PathType Leaf) {
            Copy-Item -LiteralPath $p -Destination $binDir
        }
    }

    # Copy staged runtime DLLs (MSVC app-local CRT, libomp.dll, cudart64_12.dll / cublas*, amdhip64*.dll / amd_comgr*.dll, etc.)
    Get-ChildItem -Path (Join-Path $buildRoot "bin") -Filter "*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $binDir
    }

    # Variant-specific runtime DLL assertions (fail closed).
    $requiredBaseDlls = @(
        "libomp.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "concrt140.dll"
    )
    foreach ($dll in $requiredBaseDlls) {
        if (-not (Test-Path -LiteralPath (Join-Path $binDir $dll))) {
            throw "Missing required staged runtime DLL: bin\$dll"
        }
    }
    foreach ($binDll in @(Get-ChildItem -Path $binDir -Filter "*.dll" -File -ErrorAction SilentlyContinue)) {
        $low = $binDll.Name.ToLowerInvariant()
        if ($low -match '^(libcrypto|libssl).*\.dll$' -or
            $low -match '^(vcruntime|msvcp|concrt|vcomp|vccorlib)[0-9]+(d(_[0-9a-z_]+)?|_[0-9a-z_]+d)\.dll$' -or
            $low -eq 'ucrtbased.dll' -or
            $low -eq 'nvcuda.dll' -or
            $low -eq 'radiance_host.dll') {
            throw "Forbidden external/debug DLL must not be staged in bin\: $($binDll.Name)"
        }
    }
    if ($Variant -eq "cuda12") {
        foreach ($dll in @("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll")) {
            if (-not (Test-Path -LiteralPath (Join-Path $binDir $dll))) {
                throw "CUDA package missing required EULA Attachment A DLL: bin\$dll"
            }
        }
    } elseif ($Variant -eq "rocm") {
        if (@(Get-ChildItem -Path $binDir -Filter "amdhip64*.dll" -File).Count -eq 0) {
            throw "ROCm package missing required runtime DLL: bin\amdhip64*.dll"
        }
        if (@(Get-ChildItem -Path $binDir -Filter "amd_comgr*.dll" -File).Count -eq 0) {
            throw "ROCm package missing required runtime DLL: bin\amd_comgr*.dll"
        }
    }

    # 2. Windows CLI wrappers + Python scripts + hfget.ps1
    foreach ($pair in @(
        @{ Src = (Join-Path $srcRoot "scripts\radiance-omni");           Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "win\bin\radiance-omni.cmd");       Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "tools\radiance-omni-proxy");       Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "win\bin\radiance-omni-proxy.cmd"); Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "win\libexec\hfget.ps1");           Dst = $libexecDir }
    )) {
        if (-not (Test-Path -LiteralPath $pair.Src -PathType Leaf)) {
            throw "Missing required helper file: $($pair.Src)"
        }
        Copy-Item -LiteralPath $pair.Src -Destination $pair.Dst
    }

    # 3. Plugins (strictly separating runtime DLLs out of kernels\)
    $radHome = Join-Path $buildRoot "radiance_home"
    foreach ($sub in @(
        @{ From = (Join-Path $radHome "kernels");       To = $kernelsDir },
        @{ From = (Join-Path $radHome "quantizers");    To = $quantDir },
        @{ From = (Join-Path $radHome "architectures"); To = $archDir }
    )) {
        if (Test-Path -LiteralPath $sub.From -PathType Container) {
            Get-ChildItem -Path $sub.From -Filter "*.dll" -File | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination $sub.To
            }
        }
    }

    # Verify non-plugin runtime DLLs never leaked into kernels\ (wildcard patterns).
    foreach ($pat in @("libomp*.dll", "vcruntime*.dll", "msvcp*.dll", "concrt*.dll", "vcomp*.dll", "vccorlib*.dll", "ucrtbase*.dll", "libcrypto*.dll", "libssl*.dll", "cudart*.dll", "cublas*.dll", "amdhip64*.dll", "amd_comgr*.dll", "hipblaslt*.dll", "rocm_kpack*.dll")) {
        $leaked = @(Get-ChildItem -Path $kernelsDir -Filter $pat -File -ErrorAction SilentlyContinue)
        if ($leaked.Count -gt 0) {
            throw "Runtime DLL must not be inside share\radiance\kernels\: $($leaked[0].Name)"
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $kernelsDir "libavx.dll")) -and
        -not (Test-Path -LiteralPath (Join-Path $kernelsDir "libref.dll"))) {
        throw "Package missing CPU kernel plugin (libavx.dll or libref.dll) in share\radiance\kernels\"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $quantDir "libquant.dll"))) {
        throw "Package missing share\radiance\quantizers\libquant.dll"
    }
    if (@(Get-ChildItem -Path $archDir -Filter "*.dll" -File -ErrorAction SilentlyContinue).Count -eq 0) {
        throw "Package missing architecture plugins (*.dll) in share\radiance\architectures\"
    }
    if ($Variant -eq "cuda12" -and -not (Test-Path -LiteralPath (Join-Path $kernelsDir "libbw.dll"))) {
        throw "CUDA package missing share\radiance\kernels\libbw.dll"
    }
    if ($Variant -eq "rocm" -and -not (Test-Path -LiteralPath (Join-Path $kernelsDir "libr4d.dll"))) {
        throw "ROCm package missing share\radiance\kernels\libr4d.dll"
    }

    # 4. radiance_coproc_mcp Python package (excluding __pycache__ / tests)
    $mcpSrc = Join-Path $srcRoot "tools\radiance_coproc_mcp"
    if (Test-Path -LiteralPath $mcpSrc -PathType Container) {
        Get-ChildItem -Path $mcpSrc -Filter "*.py" -File | Where-Object { $_.Name -notlike "test_*" } | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $mcpDir
        }
    }

    # 5. License / NOTICE files (fail closed on CUDA EULA!)
    foreach ($doc in @("LICENSE", "NOTICE")) {
        $p = Join-Path $srcRoot $doc
        if (Test-Path -LiteralPath $p -PathType Leaf) {
            Copy-Item -LiteralPath $p -Destination $stage
        }
    }
    if ($Variant -eq "cuda12") {
        $eulaFound = $null
        foreach ($cand in @(
            $(if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH "EULA.txt" } else { $null }),
            $(if ($env:CUDA_HOME) { Join-Path $env:CUDA_HOME "EULA.txt" } else { $null }),
            (Join-Path $buildRoot "third_party\NVIDIA_CUDA_EULA.txt")
        )) {
            if ($cand -and (Test-Path -LiteralPath $cand -PathType Leaf)) {
                $eulaFound = $cand
                break
            }
        }
        if (-not $eulaFound) {
            throw "CUDA package requires NVIDIA CUDA Toolkit EULA.txt (set CUDA_PATH) for EULA compliance"
        }
        Copy-Item -LiteralPath $eulaFound -Destination (Join-Path $tpDir "NVIDIA_CUDA_EULA.txt")
    }

    # 5b. Automated clean-Windows-11 PE direct-import audit on the staged zip tree
    $peAuditScript = Join-Path $srcRoot "scripts\check_win_pe_imports.py"
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) { $pyCmd = Get-Command python3 -ErrorAction SilentlyContinue }
    if ((Test-Path -LiteralPath $peAuditScript -PathType Leaf) -and $pyCmd) {
        $auditReq = @($requiredBaseDlls)
        if ($Variant -eq "cuda12") {
            $auditReq += @("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll")
        }
        & $pyCmd.Source $peAuditScript `
            --bin-dir $binDir `
            --plugin-dir $shareDir `
            --require-dll $auditReq
        if ($LASTEXITCODE -ne 0) {
            throw "Clean-Windows-11 PE import audit failed for staged $Variant zip bundle!"
        }
    }

    # 6. Create .zip archive via .NET ZipFile (supports >2 GiB archives on PS 5.1 & pwsh 7) + .sha256
    if (Test-Path -LiteralPath $OutputZip) {
        Remove-Item -LiteralPath $OutputZip -Force
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $stageParent,
        $OutputZip,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false)
    $hash = (Get-FileHash -LiteralPath $OutputZip -Algorithm SHA256).Hash.ToLowerInvariant()
    $leaf = Split-Path -Leaf $OutputZip
    [System.IO.File]::WriteAllText("$OutputZip.sha256", "$hash  $leaf`n", (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Packaged $OutputZip ($hash)"
} finally {
    if (Test-Path -LiteralPath $stageParent) {
        Remove-Item -LiteralPath $stageParent -Recurse -Force -ErrorAction SilentlyContinue
    }
}
