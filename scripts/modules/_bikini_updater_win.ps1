# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later

<#
.SYNOPSIS
    Native Windows WPF one-click auto-updater for the BIKINI custom Blender build.
.DESCRIPTION
    Reads a UTF-8 JSON job specification written by custom_updater.py, displays a
    dark Blender-themed progress window, downloads and SHA-256 verifies the GitHub
    Release archive, extracts and validates blender.exe, gracefully closes the
    running Blender instance, safely replaces program files while preserving user
    data, writes updated version state, relaunches Blender, and cleans up temp files.
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$JobPath
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $JobPath)) {
    exit 1
}

# Load UTF-8 job JSON (all localized UI strings come from here to avoid encoding issues).
$jobRaw = [System.IO.File]::ReadAllText($JobPath, [System.Text.Encoding]::UTF8)
$job = $jobRaw | ConvertFrom-Json

Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Get-Str {
    param([string]$Key, [string]$Fallback = "")
    if ($null -ne $job.strings -and $job.strings.PSObject.Properties.Name -contains $Key) {
        return [string]$job.strings.$Key
    }
    if ($Fallback) { return $Fallback }
    return $Key
}

function Format-Bytes {
    param([double]$Bytes)
    if ($Bytes -le 0) { return "0 B" }
    $units = @("B", "KB", "MB", "GB")
    $v = $Bytes
    foreach ($u in $units) {
        if ($v -lt 1024 -or $u -eq "GB") {
            if ($u -eq "B") { return "{0:N0} B" -f $v }
            return "{0:N1} {1}" -f $v, $u
        }
        $v = $v / 1024.0
    }
    return "{0:N0} B" -f $Bytes
}

# ---------------------------------------------------------------------------
# Build Modern Dark Blender-Themed WPF Window
# ---------------------------------------------------------------------------

$xaml = @"
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="BIKINI Updater"
        Width="520"
        Height="295"
        MinWidth="480"
        MinHeight="280"
        ResizeMode="NoResize"
        WindowStartupLocation="CenterScreen"
        Background="#232323"
        Foreground="#E6E6E6"
        FontFamily="Segoe UI, Microsoft YaHei UI"
        Topmost="False">
    <Window.Resources>
        <Style TargetType="Button" x:Key="DarkButton">
            <Setter Property="Background" Value="#3A3A3A"/>
            <Setter Property="Foreground" Value="#F0F0F0"/>
            <Setter Property="BorderBrush" Value="#525252"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Padding" Value="16,6"/>
            <Setter Property="FontSize" Value="12.5"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="{TemplateBinding BorderThickness}"
                                CornerRadius="4"
                                Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#4A4A4A"/>
                            </Trigger>
                            <Trigger Property="IsPressed" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#303030"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter TargetName="Bd" Property="Opacity" Value="0.45"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style TargetType="Button" x:Key="PrimaryButton" BasedOn="{StaticResource DarkButton}">
            <Setter Property="Background" Value="#4772B3"/>
            <Setter Property="BorderBrush" Value="#5C89CC"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="{TemplateBinding BorderThickness}"
                                CornerRadius="4"
                                Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#5682C4"/>
                            </Trigger>
                            <Trigger Property="IsPressed" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#3B6199"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter TargetName="Bd" Property="Opacity" Value="0.45"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>
    </Window.Resources>

    <Grid Margin="22,18,22,18">
        <Grid.RowDefinitions>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="*"/>
            <RowDefinition Height="Auto"/>
        </Grid.RowDefinitions>

        <!-- Header -->
        <StackPanel Grid.Row="0" Margin="0,0,0,14">
            <TextBlock x:Name="TxtHeader"
                       Text="Updating BIKINI"
                       FontSize="18"
                       FontWeight="SemiBold"
                       Foreground="#F5F5F5"/>
            <TextBlock x:Name="TxtSubtitle"
                       Text=""
                       FontSize="12"
                       Foreground="#A8A8A8"
                       Margin="0,3,0,0"/>
        </StackPanel>

        <!-- Progress Card -->
        <Border Grid.Row="1"
                Background="#2D2D2D"
                BorderBrush="#3F3F3F"
                BorderThickness="1"
                CornerRadius="6"
                Padding="14,12,14,14">
            <StackPanel>
                <DockPanel Margin="0,0,0,8">
                    <TextBlock x:Name="TxtPercent"
                               DockPanel.Dock="Right"
                               Text="0%"
                               FontSize="12.5"
                               FontWeight="SemiBold"
                               Foreground="#9BC0F5"
                               Margin="10,0,0,0"/>
                    <TextBlock x:Name="TxtStep"
                               Text="Preparing update..."
                               FontSize="13"
                               Foreground="#EDEDED"
                               TextTrimming="CharacterEllipsis"/>
                </DockPanel>

                <ProgressBar x:Name="ProgBar"
                             Height="10"
                             Minimum="0"
                             Maximum="100"
                             Value="0"
                             Background="#1D1D1D"
                             Foreground="#4772B3"
                             BorderThickness="0"/>

                <TextBlock x:Name="TxtDetail"
                           Text=""
                           FontSize="11.5"
                           Foreground="#A6A6A6"
                           Margin="0,8,0,0"
                           TextTrimming="CharacterEllipsis"/>
            </StackPanel>
        </Border>

        <!-- Error Banner (hidden unless failed) -->
        <Border x:Name="ErrPanel"
                Grid.Row="2"
                Visibility="Collapsed"
                Background="#3A2323"
                BorderBrush="#7A3B3B"
                BorderThickness="1"
                CornerRadius="5"
                Padding="10,8"
                Margin="0,10,0,0"
                VerticalAlignment="Top">
            <TextBlock x:Name="TxtError"
                       Text=""
                       FontSize="11.5"
                       Foreground="#FFB8B8"
                       TextWrapping="Wrap"/>
        </Border>

        <!-- Footer Buttons -->
        <StackPanel Grid.Row="3"
                    Orientation="Horizontal"
                    HorizontalAlignment="Right"
                    Margin="0,14,0,0">
            <Button x:Name="BtnOpenFolder"
                    Content="Open Folder"
                    Style="{StaticResource DarkButton}"
                    Visibility="Collapsed"
                    Margin="0,0,8,0"/>
            <Button x:Name="BtnForceClose"
                    Content="Force Close Blender"
                    Style="{StaticResource DarkButton}"
                    Visibility="Collapsed"
                    Margin="0,0,8,0"/>
            <Button x:Name="BtnRetry"
                    Content="Retry"
                    Style="{StaticResource PrimaryButton}"
                    Visibility="Collapsed"
                    Margin="0,0,8,0"/>
            <Button x:Name="BtnAction"
                    Content="Cancel"
                    Style="{StaticResource DarkButton}"
                    MinWidth="96"/>
        </StackPanel>
    </Grid>
</Window>
"@

$xmlReader = New-Object System.Xml.XmlNodeReader ([xml]$xaml)
$window = [Windows.Markup.XamlReader]::Load($xmlReader)

$txtHeader     = $window.FindName("TxtHeader")
$txtSubtitle   = $window.FindName("TxtSubtitle")
$txtStep       = $window.FindName("TxtStep")
$txtPercent    = $window.FindName("TxtPercent")
$txtDetail     = $window.FindName("TxtDetail")
$progBar       = $window.FindName("ProgBar")
$errPanel      = $window.FindName("ErrPanel")
$txtError      = $window.FindName("TxtError")
$btnAction     = $window.FindName("BtnAction")
$btnRetry      = $window.FindName("BtnRetry")
$btnForceClose = $window.FindName("BtnForceClose")
$btnOpenFolder = $window.FindName("BtnOpenFolder")

$window.Title     = Get-Str "win_title" "BIKINI Auto-Updater"
$txtHeader.Text   = Get-Str "win_header" "Updating BIKINI"
$sizeDisplay      = Format-Bytes ([double]$job.asset_size)
$txtSubtitle.Text = "{0}  ({1})" -f $job.asset_name, $sizeDisplay
$btnAction.Content     = Get-Str "win_btn_cancel" "Cancel"
$btnRetry.Content      = Get-Str "win_btn_retry" "Retry"
$btnForceClose.Content = Get-Str "win_btn_force_close" "Force Close Blender"
$btnOpenFolder.Content = Get-Str "win_btn_open_folder" "Open Download Folder"

# ---------------------------------------------------------------------------
# Thread-Safe Shared State Between Background Worker & WPF UI
# ---------------------------------------------------------------------------

$sync = [hashtable]::Synchronized(@{
    Step                = Get-Str "win_step_prepare" "Preparing update..."
    Detail              = Get-Str "win_detail_connecting" "Connecting to server..."
    Percent             = 0.0
    Indeterminate       = $true
    Phase               = "RUNNING"   # RUNNING | INSTALLING | WAITING_BLENDER | SUCCESS | ERROR | CANCELLED
    ErrorMessage        = ""
    CancelRequested     = $false
    ForceCloseRequested = $false
    OpenFolderPath      = ""
    AllowCloseWindow    = $true
    AutoCloseAt         = $null
})

# ---------------------------------------------------------------------------
# Background Worker ScriptBlock
# ---------------------------------------------------------------------------

$workerScript = {
    param($job, $sync)

    $ErrorActionPreference = "Stop"
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    function S {
        param([string]$Key, [string]$Fallback = "")
        if ($null -ne $job.strings -and $job.strings.PSObject.Properties.Name -contains $Key) {
            return [string]$job.strings.$Key
        }
        if ($Fallback) { return $Fallback }
        return $Key
    }

    function FmtSize {
        param([double]$Bytes)
        if ($Bytes -le 0) { return "0 B" }
        $units = @("B", "KB", "MB", "GB")
        $v = $Bytes
        foreach ($u in $units) {
            if ($v -lt 1024 -or $u -eq "GB") {
                if ($u -eq "B") { return "{0:N0} B" -f $v }
                return "{0:N1} {1}" -f $v, $u
            }
            $v = $v / 1024.0
        }
        return "{0:N0} B" -f $Bytes
    }

    function Test-Cancelled {
        if ($sync.CancelRequested) {
            throw "__CANCELLED__"
        }
    }

    function Download-File {
        param([string]$Url, [string]$OutFile, [long]$ExpectedSize)

        [System.Net.ServicePointManager]::SecurityProtocol = (
            [System.Net.SecurityProtocolType]::Tls12 -bor 3072
        )
        try {
            [System.Net.ServicePointManager]::SecurityProtocol = (
                [System.Net.ServicePointManager]::SecurityProtocol -bor 12288
            )
        } catch { }

        $req = [System.Net.HttpWebRequest]::Create($Url)
        $req.Method = "GET"
        $req.UserAgent = "BIKINI-Blender-Updater/1.0"
        $req.AllowAutoRedirect = $true
        $req.Timeout = 30000
        $req.ReadWriteTimeout = 30000
        $req.Proxy = [System.Net.WebRequest]::DefaultWebProxy
        if ($null -ne $req.Proxy) {
            $req.Proxy.Credentials = [System.Net.CredentialCache]::DefaultCredentials
        }

        $resp = $null
        $inStream = $null
        $outStream = $null
        try {
            $resp = $req.GetResponse()
            $totalBytes = [long]$resp.ContentLength
            if ($totalBytes -le 0 -and $ExpectedSize -gt 0) {
                $totalBytes = $ExpectedSize
            }

            $inStream = $resp.GetResponseStream()
            $outStream = [System.IO.File]::Create($OutFile)

            $buffer = New-Object byte[] (256 * 1024)
            [long]$downloaded = 0
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $lastUiMs = -1000

            while ($true) {
                Test-Cancelled
                $read = $inStream.Read($buffer, 0, $buffer.Length)
                if ($read -le 0) { break }
                $outStream.Write($buffer, 0, $read)
                $downloaded += $read

                $elapsedMs = $sw.ElapsedMilliseconds
                if (($elapsedMs - $lastUiMs) -ge 120) {
                    $lastUiMs = $elapsedMs
                    $sec = [Math]::Max($sw.Elapsed.TotalSeconds, 0.1)
                    $speed = $downloaded / $sec
                    $speedStr = "{0}/s" -f (FmtSize $speed)

                    if ($totalBytes -gt 0) {
                        $pct = [Math]::Min(100.0, ($downloaded * 100.0) / $totalBytes)
                        $sync.Indeterminate = $false
                        $sync.Percent = $pct
                        $remSec = if ($speed -gt 1024) { [int][Math]::Ceiling(($totalBytes - $downloaded) / $speed) } else { 0 }
                        $etaStr = if ($remSec -ge 60) {
                            "{0}m {1}s" -f [int]($remSec / 60), ($remSec % 60)
                        } elseif ($remSec -gt 0) {
                            "{0}s" -f $remSec
                        } else { "" }
                        $sync.Detail = "{0} / {1}  |  {2}{3}" -f (FmtSize $downloaded), (FmtSize $totalBytes), $speedStr, $(if ($etaStr) { "  |  ETA $etaStr" } else { "" })
                    } else {
                        $sync.Indeterminate = $true
                        $sync.Detail = "{0}  |  {1}" -f (FmtSize $downloaded), $speedStr
                    }
                }
            }

            $outStream.Flush()
            $sync.Indeterminate = $false
            $sync.Percent = 100.0
        }
        finally {
            if ($null -ne $outStream) { $outStream.Dispose() }
            if ($null -ne $inStream)  { $inStream.Dispose() }
            if ($null -ne $resp)      { $resp.Dispose() }
        }
    }

    function Compute-Sha256 {
        param([string]$FilePath)
        $sha = [System.Security.Cryptography.SHA256]::Create()
        $fs = [System.IO.File]::OpenRead($FilePath)
        try {
            $total = [Math]::Max([long]$fs.Length, 1)
            $buf = New-Object byte[] (4 * 1024 * 1024)
            [long]$done = 0
            while ($true) {
                Test-Cancelled
                $n = $fs.Read($buf, 0, $buf.Length)
                if ($n -le 0) { break }
                $null = $sha.TransformBlock($buf, 0, $n, $buf, 0)
                $done += $n
                $sync.Indeterminate = $false
                $sync.Percent = [Math]::Min(100.0, ($done * 100.0) / $total)
            }
            $null = $sha.TransformFinalBlock($buf, 0, 0)
            return ([BitConverter]::ToString($sha.Hash) -replace "-", "").ToLowerInvariant()
        }
        finally {
            $fs.Dispose()
            $sha.Dispose()
        }
    }

    function Extract-ZipWithProgress {
        param([string]$ZipPath, [string]$DestDir)
        $destFull = [System.IO.Path]::GetFullPath($DestDir)
        if (-not $destFull.EndsWith([System.IO.Path]::DirectorySeparatorChar)) {
            $destFull += [System.IO.Path]::DirectorySeparatorChar
        }

        $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
        try {
            $entries = $zip.Entries
            $total = [Math]::Max($entries.Count, 1)
            $idx = 0
            $fmt = S "win_detail_extracting" "Extracting files ({0} / {1})..."

            foreach ($entry in $entries) {
                Test-Cancelled
                $idx++
                $rel = $entry.FullName -replace "/", "\"
                $targetPath = [System.IO.Path]::GetFullPath((Join-Path $DestDir $rel))

                # Guard against path traversal (Zip Slip).
                if (-not $targetPath.StartsWith($destFull, [System.StringComparison]::OrdinalIgnoreCase)) {
                    continue
                }

                if ([string]::IsNullOrEmpty($entry.Name) -or $entry.FullName.EndsWith("/") -or $entry.FullName.EndsWith("\")) {
                    if (-not (Test-Path -LiteralPath $targetPath)) {
                        $null = [System.IO.Directory]::CreateDirectory($targetPath)
                    }
                } else {
                    $parentDir = [System.IO.Path]::GetDirectoryName($targetPath)
                    if ($parentDir -and -not (Test-Path -LiteralPath $parentDir)) {
                        $null = [System.IO.Directory]::CreateDirectory($parentDir)
                    }
                    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $targetPath, $true)
                }

                if (($idx % 20 -eq 0) -or ($idx -eq $total)) {
                    $sync.Indeterminate = $false
                    $sync.Percent = ($idx * 100.0) / $total
                    $sync.Detail = $fmt -f $idx, $total
                }
            }
        }
        finally {
            $zip.Dispose()
        }
    }

    function Find-ExternalExtractor {
        param([string]$InstallDir)
        $candidates = @(
            @{ Name = "UnRAR"; Path = (Join-Path $InstallDir "UnRAR.exe"); Type = "unrar" },
            @{ Name = "7-Zip"; Path = (Join-Path $InstallDir "7z.exe"); Type = "7z" },
            @{ Name = "WinRAR"; Path = "$env:ProgramFiles\WinRAR\UnRAR.exe"; Type = "unrar" },
            @{ Name = "WinRAR"; Path = "${env:ProgramFiles(x86)}\WinRAR\UnRAR.exe"; Type = "unrar" },
            @{ Name = "7-Zip"; Path = "$env:ProgramFiles\7-Zip\7z.exe"; Type = "7z" },
            @{ Name = "7-Zip"; Path = "${env:ProgramFiles(x86)}\7-Zip\7z.exe"; Type = "7z" },
            @{ Name = "Bandizip"; Path = "$env:ProgramFiles\Bandizip\bz.exe"; Type = "bz" }
        )
        foreach ($c in $candidates) {
            if ($c.Path -and (Test-Path -LiteralPath $c.Path)) {
                return $c
            }
        }
        foreach ($cmdName in @("unrar.exe", "7z.exe", "bz.exe")) {
            $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
            if ($cmd) {
                $t = if ($cmdName -eq "unrar.exe") { "unrar" } elseif ($cmdName -eq "7z.exe") { "7z" } else { "bz" }
                return @{ Name = $cmdName; Path = $cmd.Source; Type = $t }
            }
        }
        $tarCmd = Get-Command "tar.exe" -ErrorAction SilentlyContinue
        if ($tarCmd) {
            return @{ Name = "Windows tar"; Path = $tarCmd.Source; Type = "tar" }
        }
        return $null
    }

    function Extract-NonZip {
        param([string]$ArchivePath, [string]$DestDir, [string]$InstallDir)
        $tool = Find-ExternalExtractor -InstallDir $InstallDir
        if ($null -eq $tool) {
            throw "__NO_RAR_TOOL__"
        }

        $sync.Indeterminate = $true
        $sync.Detail = (S "win_detail_extracting_tool" "Extracting archive with {0}...") -f $tool.Name

        $argList = @()
        switch ($tool.Type) {
            "unrar" { $argList = @("x", "-y", "-o+", $ArchivePath, ($DestDir.TrimEnd("\") + "\")) }
            "7z"    { $argList = @("x", "-y", ("-o" + $DestDir), $ArchivePath) }
            "bz"    { $argList = @("x", "-y", ("-o:" + $DestDir), $ArchivePath) }
            "tar"   { $argList = @("-xf", $ArchivePath, "-C", $DestDir) }
        }

        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $tool.Path
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardError = $true
        $psi.RedirectStandardOutput = $true
        $escapedArgs = ($argList | ForEach-Object {
            if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
        }) -join " "
        $psi.Arguments = $escapedArgs

        $proc = [System.Diagnostics.Process]::Start($psi)
        while (-not $proc.HasExited) {
            if ($sync.CancelRequested) {
                try { $proc.Kill() } catch { }
                throw "__CANCELLED__"
            }
            Start-Sleep -Milliseconds 150
        }
        if ($proc.ExitCode -ne 0) {
            $errOut = $proc.StandardError.ReadToEnd()
            if ($tool.Type -eq "tar") {
                throw "__NO_RAR_TOOL__"
            }
            throw "Extractor exited with code $($proc.ExitCode): $errOut"
        }
        $sync.Indeterminate = $false
        $sync.Percent = 100.0
    }

    function Find-PayloadRoot {
        param([string]$StagingDir)
        # Depth 0
        if (Test-Path -LiteralPath (Join-Path $StagingDir "blender.exe")) {
            return $StagingDir
        }
        # Depth 1
        foreach ($d1 in (Get-ChildItem -LiteralPath $StagingDir -Directory -ErrorAction SilentlyContinue)) {
            if (Test-Path -LiteralPath (Join-Path $d1.FullName "blender.exe")) {
                return $d1.FullName
            }
        }
        # Depth 2
        foreach ($d1 in (Get-ChildItem -LiteralPath $StagingDir -Directory -ErrorAction SilentlyContinue)) {
            foreach ($d2 in (Get-ChildItem -LiteralPath $d1.FullName -Directory -ErrorAction SilentlyContinue)) {
                if (Test-Path -LiteralPath (Join-Path $d2.FullName "blender.exe")) {
                    return $d2.FullName
                }
            }
        }
        return $null
    }

    function Test-IsPreserved {
        param([string]$RelPathNorm, [string[]]$PreserveList)
        $low = ($RelPathNorm -replace "\\", "/").TrimStart("/").ToLowerInvariant()
        foreach ($p in $PreserveList) {
            $pLow = ($p -replace "\\", "/").Trim("/").ToLowerInvariant()
            if (-not $pLow) { continue }
            if ($low -eq $pLow -or $low.StartsWith($pLow + "/")) {
                return $true
            }
        }
        return $false
    }

    function Get-TargetBlenderProcesses {
        param([int]$ParentPid, [string]$InstallDir)
        $targetExe = [System.IO.Path]::GetFullPath((Join-Path $InstallDir "blender.exe"))
        $list = @()
        try {
            $pMain = Get-Process -Id $ParentPid -ErrorAction SilentlyContinue
            if ($null -ne $pMain) { $list += $pMain }
        } catch { }

        foreach ($p in (Get-Process -Name "blender" -ErrorAction SilentlyContinue)) {
            if ($p.Id -eq $ParentPid) { continue }
            try {
                if ($p.Path -and ([System.IO.Path]::GetFullPath($p.Path) -ieq $targetExe)) {
                    $list += $p
                }
            } catch { }
        }
        return $list
    }

    try {
        $workDir = [string]$job.work_dir
        $installDir = [string]$job.install_dir
        $downloadDir = Join-Path $workDir "download"
        $stagingDir = Join-Path $workDir "staging"
        $null = [System.IO.Directory]::CreateDirectory($downloadDir)
        $null = [System.IO.Directory]::CreateDirectory($stagingDir)

        $archivePath = Join-Path $downloadDir ([string]$job.asset_name)

        # ---- Step 1: Download ----
        $sync.Phase = "RUNNING"
        $sync.Step = S "win_step_download" "Downloading update package..."
        $sync.Detail = S "win_detail_connecting" "Connecting to server..."
        $sync.Percent = 0.0
        $sync.Indeterminate = $true

        $downloadUrl = [string]$job.download_url
        $fallbackUrl = [string]$job.fallback_url

        try {
            Download-File -Url $downloadUrl -OutFile $archivePath -ExpectedSize ([long]$job.asset_size)
        } catch {
            $ex = $_.Exception
            if ($ex.Message -eq "__CANCELLED__") { throw }

            # If a mirror failed and fallback_url differs, retry directly from GitHub.
            if ($fallbackUrl -and ($fallbackUrl -ne $downloadUrl)) {
                $sync.Detail = S "win_detail_connecting" "Retrying direct download..."
                $sync.Percent = 0.0
                $sync.Indeterminate = $true
                try {
                    Download-File -Url $fallbackUrl -OutFile $archivePath -ExpectedSize ([long]$job.asset_size)
                } catch {
                    $ex2 = $_.Exception
                    if ($ex2.Message -eq "__CANCELLED__") { throw }
                    if ($ex2 -is [System.Net.WebException] -and $null -ne $ex2.Response) {
                        $code = [int]$ex2.Response.StatusCode
                        if ($code -eq 404) { throw "__HTTP_404__" }
                    }
                    throw ("__DOWNLOAD_ERR__:" + $ex2.Message)
                }
            } else {
                if ($ex -is [System.Net.WebException] -and $null -ne $ex.Response) {
                    $code = [int]$ex.Response.StatusCode
                    if ($code -eq 404) { throw "__HTTP_404__" }
                }
                throw ("__DOWNLOAD_ERR__:" + $ex.Message)
            }
        }

        Test-Cancelled

        # ---- Step 2: SHA-256 Verify ----
        $expectedHash = ([string]$job.asset_digest).Trim().ToLowerInvariant()
        if ($expectedHash) {
            $sync.Step = S "win_step_verify" "Verifying file integrity (SHA-256)..."
            $sync.Detail = S "win_detail_verifying" "Computing SHA-256 checksum..."
            $sync.Percent = 0.0
            $sync.Indeterminate = $false

            $actualHash = Compute-Sha256 -FilePath $archivePath
            if ($actualHash -ne $expectedHash) {
                $expShort = if ($expectedHash.Length -ge 12) { $expectedHash.Substring(0, 12) } else { $expectedHash }
                $actShort = if ($actualHash.Length -ge 12) { $actualHash.Substring(0, 12) } else { $actualHash }
                throw ("__SHA256_ERR__:" + $expShort + "|" + $actShort)
            }
        }

        Test-Cancelled

        # ---- Step 3: Extract to Staging (before closing Blender!) ----
        $sync.Step = S "win_step_extract" "Extracting update archive..."
        $sync.Percent = 0.0
        $sync.Indeterminate = $false

        $ext = [System.IO.Path]::GetExtension($archivePath).ToLowerInvariant()
        if ($ext -eq ".zip") {
            Extract-ZipWithProgress -ZipPath $archivePath -DestDir $stagingDir
        } else {
            $sync.OpenFolderPath = $downloadDir
            Extract-NonZip -ArchivePath $archivePath -DestDir $stagingDir -InstallDir $installDir
        }

        Test-Cancelled

        # ---- Step 4: Validate Payload ----
        $sync.Step = S "win_step_validate" "Validating extracted build..."
        $sync.Indeterminate = $true
        $payloadRoot = Find-PayloadRoot -StagingDir $stagingDir
        if (-not $payloadRoot) {
            throw "__NO_BLENDER_EXE__"
        }

        Test-Cancelled

        # ---- Step 5: Close Current Blender Gracefully ----
        $sync.Phase = "WAITING_BLENDER"
        $sync.AllowCloseWindow = $false
        $sync.Step = S "win_step_close_blender" "Closing current Blender instance..."
        $sync.Detail = ""
        $sync.Indeterminate = $true

        $procs = @(Get-TargetBlenderProcesses -ParentPid ([int]$job.pid) -InstallDir $installDir)
        foreach ($p in $procs) {
            try { $null = $p.CloseMainWindow() } catch { }
        }

        $waitSw = [System.Diagnostics.Stopwatch]::StartNew()
        while ($true) {
            $alive = @(Get-TargetBlenderProcesses -ParentPid ([int]$job.pid) -InstallDir $installDir)
            if ($alive.Count -eq 0) { break }

            if ($sync.ForceCloseRequested) {
                foreach ($p in $alive) {
                    try { $p.Kill() } catch { }
                }
                Start-Sleep -Milliseconds 400
                continue
            }

            if ($waitSw.Elapsed.TotalSeconds -ge 4.0) {
                $sync.Step = S "win_step_wait_blender" "Waiting for Blender to close..."
            }
            Start-Sleep -Milliseconds 250
        }

        # Brief settle pause for Windows/AV file handles.
        Start-Sleep -Milliseconds 650

        # ---- Step 6: Replace Program Files Safely ----
        $sync.Phase = "INSTALLING"
        $sync.Step = S "win_step_install" "Installing new version..."
        $sync.Percent = 0.0
        $sync.Indeterminate = $false

        $preserveList = @()
        if ($null -ne $job.preserve_paths) {
            foreach ($pp in $job.preserve_paths) { $preserveList += [string]$pp }
        }

        $payloadRootFull = [System.IO.Path]::GetFullPath($payloadRoot).TrimEnd("\")
        $allFiles = @(Get-ChildItem -LiteralPath $payloadRootFull -File -Recurse)
        $totalFiles = [Math]::Max($allFiles.Count, 1)
        $copiedCount = 0
        $newInstalledFiles = New-Object System.Collections.Generic.List[string]
        $newFileSet = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
        $fmtInstall = S "win_detail_installing" "Copying files ({0} / {1})..."

        foreach ($f in $allFiles) {
            $rel = $f.FullName.Substring($payloadRootFull.Length).TrimStart("\")
            $relNorm = $rel -replace "\\", "/"
            $null = $newInstalledFiles.Add($relNorm)
            $null = $newFileSet.Add($relNorm)

            if (Test-IsPreserved -RelPathNorm $relNorm -PreserveList $preserveList) {
                $copiedCount++
                continue
            }

            $dstPath = Join-Path $installDir $rel
            $dstParent = [System.IO.Path]::GetDirectoryName($dstPath)
            if ($dstParent -and -not (Test-Path -LiteralPath $dstParent)) {
                $null = [System.IO.Directory]::CreateDirectory($dstParent)
            }

            $copied = $false
            $lastErr = $null
            for ($attempt = 1; $attempt -le 6; $attempt++) {
                try {
                    [System.IO.File]::Copy($f.FullName, $dstPath, $true)
                    $copied = $true
                    break
                } catch {
                    $lastErr = $_.Exception
                    Start-Sleep -Milliseconds 400
                }
            }
            if (-not $copied) {
                throw ("__INSTALL_ERR__:" + $lastErr.Message)
            }

            $copiedCount++
            if (($copiedCount % 20 -eq 0) -or ($copiedCount -eq $totalFiles)) {
                $sync.Percent = ($copiedCount * 100.0) / $totalFiles
                $sync.Detail = $fmtInstall -f $copiedCount, $totalFiles
            }
        }

        # Clean up files tracked from the previous updater manifest that no longer exist.
        $sync.Detail = S "win_detail_cleanup" "Cleaning up obsolete files..."
        if ($null -ne $job.previous_installed_files) {
            foreach ($oldRel in $job.previous_installed_files) {
                $oldNorm = ([string]$oldRel -replace "\\", "/").TrimStart("/")
                if (-not $oldNorm) { continue }
                if ($newFileSet.Contains($oldNorm)) { continue }
                if (Test-IsPreserved -RelPathNorm $oldNorm -PreserveList $preserveList) { continue }
                $oldFull = Join-Path $installDir ($oldNorm -replace "/", "\")
                if (Test-Path -LiteralPath $oldFull -PathType Leaf) {
                    try { Remove-Item -LiteralPath $oldFull -Force -ErrorAction SilentlyContinue } catch { }
                }
            }
        }

        # Update persistent updater state JSON.
        $statePath = [string]$job.state_path
        $stateObj = @{}
        if ($statePath -and (Test-Path -LiteralPath $statePath)) {
            try {
                $existingRaw = [System.IO.File]::ReadAllText($statePath, [System.Text.Encoding]::UTF8)
                $existing = $existingRaw | ConvertFrom-Json
                foreach ($prop in $existing.PSObject.Properties) {
                    $stateObj[$prop.Name] = $prop.Value
                }
            } catch { }
        }

        $newExe = Join-Path $installDir "blender.exe"
        $exeMtimeUnix = 0.0
        if (Test-Path -LiteralPath $newExe) {
            $utcWrite = (Get-Item -LiteralPath $newExe).LastWriteTimeUtc
            $epoch = New-Object DateTime (1970, 1, 1, 0, 0, 0, [DateTimeKind]::Utc)
            $exeMtimeUnix = ($utcWrite - $epoch).TotalSeconds
        }

        $stateObj["installed_asset_id"]   = $job.asset_id
        $stateObj["installed_asset_name"] = $job.asset_name
        $stateObj["installed_digest"]     = $job.asset_digest
        $stateObj["installed_size"]       = $job.asset_size
        $stateObj["installed_updated_at"] = $job.asset_updated_at
        $stateObj["recorded_exe_mtime"]   = $exeMtimeUnix
        $stateObj["recorded_build_hash"]  = ""
        $stateObj["ignored_asset_id"]     = $null
        $stateObj["ignored_digest"]       = ""
        $stateObj["installed_files"]      = @($newInstalledFiles)

        if ($statePath) {
            $stateJson = $stateObj | ConvertTo-Json -Depth 6
            [System.IO.File]::WriteAllText($statePath, $stateJson, [System.Text.Encoding]::UTF8)
        }

        # ---- Step 7: Relaunch Updated Blender ----
        $sync.Step = S "win_step_launch" "Update complete! Launching new Blender..."
        $sync.Detail = S "win_detail_done" "Installation finished. Starting Blender..."
        $sync.Percent = 100.0
        $sync.Indeterminate = $false

        if (Test-Path -LiteralPath $newExe) {
            $reopen = [string]$job.reopen_blend
            if ($reopen -and (Test-Path -LiteralPath $reopen)) {
                Start-Process -FilePath $newExe -ArgumentList @($reopen) -WorkingDirectory $installDir
            } else {
                Start-Process -FilePath $newExe -WorkingDirectory $installDir
            }
        }

        $sync.Phase = "SUCCESS"
        $sync.AllowCloseWindow = $true
        $sync.AutoCloseAt = [DateTime]::UtcNow.AddSeconds(1.8)
    }
    catch {
        $msg = $_.Exception.Message
        $sync.AllowCloseWindow = $true
        $sync.Indeterminate = $false

        if ($msg -eq "__CANCELLED__") {
            $sync.Phase = "CANCELLED"
            $sync.ErrorMessage = S "win_err_cancelled" "Update cancelled."
        } elseif ($msg -eq "__HTTP_404__") {
            $sync.Phase = "ERROR"
            $sync.ErrorMessage = S "win_err_404" "Release archive not found (HTTP 404)."
        } elseif ($msg -eq "__NO_RAR_TOOL__") {
            $sync.Phase = "ERROR"
            $sync.ErrorMessage = S "win_err_no_rar_tool" "No RAR extractor found."
        } elseif ($msg -eq "__NO_BLENDER_EXE__") {
            $sync.Phase = "ERROR"
            $sync.ErrorMessage = S "win_err_no_blender_exe" "blender.exe not found in archive."
        } elseif ($msg.StartsWith("__SHA256_ERR__:")) {
            $parts = $msg.Substring(15).Split("|")
            $sync.Phase = "ERROR"
            $sync.ErrorMessage = (S "win_err_sha256" "SHA-256 mismatch: expected {0}, got {1}.") -f $parts[0], $parts[1]
        } elseif ($msg.StartsWith("__DOWNLOAD_ERR__:")) {
            $sync.Phase = "ERROR"
            $sync.ErrorMessage = (S "win_err_download" "Download failed: {0}") -f $msg.Substring(17)
        } elseif ($msg.StartsWith("__INSTALL_ERR__:")) {
            $sync.Phase = "ERROR"
            $sync.ErrorMessage = (S "win_err_install" "Install failed: {0}") -f $msg.Substring(16)
        } else {
            $sync.Phase = "ERROR"
            $sync.ErrorMessage = (S "win_err_extract" "Update failed: {0}") -f $msg
        }
    }
}

# ---------------------------------------------------------------------------
# Worker Lifecycle & WPF DispatcherTimer Wiring
# ---------------------------------------------------------------------------

$script:runspace = $null
$script:psWorker = $null
$script:asyncHandle = $null

function Start-UpdateWorker {
    try {
        if ($null -ne $script:psWorker) { $script:psWorker.Dispose(); $script:psWorker = $null }
        if ($null -ne $script:runspace) { $script:runspace.Close(); $script:runspace.Dispose(); $script:runspace = $null }
    } catch { }

    $sync.CancelRequested = $false
    $sync.ForceCloseRequested = $false
    $sync.ErrorMessage = ""
    $sync.OpenFolderPath = ""
    $sync.Phase = "RUNNING"
    $sync.AllowCloseWindow = $true
    $sync.AutoCloseAt = $null
    $sync.Percent = 0.0
    $sync.Indeterminate = $true
    $sync.Step = Get-Str "win_step_prepare" "Preparing update..."
    $sync.Detail = Get-Str "win_detail_connecting" "Connecting to server..."

    $errPanel.Visibility = "Collapsed"
    $btnRetry.Visibility = "Collapsed"
    $btnOpenFolder.Visibility = "Collapsed"
    $btnForceClose.Visibility = "Collapsed"
    $btnForceClose.IsEnabled = $true
    $btnAction.IsEnabled = $true
    $btnAction.Content = Get-Str "win_btn_cancel" "Cancel"

    $script:runspace = [RunspaceFactory]::CreateRunspace()
    $script:runspace.Open()
    $script:psWorker = [PowerShell]::Create()
    $script:psWorker.Runspace = $script:runspace
    $null = $script:psWorker.AddScript($workerScript).AddArgument($job).AddArgument($sync)
    $script:asyncHandle = $script:psWorker.BeginInvoke()
}

$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(100)
$timer.Add_Tick({
    $txtStep.Text = [string]$sync.Step
    $txtDetail.Text = [string]$sync.Detail
    $progBar.IsIndeterminate = [bool]$sync.Indeterminate
    if (-not $sync.Indeterminate) {
        $p = [Math]::Max(0.0, [Math]::Min(100.0, [double]$sync.Percent))
        $progBar.Value = $p
        $txtPercent.Text = "{0:N0}%" -f $p
    } else {
        $txtPercent.Text = ""
    }

    switch ($sync.Phase) {
        "WAITING_BLENDER" {
            $btnAction.IsEnabled = $false
            $btnAction.Content = Get-Str "win_btn_installing" "Installing..."
            $btnForceClose.Visibility = "Visible"
        }
        "INSTALLING" {
            $btnForceClose.Visibility = "Collapsed"
            $btnAction.IsEnabled = $false
            $btnAction.Content = Get-Str "win_btn_installing" "Installing..."
        }
        "SUCCESS" {
            $btnForceClose.Visibility = "Collapsed"
            $btnAction.IsEnabled = $true
            $btnAction.Content = Get-Str "win_btn_close" "Close"
            if ($null -ne $sync.AutoCloseAt -and [DateTime]::UtcNow -ge $sync.AutoCloseAt) {
                $timer.Stop()
                $window.Close()
            }
        }
        "CANCELLED" {
            $btnForceClose.Visibility = "Collapsed"
            $errPanel.Visibility = "Visible"
            $txtError.Text = [string]$sync.ErrorMessage
            $btnRetry.Visibility = "Visible"
            $btnAction.IsEnabled = $true
            $btnAction.Content = Get-Str "win_btn_close" "Close"
        }
        "ERROR" {
            $btnForceClose.Visibility = "Collapsed"
            $errPanel.Visibility = "Visible"
            $txtError.Text = [string]$sync.ErrorMessage
            $btnRetry.Visibility = "Visible"
            if ($sync.OpenFolderPath -and (Test-Path -LiteralPath $sync.OpenFolderPath)) {
                $btnOpenFolder.Visibility = "Visible"
            }
            $btnAction.IsEnabled = $true
            $btnAction.Content = Get-Str "win_btn_close" "Close"
        }
    }
})

$btnAction.Add_Click({
    if ($sync.Phase -eq "RUNNING") {
        $sync.CancelRequested = $true
        $btnAction.IsEnabled = $false
        $btnAction.Content = Get-Str "win_btn_cancelling" "Cancelling..."
    } elseif ($sync.AllowCloseWindow) {
        $timer.Stop()
        $window.Close()
    }
})

$btnRetry.Add_Click({
    Start-UpdateWorker
})

$btnForceClose.Add_Click({
    $sync.ForceCloseRequested = $true
    $btnForceClose.IsEnabled = $false
})

$btnOpenFolder.Add_Click({
    if ($sync.OpenFolderPath -and (Test-Path -LiteralPath $sync.OpenFolderPath)) {
        Start-Process -FilePath "explorer.exe" -ArgumentList @($sync.OpenFolderPath)
    }
})

$window.Add_Closing({
    param($sender, $e)
    if (-not $sync.AllowCloseWindow) {
        $e.Cancel = $true
        return
    }
    if ($sync.Phase -eq "RUNNING") {
        $sync.CancelRequested = $true
    }
    $timer.Stop()
})

$window.Add_Loaded({
    Start-UpdateWorker
    $timer.Start()
})

$null = $window.ShowDialog()

# Dispose background worker resources cleanly.
try {
    if ($null -ne $script:psWorker) { $script:psWorker.Dispose() }
    if ($null -ne $script:runspace) { $script:runspace.Close(); $script:runspace.Dispose() }
} catch { }

# Schedule cleanup of the temporary working directory on exit (unless user needs downloaded RAR).
$workDirCleanup = [string]$job.work_dir
$keepForManual = ($sync.Phase -eq "ERROR" -and -not [string]::IsNullOrEmpty($sync.OpenFolderPath))
if (-not $keepForManual -and $workDirCleanup -and (Test-Path -LiteralPath $workDirCleanup)) {
    try {
        $cmdArgs = "/c ping -n 3 127.0.0.1 >nul & rmdir /s /q `"$workDirCleanup`""
        Start-Process -FilePath "cmd.exe" -ArgumentList $cmdArgs -WindowStyle Hidden
    } catch { }
}
