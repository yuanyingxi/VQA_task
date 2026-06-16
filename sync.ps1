<#
.VERSION 1.2
  AutoDL Remote Sync Script - Local OpenCode + Remote GPU Training

  Uses tar + scp (no rsync needed). Avoids pipe issues on Windows.

  Usage:
    .\sync.ps1 push        Push code to remote
    .\sync.ps1 pull        Pull logs/checkpoints back to local
    .\sync.ps1 both        Push then pull (most common)
    .\sync.ps1 test        Test SSH connection + GPU status
#>

# ==================================================
# CONFIG - Edit these to match your AutoDL instance
# ==================================================
$REMOTE_USER  = "root"
$REMOTE_HOST  = "connect.bjb1.seetacloud.com"
$REMOTE_PATH  = "/root/autodl-tmp/code/VQA_task"
$SSH_PORT     = 28932

$REMOTE_SSH   = "${REMOTE_USER}@${REMOTE_HOST}"

# Local project path (auto-detected as script location)
$LOCAL_PATH   = Split-Path -Parent $MyInvocation.MyCommand.Path

# ==================================================
# SCRIPT LOGIC - No need to edit below
# ==================================================

function Push-Code {
    Write-Host "`n===== Sync: Local -> Remote =====" -ForegroundColor Cyan

    # Ensure remote target dir exists
    ssh -p $SSH_PORT $REMOTE_SSH "mkdir -p $REMOTE_PATH"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] Cannot create remote directory" -ForegroundColor Red
        return
    }

    # Create temp tar archive (avoids pipe issues)
    $tmpFile = Join-Path $env:TEMP "vqa_sync_$(Get-Random).tar.gz"
    Write-Host "Creating archive: $tmpFile" -ForegroundColor Yellow

    tar -czf $tmpFile `
        --exclude=".git" --exclude="__pycache__" --exclude="*.pyc" `
        --exclude="data" --exclude="checkpoints" --exclude="logs" `
        --exclude=".omo" --exclude="outputs" --exclude="figures" `
        -C "$LOCAL_PATH" .

    if ($LASTEXITCODE -ne 0 -or !(Test-Path $tmpFile)) {
        Write-Host "[FAIL] Archive creation failed" -ForegroundColor Red
        return
    }

    $size = "{0:N2} MB" -f ((Get-Item $tmpFile).Length / 1MB)
    Write-Host "Archive size: $size. Uploading..." -ForegroundColor Yellow

    # SCP the archive to remote
    scp -P $SSH_PORT $tmpFile "${REMOTE_SSH}:${REMOTE_PATH}/_sync_tmp.tar.gz"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] Upload failed" -ForegroundColor Red
        Remove-Item $tmpFile -Force
        return
    }

    # Extract on remote and clean up
    Write-Host "Extracting on remote..." -ForegroundColor Yellow
    ssh -p $SSH_PORT $REMOTE_SSH "cd $REMOTE_PATH && tar -xzf _sync_tmp.tar.gz && rm -f _sync_tmp.tar.gz && echo 'EXTRACT_OK'"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[OK] Push complete" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] Extraction on remote failed" -ForegroundColor Red
    }

    # Clean up local temp
    Remove-Item $tmpFile -Force
}

function Pull-Logs {
    Write-Host "`n===== Sync: Remote -> Local =====" -ForegroundColor Cyan

    # Pull logs
    $log_dest = "$LOCAL_PATH/logs/"
    New-Item -ItemType Directory -Force -Path $log_dest | Out-Null
    Write-Host "Pulling logs to $log_dest" -ForegroundColor Yellow

    $tmpFile = Join-Path $env:TEMP "vqa_logs_$(Get-Random).tar.gz"

    # Remote creates archive, then SCP back
    ssh -p $SSH_PORT $REMOTE_SSH "tar -czf $REMOTE_PATH/_logs_tmp.tar.gz -C $REMOTE_PATH/logs ."
    scp -P $SSH_PORT "${REMOTE_SSH}:${REMOTE_PATH}/_logs_tmp.tar.gz" $tmpFile
    ssh -p $SSH_PORT $REMOTE_SSH "rm -f $REMOTE_PATH/_logs_tmp.tar.gz"

    tar -xzf $tmpFile -C "$log_dest"
    Remove-Item $tmpFile -Force

    # Pull best checkpoints
    $ckpt_dest = "$LOCAL_PATH/checkpoints/"
    New-Item -ItemType Directory -Force -Path $ckpt_dest | Out-Null
    Write-Host "Pulling best checkpoints to $ckpt_dest" -ForegroundColor Yellow

    $tmpCkpt = Join-Path $env:TEMP "vqa_ckpt_$(Get-Random).tar.gz"
    ssh -p $SSH_PORT $REMOTE_SSH "find $REMOTE_PATH/checkpoints -name 'best.pt' -exec tar -czf $REMOTE_PATH/_ckpt_tmp.tar.gz {} +"
    scp -P $SSH_PORT "${REMOTE_SSH}:${REMOTE_PATH}/_ckpt_tmp.tar.gz" $tmpCkpt
    ssh -p $SSH_PORT $REMOTE_SSH "rm -f $REMOTE_PATH/_ckpt_tmp.tar.gz"

    if (Test-Path $tmpCkpt) {
        tar -xzf $tmpCkpt -C "$LOCAL_PATH"
        Remove-Item $tmpCkpt -Force
    }

    Write-Host "[OK] Pull complete" -ForegroundColor Green
}

function Test-Connection {
    Write-Host "`n===== Testing SSH Connection =====" -ForegroundColor Cyan
    ssh -p $SSH_PORT -o ConnectTimeout=5 $REMOTE_SSH "echo '--- Connection OK ---' && nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo '(nvidia-smi not available, CPU only?)'"
}

function Show-Help {
    Write-Host @"
Usage: .\sync.ps1 [command]

Commands:
  push      Push local code to AutoDL
  pull      Pull remote logs/models back to local
  both      Push then pull (daily workflow)
  test      Test SSH connection + check GPU

Examples:
  .\sync.ps1 both    # push code then pull logs
  .\sync.ps1 push    # only push code
  .\sync.ps1 pull    # only pull logs
  .\sync.ps1 test    # check connection

"@
}

# ===== Entry Point =====
switch ($args[0]) {
    "push"  { Push-Code }
    "pull"  { Pull-Logs }
    "both"  { Push-Code; Pull-Logs }
    "test"  { Test-Connection }
    default { Show-Help }
}
