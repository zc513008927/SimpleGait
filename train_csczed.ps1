param(
    [string]$ProjectRoot = $PSScriptRoot,
    [int[]]$TrainBatchSize
)

$ErrorActionPreference = 'Stop'
if ($null -ne $TrainBatchSize) {
    if ($TrainBatchSize.Count -ne 2 -or $TrainBatchSize[0] -lt 2 -or $TrainBatchSize[1] -lt 2) {
        throw "Use -TrainBatchSize P,K with two integers of at least 2, for example 8,4."
    }
    if (($TrainBatchSize[0] * $TrainBatchSize[1]) % 2 -ne 0) {
        throw "P * K must be divisible by 2 for dual-GPU training."
    }
}

$configs = @(

    'SimpleGait_LPF_sgso_0.9_1.2_14-20'
    'SimpleGait_PLUS_sgso_0.9_1.2_14-20'
) | ForEach-Object { './configs/simplegait/CSCZED/sgso/{0}.yaml' -f $_ }

Push-Location -LiteralPath $ProjectRoot
try {
    if (-not (Test-Path -LiteralPath './opengait/main.py' -PathType Leaf)) {
        throw "Missing training entry point: ./opengait/main.py"
    }
    $availableConfigs = @(
        foreach ($cfg in $configs) {
            if (Test-Path -LiteralPath $cfg -PathType Leaf) {
                $cfg
            } else {
                Write-Warning "Skipping missing config: $cfg"
            }
        }
    )
    if ($availableConfigs.Count -eq 0) {
        throw "No CSCZED training configurations found under ./configs/simplegait/csczed."
    }

    $env:CUDA_VISIBLE_DEVICES = '0,1'
    $env:USE_LIBUV = '0'
    $env:TORCH_DISABLE_SHARE_RDZV_TCP_STORE = '1'
    $launchOptions = @(
        '-m', 'torch.distributed.run'
        '--nproc-per-node=2'
        '--rdzv-backend=c10d'
        '--rdzv-conf=store_type=file'
        '--local-addr=127.0.0.1'
        'opengait/main.py'
    )
    $trainOptions = @('--phase', 'train')
    if ($null -ne $TrainBatchSize) {
        $trainOptions += @('--train-batch-size', $TrainBatchSize[0], $TrainBatchSize[1])
        Write-Host "Training batch override $($TrainBatchSize[0]) x $($TrainBatchSize[1])."
    }
    foreach ($cfg in $availableConfigs) {
        Write-Host "Starting $cfg"
        & python @launchOptions --cfgs $cfg @trainOptions
        if ($LASTEXITCODE -ne 0) {
            throw "Training failed for $cfg (exit code $LASTEXITCODE)."
        }
    }
} finally {
    Pop-Location
}
