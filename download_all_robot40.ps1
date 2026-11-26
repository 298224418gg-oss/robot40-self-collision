$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$api = 'https://data.mendeley.com/public-api/datasets/5xkxwbc6wr'
$headers = @{ Accept = 'application/vnd.mendeley-public-dataset.1+json' }
$folders = Invoke-RestMethod -Uri "$api/folders/1" -Headers $headers
$robotRoot = $folders | Where-Object { $_.name -eq 'robot40' } | Select-Object -First 1
if (-not $robotRoot) { throw 'Robot40 folder missing' }
$sizes = @('data_100k','data_200k','data_500k','data_1M','data_2M','data_5M')
$log = @()
foreach ($size in $sizes) {
    $outer = $folders | Where-Object { $_.parent_id -eq $robotRoot.id -and $_.name -eq $size } | Select-Object -First 1
    $inner = $folders | Where-Object { $_.parent_id -eq $outer.id -and $_.name -eq 'joints_data' } | Select-Object -First 1
    if (-not $inner) { throw "joints_data folder missing for $size" }
    $url = "$api/files?folder_id=$($inner.id)&version=1&`$start=0&`$limit=1000"
    $files = Invoke-RestMethod -Uri $url -Headers $headers
    $dir = Join-Path $root "data\raw\robot40_$($size.Replace('data_',''))"
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    foreach ($item in $files) {
        $path = Join-Path $dir $item.filename
        if (-not (Test-Path -LiteralPath $path)) {
            Write-Host "Downloading $size/$($item.filename) ($($item.size) bytes)"
            Invoke-WebRequest -Uri $item.content_details.download_url -OutFile $path
        }
        $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $item.content_details.sha256_hash) { throw "SHA256 mismatch: $path" }
        Write-Host "Verified $size/$($item.filename)"
        $log += [PSCustomObject]@{size=$size; file=$item.filename; sha256=$actual; bytes=$item.size; url=$item.content_details.download_url}
    }
}
$log | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $root 'data\raw\robot40_manifest.json') -Encoding utf8
