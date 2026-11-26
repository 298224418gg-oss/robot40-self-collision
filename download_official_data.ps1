$ErrorActionPreference = 'Stop'
$base = Join-Path $PSScriptRoot 'data\raw'
$files = @(
    @{ kind='robot40_1M'; name='train_data.csv'; id='953f9667-11c5-4bf3-abfd-bc5bae23c052'; sha='1d45cda6db9a1bfc97e08ec720e27a57a410334a6b1374c769161a1da9eb9260' },
    @{ kind='robot40_1M'; name='test_data.csv'; id='94376d25-91a3-4700-be88-b764a05ea39f'; sha='5ed6070cf58dc01bbca40f58e41d15ff514cc33a5e1086b2cbfc20f40a3259c1' },
    @{ kind='robot40_1M'; name='val_data.csv'; id='4c14ac31-dcba-4abc-87d1-423ddcf1913a'; sha='f6f579aad4ad1fe1cc6cd58878b5b0daddca24750508c28480d8be4f711ae7c0' },
    @{ kind='synthetic_2D'; name='train_data.csv'; id='c68483e6-8dcc-4a03-92e3-e2fc5a792ef3'; sha='8f0bd02950bbf8f722987ca4218005b5f521a2204fb5125541f7bf19d8c69d55' },
    @{ kind='synthetic_2D'; name='test_data.csv'; id='3b0e3258-7698-4022-84be-272ae394cc70'; sha='de40ed722195a1bfc1471bca11544595b31487976ec6cda73c4adcddc5b0e1e2' },
    @{ kind='synthetic_2D'; name='val_data.csv'; id='64f525bb-d99c-4172-bee6-3f19ee688e6b'; sha='9a7460fe605672b57a06e447368ad3ec18895228bf8cb58e733e2fee496b3797' },
    @{ kind='synthetic_2D'; name='data_100k.txt'; id='2b0d3461-4489-487f-b769-097c0a1a8e33'; sha='8510dca3f44f971347732bcc0f12c2c8de6fcf7c627624705c3b7cb27afc2629' },
    @{ kind='synthetic_2D'; name='class2d_100k.png'; id='15e01379-c51b-4dd8-990d-29fc0d2eb8b2'; sha='ef9cb95976752cd420a36a422fa7733626cd04beb3096899a0ad95dbf4738261' }
)
foreach ($item in $files) {
    $dir = Join-Path $base $item.kind
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $path = Join-Path $dir $item.name
    if (-not (Test-Path -LiteralPath $path)) {
        $url = "https://data.mendeley.com/public-files/datasets/5xkxwbc6wr/files/$($item.id)/file_downloaded"
        Write-Host "Downloading $($item.kind)/$($item.name)"
        Invoke-WebRequest -Uri $url -OutFile $path
    }
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $item.sha) { throw "SHA256 mismatch: $path ($actual)" }
    Write-Host "Verified $($item.kind)/$($item.name)"
}
