param(
    [string]$Output = "$PSScriptRoot/../../.vercel-stage",
    [string]$BasePath = '/telco-ai',
    [string]$ApiOrigin = '',
    [string]$WebSocketOrigin = ''
)
$ErrorActionPreference = 'Stop'
$BasePath = $BasePath.TrimEnd('/')
if ($BasePath -and ($BasePath -notmatch '^/[a-zA-Z0-9/_-]+$' -or $BasePath.Contains('..'))) {
    throw 'BasePath must be an absolute URL path.'
}
foreach ($origin in @($ApiOrigin, $WebSocketOrigin)) {
    if ($origin -and $origin -notmatch '^https://[a-zA-Z0-9.-]+(?::[0-9]+)?$') {
        throw 'API and WebSocket origins must be HTTPS origins without a path.'
    }
}
if ($BasePath -and (-not $ApiOrigin -or -not $WebSocketOrigin)) {
    throw 'Prefixed deployment requires explicit API and WebSocket origins.'
}
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$stage = [System.IO.Path]::GetFullPath($Output)
if (-not $stage.StartsWith($root + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Deployment stage must be inside the repository.'
}
if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
New-Item -ItemType Directory -Path $stage | Out-Null
Copy-Item -LiteralPath "$root/src" -Destination "$stage/src" -Recurse
Copy-Item -LiteralPath "$root/web" -Destination "$stage/web" -Recurse
New-Item -ItemType Directory -Path "$stage/docs", "$stage/experiments/external" -Force | Out-Null
Copy-Item -LiteralPath "$root/docs/dataset-registry.json" -Destination "$stage/docs/"
foreach ($name in 'live_pm_multi_horizon.json', 'spotlight_sample_validation.json') {
    $source = "$root/experiments/external/$name"
    if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination "$stage/experiments/external/" }
}
Set-Content -LiteralPath "$stage/app.py" -Value 'from src.api.app import app' -Encoding utf8
Set-Content -LiteralPath "$stage/requirements.txt" -Value @('fastapi==0.117.1','numpy==2.4.1','pandas>=2.2,<4','scikit-learn>=1.5,<2','shapely>=2.1,<3','Pillow>=11,<13','websockets>=13,<18') -Encoding utf8
$vercel = @{ '$schema' = 'https://openapi.vercel.sh/vercel.json'; framework = 'fastapi'; fluid = $true }
if ($BasePath) {
    $vercel.rewrites = @(
        @{ source = $BasePath; destination = '/' },
        @{ source = "$BasePath/"; destination = '/' },
        @{ source = "$BasePath/:path*"; destination = '/:path*' }
    )
}
Set-Content -LiteralPath "$stage/vercel.json" -Value ($vercel | ConvertTo-Json -Depth 6 -Compress) -Encoding utf8
Set-Content -LiteralPath "$stage/.python-version" -Value '3.12' -Encoding utf8
Set-Content -LiteralPath "$stage/.vercelignore" -Value @('**/__pycache__/**','**/*.pyc') -Encoding utf8
$runtimeConfig = @{ basePath = $BasePath; apiOrigin = $ApiOrigin; webSocketOrigin = $WebSocketOrigin } | ConvertTo-Json -Compress
Set-Content -LiteralPath "$stage/web/runtime-config.mjs" -Value "export const runtimeConfig = $runtimeConfig;" -Encoding utf8
foreach ($file in (Get-ChildItem -LiteralPath "$stage/web" -Recurse -File | Where-Object { $_.Extension -eq '.html' })) {
    $content = [System.IO.File]::ReadAllText($file.FullName)
    if ($BasePath) { $content = $content.Replace('href="/', ('href="' + $BasePath + '/')).Replace('src="/', ('src="' + $BasePath + '/')) }
    [System.IO.File]::WriteAllText($file.FullName, $content)
}
Write-Output $stage
