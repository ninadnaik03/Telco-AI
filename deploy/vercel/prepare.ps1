param([string]$Output = "$PSScriptRoot/../../.vercel-stage")
$ErrorActionPreference = 'Stop'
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
Set-Content -LiteralPath "$stage/requirements.txt" -Value @('fastapi==0.117.1','numpy==2.4.1','pandas>=2.2,<4','shapely>=2.1,<3','Pillow>=11,<13') -Encoding utf8
Set-Content -LiteralPath "$stage/vercel.json" -Value '{"$schema":"https://openapi.vercel.sh/vercel.json","framework":"fastapi","fluid":true,"rewrites":[{"source":"/telco-ai","destination":"/"},{"source":"/telco-ai/","destination":"/"},{"source":"/telco-ai/:path*","destination":"/:path*"}]}' -Encoding utf8
Set-Content -LiteralPath "$stage/.python-version" -Value '3.12' -Encoding utf8
Set-Content -LiteralPath "$stage/.vercelignore" -Value @('**/__pycache__/**','**/*.pyc') -Encoding utf8
foreach ($file in (Get-ChildItem -LiteralPath "$stage/web" -Recurse -File | Where-Object { $_.Extension -in '.html', '.js', '.json' })) {
    $content = [System.IO.File]::ReadAllText($file.FullName)
    $content = $content.Replace('/v1/', '/telco-ai/v1/').Replace('/assets/', '/telco-ai/assets/')
    if ($file.Extension -eq '.html') {
        $content = $content.Replace('href="/"', 'href="/telco-ai/"').Replace('href="/research.html"', 'href="/telco-ai/research.html"').Replace('href="/lab.html"', 'href="/telco-ai/lab.html"')
        $content = $content.Replace('href="/styles.css"', 'href="/telco-ai/styles.css"').Replace('href="/research.css"', 'href="/telco-ai/research.css"').Replace('href="/editorial.css"', 'href="/telco-ai/editorial.css"').Replace('href="/landing.css"', 'href="/telco-ai/landing.css"')
        $content = $content.Replace('src="/app.js"', 'src="/telco-ai/app.js"').Replace('src="/research.js"', 'src="/telco-ai/research.js"')
    }
    if ($file.Name -eq 'app.js') {
        $content = $content.Replace('${location.host}${session.stream_url}', '${location.host}/telco-ai${session.stream_url}')
        $content = $content.Replace('://${location.host}/telco-ai${session.stream_url}', '://telco-ai-nexus.vercel.app/telco-ai${session.stream_url}')
    }
    [System.IO.File]::WriteAllText($file.FullName, $content)
}
Write-Output $stage
