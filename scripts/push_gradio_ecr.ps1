[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Region,
    [Parameter(Mandatory)] [string]$Repository,
    [Parameter(Mandatory)] [ValidatePattern('^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$')] [string]$Tag
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$repositoryUri = & aws ecr describe-repositories --region $Region --repository-names $Repository --query 'repositories[0].repositoryUri' --output text --no-cli-pager
if ($LASTEXITCODE -ne 0 -or -not $repositoryUri -or $repositoryUri -eq 'None') {
    throw "Could not find ECR repository '$Repository' in '$Region'."
}
$registry = ($repositoryUri -split '/', 2)[0]
$image = "${repositoryUri}:$Tag"

& docker build --platform linux/amd64 --tag $image $projectRoot
if ($LASTEXITCODE -ne 0) { throw 'Docker image build failed.' }

$registryPassword = & aws ecr get-login-password --region $Region --no-cli-pager
if ($LASTEXITCODE -ne 0 -or -not $registryPassword) { throw 'Could not get an ECR login token.' }
$registryPassword | & docker login --username AWS --password-stdin $registry
$loginExit = $LASTEXITCODE
Remove-Variable registryPassword
if ($loginExit -ne 0) { throw 'Docker login to ECR failed.' }

& docker push $image
if ($LASTEXITCODE -ne 0) { throw 'Docker image push failed.' }
Write-Output $image
