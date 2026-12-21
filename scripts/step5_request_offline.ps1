#requires -Version 5.1
<#
.SYNOPSIS
Loopback-only adapter for the shared Step5 SSE client.
.DESCRIPTION
This adapter contains no credentials or production endpoint. Stream parsing,
layered deadlines, cancellation, and receipt generation live in
scripts/step5_request_core.ps1 so offline and production use the same code.
#>
param(
    [int]$DefaultMaxTokens = 32768,
    [double]$TimeoutSeconds = 0,
    [string]$Endpoint,
    [string]$CredentialPath
)

$DefaultEndpoint = $null
$LoopbackOnly = $true
$CredentialMode = 'optional'
. (Join-Path $PSScriptRoot 'step5_request_core.ps1')
