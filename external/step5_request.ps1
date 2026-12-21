#requires -Version 5.1
<#
.SYNOPSIS
Production adapter for the shared Step5 SSE client.
.DESCRIPTION
Endpoint and credential path are read from RETHLAS_STEP5_ENDPOINT and
RETHLAS_STEP5_CREDENTIAL_PATH unless explicitly passed. All request validation,
stream parsing, layered deadlines, cancellation, and receipt generation are
delegated to scripts/step5_request_core.ps1. Explicit endpoint overrides require
an explicit credential; environment defaults receive the same scheme and
loopback validation, and plain HTTP is loopback-only.
#>
param(
    [int]$DefaultMaxTokens = 8192,
    [double]$TimeoutSeconds = 600,
    [string]$Endpoint,
    [string]$CredentialPath
)

$DefaultEndpoint = [Environment]::GetEnvironmentVariable('RETHLAS_STEP5_ENDPOINT')
$LoopbackOnly = $false
$CredentialMode = 'required'
. (Join-Path (Split-Path $PSScriptRoot -Parent) 'scripts/step5_request_core.ps1')
