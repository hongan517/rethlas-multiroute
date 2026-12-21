#requires -Version 5.1
<#
.SYNOPSIS
Shared Step5 SSE receiver client used by the offline and production wrappers.
.DESCRIPTION
Adapters select endpoint and credential policy. This implementation owns request
validation, layered deadlines, SSE parsing, cancellation, and sanitized receipts.
It records only reasoning character counts, never reasoning text. Heartbeats and
blank lines do not refresh the idle clock.
#>

$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Read-EnvSeconds([string]$Name, [double]$Default) {
    $raw = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrWhiteSpace($raw)) { return $Default }
    $value = 0.0
    if (-not [double]::TryParse($raw, [System.Globalization.NumberStyles]::Float,
            [System.Globalization.CultureInfo]::InvariantCulture, [ref]$value) -or
        $value -le 0 -or [double]::IsNaN($value) -or [double]::IsInfinity($value)) {
        throw "$Name must be a finite positive number."
    }
    return $value
}

$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$client = $null
$handler = $null
$httpContent = $null
$response = $null
$stream = $null
$reader = $null
$model = $null
$finishReason = $null
$usage = $null
$resultText = ''
$reasoningChars = 0
$transport = 'unknown'
$httpStatus = 0
$requestId = $null
$sawDone = $false
$sawValidData = $false
$failureKind = 'unknown'
$terminalState = 'unknown'
$exitStage = 'startup'
$errorMessage = 'unclassified local wrapper failure'
$errorType = $null
$headersMs = $null
$firstEventMs = $null
$firstReasoningMs = $null
$firstContentMs = $null
$lastValidDataMs = $null
$doneMs = $null

try {
    $endpointOverride = -not [string]::IsNullOrWhiteSpace($Endpoint)
    $selectedEndpoint = if ($endpointOverride) { $Endpoint } else { $DefaultEndpoint }
    if ([string]::IsNullOrWhiteSpace($selectedEndpoint)) {
        if ($LoopbackOnly) {
            throw 'A loopback Endpoint is required by this sanitized wrapper.'
        }
        throw 'Set RETHLAS_STEP5_ENDPOINT or pass -Endpoint.'
    }
    $uri = [System.Uri]$selectedEndpoint
    if ($uri.Scheme -notin @('http', 'https')) {
        throw 'Endpoint must use http or https.'
    }
    $isLoopback = $uri.IsLoopback
    if ($uri.Scheme -eq 'http' -and -not $isLoopback) {
        throw 'Plain-http endpoints are restricted to loopback test receivers.'
    }
    if ($LoopbackOnly -and ($uri.Scheme -ne 'http' -or -not $isLoopback)) {
        throw 'This sanitized wrapper accepts loopback HTTP endpoints only.'
    }
    if ($endpointOverride -and $CredentialMode -eq 'required' -and
            [string]::IsNullOrWhiteSpace($CredentialPath)) {
        throw 'Endpoint override requires an explicit test CredentialPath.'
    }

    $firstDataSeconds = Read-EnvSeconds 'RETHLAS_STEP5_FIRST_DATA_TIMEOUT_SECONDS' 90
    $idleSeconds = Read-EnvSeconds 'RETHLAS_STEP5_IDLE_TIMEOUT_SECONDS' 90
    $configuredTotal = Read-EnvSeconds 'RETHLAS_STEP5_TOTAL_TIMEOUT_SECONDS' 480
    $totalSeconds = if ($TimeoutSeconds -gt 0) { [double]$TimeoutSeconds } else { $configuredTotal }
    $cleanupSeconds = Read-EnvSeconds 'RETHLAS_STEP5_CLEANUP_TIMEOUT_SECONDS' 30
    if ($DefaultMaxTokens -le 0 -or $totalSeconds -le 0 -or
        [double]::IsNaN($totalSeconds) -or [double]::IsInfinity($totalSeconds)) {
        throw 'Token and total-time budgets must be finite and positive.'
    }
    $totalDeadline = $stopwatch.Elapsed + [TimeSpan]::FromSeconds($totalSeconds)
    $firstDataDeadline = $stopwatch.Elapsed + [TimeSpan]::FromSeconds($firstDataSeconds)
    $headerDeadline = if ($totalSeconds -le $firstDataSeconds) { $totalDeadline } else { $firstDataDeadline }
    $idleDeadline = $firstDataDeadline

    $raw = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($raw)) {
        throw 'No JSON request was provided on stdin.'
    }
    $request = $raw | ConvertFrom-Json
    if ($null -eq $request -or $null -eq $request.messages) {
        throw 'Request JSON must contain a messages array.'
    }
    $maxTokens = if ($null -ne $request.max_tokens) { [int]$request.max_tokens } else { $DefaultMaxTokens }
    if ($maxTokens -le 0) { throw 'max_tokens must be positive.' }

    $key = $null
    $credPath = $null
    if (-not [string]::IsNullOrWhiteSpace($CredentialPath)) {
        $credPath = $CredentialPath
    } elseif ($CredentialMode -eq 'required') {
        $credPath = [Environment]::GetEnvironmentVariable('RETHLAS_STEP5_CREDENTIAL_PATH')
        if ([string]::IsNullOrWhiteSpace($credPath)) {
            throw 'Set RETHLAS_STEP5_CREDENTIAL_PATH or pass -CredentialPath.'
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($credPath)) {
        if (-not (Test-Path -LiteralPath $credPath)) {
            throw 'Credential file is unavailable.'
        }
        $cred = Import-Clixml -LiteralPath $credPath
        $credential = [System.Net.NetworkCredential]::new($cred.UserName, $cred.Password)
        $key = $credential.Password
        if ([string]::IsNullOrWhiteSpace($key)) {
            throw 'Stored credential is empty.'
        }
    } elseif ($CredentialMode -eq 'required') {
        throw 'A stored credential is required.'
    }

    $bodyObject = @{
        model = 'step-5'
        messages = $request.messages
        max_tokens = $maxTokens
        stream = $true
    }
    if ($null -ne $request.temperature) { $bodyObject['temperature'] = $request.temperature }
    $body = $bodyObject | ConvertTo-Json -Depth 12 -Compress

    Add-Type -AssemblyName System.Net.Http
    $handler = New-Object System.Net.Http.HttpClientHandler
    $handler.UseProxy = $false
    $handler.AllowAutoRedirect = $false
    $client = New-Object System.Net.Http.HttpClient($handler)
    # ResponseHeadersRead returns after headers. Header wait is bounded by the
    # same absolute first-data/total clocks used for body reads below.
    $headerRemaining = ($headerDeadline - $stopwatch.Elapsed).TotalSeconds
    if ($headerRemaining -le 0) {
        $failureKind = if ($totalSeconds -le $firstDataSeconds) { 'total_timeout' } else { 'first_data_timeout' }
        $terminalState = 'unknown'
        $exitStage = $failureKind
        $errorMessage = "Step5 $failureKind elapsed."
        $errorType = 'TimeoutException'
        throw [System.TimeoutException]::new($errorMessage)
    }
    $client.Timeout = [TimeSpan]::FromSeconds($headerRemaining)
    $httpContent = New-Object System.Net.Http.StringContent(
        $body, [System.Text.Encoding]::UTF8, 'application/json')
    $httpRequest = New-Object System.Net.Http.HttpRequestMessage(
        [System.Net.Http.HttpMethod]::Post, $uri)
    $httpRequest.Content = $httpContent
    if (-not [string]::IsNullOrWhiteSpace($key)) {
        $httpRequest.Headers.Authorization = New-Object System.Net.Http.Headers.AuthenticationHeaderValue('Bearer', $key)
    }

    $exitStage = 'connect'
    $response = $client.SendAsync(
        $httpRequest, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead
    ).GetAwaiter().GetResult()
    $headersMs = [int]$stopwatch.ElapsedMilliseconds
    $exitStage = 'headers'
    $httpStatus = [int]$response.StatusCode
    $requestId = $null
    foreach ($headerName in @('x-request-id', 'X-Request-Id', 'request-id')) {
        if ($response.Headers.Contains($headerName)) {
            $requestId = ($response.Headers.GetValues($headerName) | Select-Object -First 1)
            break
        }
    }
    if ($response.IsSuccessStatusCode -and $null -eq $response.Content) {
        throw 'Response has no content body.'
    }

    if (-not $response.IsSuccessStatusCode) {
        $exitStage = 'http_error'
        if ($httpStatus -eq 429) {
            $failureKind = 'rate_limited'
            $errorMessage = 'Step5 receiver returned HTTP 429.'
        } else {
            $failureKind = 'explicit_failure'
            $errorMessage = "Step5 receiver returned HTTP $httpStatus."
        }
        $terminalState = 'confirmed_failure'
        $errorType = 'HttpRequestException'
    } else {
        $mediaType = ''
        if ($null -ne $response.Content.Headers.ContentType) {
            $mediaType = [string]$response.Content.Headers.ContentType.MediaType
        }
        if ($mediaType -eq 'application/json') {
            $transport = 'json'
            $exitStage = 'json_read'
            $text = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
            try { $json = $text | ConvertFrom-Json }
            catch {
                $failureKind = 'malformed_json'
                $terminalState = 'confirmed_failure'
                $exitStage = 'json_parse'
                $errorMessage = 'Step5 receiver returned malformed JSON.'
                $errorType = 'JsonException'
                throw
            }
            $firstEventMs = [int]$stopwatch.ElapsedMilliseconds
            $lastValidDataMs = $firstEventMs
            $choice = $json.choices[0]
            $resultText = [string]$choice.message.content
            $reasoning = [string]$choice.message.reasoning_content
            $reasoningChars = $reasoning.Length
            $model = [string]$json.model
            $finishReason = [string]$choice.finish_reason
            $usage = $json.usage
            $sawDone = $true
            $sawValidData = $true
            $doneMs = [int]$stopwatch.ElapsedMilliseconds
            $exitStage = 'done'
            $failureKind = 'unknown'
            $terminalState = 'unknown'
        } else {
            $transport = 'sse'
            $stream = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
            $reader = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
            $builder = New-Object System.Text.StringBuilder

            while ($true) {
                $now = $stopwatch.Elapsed
                $totalRemaining = ($totalDeadline - $now).TotalSeconds
                if ($totalRemaining -le 0) {
                    $failureKind = 'total_timeout'
                    $terminalState = 'unknown'
                    $exitStage = 'total_timeout'
                    $errorMessage = 'Step5 total transport deadline elapsed.'
                    $errorType = 'TimeoutException'
                    throw [System.TimeoutException]::new($errorMessage)
                }
                $activityRemaining = if ($sawValidData) {
                    ($idleDeadline - $now).TotalSeconds
                } else {
                    ($firstDataDeadline - $now).TotalSeconds
                }
                if ($activityRemaining -le 0) {
                    $failureKind = if ($sawValidData) { 'idle_timeout' } else { 'first_data_timeout' }
                    $terminalState = 'unknown'
                    $exitStage = $failureKind
                    $errorMessage = "Step5 $failureKind elapsed."
                    $errorType = 'TimeoutException'
                    throw [System.TimeoutException]::new($errorMessage)
                }
                $waitSeconds = [Math]::Min($totalRemaining, $activityRemaining)
                $waitMs = [int][Math]::Max(1, [Math]::Ceiling($waitSeconds * 1000))
                $exitStage = 'read'
                try {
                    $task = $reader.ReadLineAsync()
                    if (-not $task.Wait($waitMs)) {
                        $now = $stopwatch.Elapsed
                        if (($totalDeadline - $now).TotalSeconds -le 0) {
                            $failureKind = 'total_timeout'
                        } elseif ($sawValidData) {
                            $failureKind = 'idle_timeout'
                        } else {
                            $failureKind = 'first_data_timeout'
                        }
                        $terminalState = 'unknown'
                        $exitStage = $failureKind
                        $errorMessage = "Step5 $failureKind elapsed."
                        $errorType = 'TimeoutException'
                        throw [System.TimeoutException]::new($errorMessage)
                    }
                    $line = $task.Result
                } catch [System.TimeoutException] {
                    throw
                } catch {
                    $failureKind = 'interrupted_stream'
                    $terminalState = 'unknown'
                    $exitStage = 'read_error'
                    $errorMessage = 'Step5 SSE read was interrupted.'
                    $errorType = 'IOException'
                    throw
                }

                if ($null -eq $line) {
                    $exitStage = 'eof'
                    $failureKind = 'missing_done'
                    $terminalState = 'confirmed_failure'
                    $errorMessage = 'Step5 SSE stream ended before [DONE].'
                    $errorType = 'EndOfStreamException'
                    break
                }
                # SSE comments and blank lines are heartbeats, not valid data.
                if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith(':')) {
                    continue
                }
                if (-not $line.StartsWith('data:')) { continue }
                $data = $line.Substring(5).Trim()
                if ([string]::IsNullOrWhiteSpace($data)) { continue }
                if ($data -eq '[DONE]') {
                    $sawDone = $true
                    $doneMs = [int]$stopwatch.ElapsedMilliseconds
                    $exitStage = 'done'
                    break
                }

                $exitStage = 'json_parse'
                try { $chunk = $data | ConvertFrom-Json }
                catch {
                    $failureKind = 'malformed_json'
                    $terminalState = 'confirmed_failure'
                    $errorMessage = 'Step5 SSE contained malformed JSON.'
                    $errorType = 'JsonException'
                    throw
                }
                $sawValidData = $true
                $eventMs = [int]$stopwatch.ElapsedMilliseconds
                if ($null -eq $firstEventMs) { $firstEventMs = $eventMs }
                $lastValidDataMs = $eventMs
                if ($null -ne $chunk.error) {
                    $failureKind = 'explicit_failure'
                    $terminalState = 'confirmed_failure'
                    $exitStage = 'explicit_failure'
                    $errorMessage = 'Step5 SSE reported an explicit error.'
                    $errorType = 'Step5Error'
                    throw [System.InvalidOperationException]::new($errorMessage)
                }
                if ($null -ne $chunk.model) { $model = [string]$chunk.model }
                if ($null -ne $chunk.usage) { $usage = $chunk.usage }
                if ($null -ne $chunk.finish_reason) { $finishReason = [string]$chunk.finish_reason }
                if ($null -ne $chunk.choices -and $chunk.choices.Count -gt 0) {
                    $choice = $chunk.choices[0]
                    if ($null -ne $choice.delta -and $null -ne $choice.delta.reasoning_content) {
                        $reasoningPiece = [string]$choice.delta.reasoning_content
                        if ($reasoningPiece.Length -gt 0) {
                            $reasoningChars += $reasoningPiece.Length
                            if ($null -eq $firstReasoningMs) { $firstReasoningMs = $eventMs }
                            $idleDeadline = $stopwatch.Elapsed + [TimeSpan]::FromSeconds($idleSeconds)
                        }
                    }
                    if ($null -ne $choice.delta -and $null -ne $choice.delta.content) {
                        $contentPiece = [string]$choice.delta.content
                        if ($contentPiece.Length -gt 0) {
                            [void]$builder.Append($contentPiece)
                            if ($null -eq $firstContentMs) { $firstContentMs = $eventMs }
                            $idleDeadline = $stopwatch.Elapsed + [TimeSpan]::FromSeconds($idleSeconds)
                        }
                    }
                    if ($null -ne $choice.finish_reason) {
                        $finishReason = [string]$choice.finish_reason
                    }
                }
            }
            $resultText = $builder.ToString()
        }
    }

    if ($failureKind -eq 'unknown') {
        if (-not $sawDone) {
            $failureKind = 'missing_done'
            $terminalState = 'confirmed_failure'
            $errorMessage = 'Step5 SSE stream ended before [DONE].'
        } elseif ([string]::IsNullOrWhiteSpace($resultText)) {
            if ($reasoningChars -gt 0 -and $finishReason -eq 'length') {
                $failureKind = 'reasoning_only_length'
                $errorMessage = 'Step5 produced reasoning tokens but no assistant content.'
            } else {
                $failureKind = 'empty_stream'
                $errorMessage = 'Step5 SSE stream contained no assistant content.'
            }
            $terminalState = 'confirmed_failure'
        } elseif ($finishReason -eq 'length') {
            $failureKind = 'truncated_content'
            $terminalState = 'confirmed_failure'
            $errorMessage = 'Step5 assistant content was truncated.'
        } else {
            $failureKind = 'none'
            $terminalState = 'confirmed'
            $exitStage = 'done'
        }
    }
}
catch {
    if ($failureKind -eq 'unknown') {
        if ($exitStage -eq 'connect' -or $exitStage -eq 'headers') {
            $headerBudget = [Math]::Min($totalSeconds, $firstDataSeconds)
            if ($stopwatch.Elapsed.TotalSeconds -ge ($headerBudget - 0.25)) {
                $failureKind = if ($totalSeconds -le $firstDataSeconds) { 'total_timeout' } else { 'first_data_timeout' }
                $exitStage = $failureKind
                $errorMessage = "Step5 $failureKind elapsed."
                $errorType = 'TimeoutException'
            } else {
                $errorType = $_.Exception.GetType().FullName
                $errorMessage = 'Unclassified local Step5 wrapper failure.'
            }
        } else {
            $errorType = $_.Exception.GetType().FullName
            $errorMessage = 'Unclassified local Step5 wrapper failure.'
        }
        $terminalState = 'unknown'
    }
    if ($exitStage -eq 'startup' -or $exitStage -eq 'connect') {
        $terminalState = 'unknown'
    }
}
finally {
    $stopwatch.Stop()
    if ($null -ne $reader) { $reader.Dispose() }
    if ($null -ne $stream) { $stream.Dispose() }
    if ($null -ne $response) { $response.Dispose() }
    if ($null -ne $httpContent) { $httpContent.Dispose() }
    if ($null -ne $client) { $client.Dispose() }
    if ($null -ne $handler) { $handler.Dispose() }
    Remove-Variable key, cred, credential, reasoning, reasoningPiece -ErrorAction SilentlyContinue
}

$phaseTiming = [ordered]@{
    headers_ms = $headersMs
    first_event_ms = $firstEventMs
    first_reasoning_ms = $firstReasoningMs
    first_content_ms = $firstContentMs
    last_valid_data_ms = $lastValidDataMs
    done_ms = $doneMs
    exit_stage = $exitStage
}
$receipt = [ordered]@{
    ok = ($failureKind -eq 'none')
    http_status = $httpStatus
    request_id = $requestId
    elapsed_ms = [int]$stopwatch.ElapsedMilliseconds
    model = $model
    finish_reason = $finishReason
    usage = $usage
    content = $resultText
    reasoning_chars = $reasoningChars
    content_chars = $resultText.Length
    transport = $transport
    done_received = $sawDone
    stream_complete = ($sawDone -and $failureKind -ne 'interrupted_stream')
    failure_kind = $failureKind
    terminal_state = $terminalState
    error = $errorMessage
    error_type = $errorType
    phase_timing = $phaseTiming
    deadlines = [ordered]@{
        first_data_timeout_seconds = $firstDataSeconds
        idle_timeout_seconds = $idleSeconds
        total_timeout_seconds = $totalSeconds
        cleanup_timeout_seconds = $cleanupSeconds
    }
}
$receipt | ConvertTo-Json -Depth 12
if ($failureKind -eq 'none') { exit 0 } else { exit 1 }
