$ErrorActionPreference="Stop"
foreach($tag in @('review','support','holds','roll','angles','speed','focus','recount','verify')) {
    $argList = @('-X','utf8',"scripts/validation/${tag}_support_delay_route.py")
    if ($tag -eq 'verify') { $argList += '--write' }
    & python @argList 2>&1 | Tee-Object -FilePath "records/experiments/support-delay-route/$tag.log"
    if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
}

python -X utf8 scripts/validation/triptych_support_delay_route.py --export
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
python -X utf8 scripts/validation/gaps_support_delay_route.py --write
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
