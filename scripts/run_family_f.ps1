param([int]$First=0,[int]$Last=6,[string]$Root='results/family_f_01')
New-Item -ItemType Directory -Path $Root -Force | Out-Null
foreach($arm in $First..$Last){
    $dest="$Root/F$arm"
    if ((Test-Path $dest) -or (Test-Path "$dest.log")) { throw "Existing run $dest" }
    & .venv/Scripts/python.exe -u -m src.segmentation.experiments.train_family_f $arm --root $Root *> "$dest.log"
    $code=$LASTEXITCODE
    Get-Content "$dest.log" -Tail 3
    if($code -ne 0){exit $code}
}
