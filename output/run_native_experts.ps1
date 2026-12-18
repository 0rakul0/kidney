param([int]$First=1,[int]$Last=5,[string]$Root='results/native_experts_01')
New-Item -ItemType Directory -Path $Root -Force | Out-Null
foreach($arm in $First..$Last){
  $dest="$Root/E$arm"
  if ((Test-Path $dest) -or (Test-Path "$dest.log")) { throw "Existing run $dest. Use a new -Root." }
  & .venv/Scripts/python.exe -u -m src.segmentation.experiments.distill_native_inner --parents results/native_parents_01 --source results/native_capsule_04 --new-capsule --human soft --architecture $arm --output $dest *> "$dest.log"
  $code=$LASTEXITCODE
  Get-Content "$dest.log" -Tail 3
  if($code -ne 0){exit $code}
}
