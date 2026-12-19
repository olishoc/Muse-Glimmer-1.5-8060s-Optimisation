# Samples Windows Energy Meter power (mW) for APU, GPU and CPU about every 0.5 s.
# Each line: unix_seconds,apu_mw,gpu_mw,cpu_mw
param([string]$Out)
$c = '\Energy Meter(apu power)\Power', '\Energy Meter(gpu power)\Power', '\Energy Meter(cpu power)\Power'
while ($true) {
  $v = @{}
  foreach ($s in (Get-Counter -Counter $c -ErrorAction SilentlyContinue).CounterSamples) { $v[$s.InstanceName] = $s.CookedValue }
  $t = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
  Add-Content -Path $Out -Value ("{0:F3},{1:F0},{2:F0},{3:F0}" -f $t, $v['apu power'], $v['gpu power'], $v['cpu power'])
  Start-Sleep -Milliseconds 400
}
