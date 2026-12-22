#!/usr/bin/env bash
# Optional host-side AMD Strix Halo (gfx1151) power/DPM tuning helper.
# Run explicitly outside the inference engine — dsv41-loom-serve never invokes sudo or writes sysfs.
#
# Usage:
#   ./tools/strix-halo-power.sh status
#   sudo ./tools/strix-halo-power.sh boost   # amdgpu dpm=high + cpufreq EPP=power (short prefill bursts)
#   sudo ./tools/strix-halo-power.sh auto    # restore amdgpu dpm=auto + cpufreq EPP=balance_performance
#   sudo ./tools/strix-halo-power.sh perf    # cpufreq governor=performance + dpm=auto (sustained serving)
set -euo pipefail

cmd="${1:-status}"

show_status() {
  echo "=== AMD GPU DPM ==="
  for p in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
    [ -e "$p" ] && printf "  %s = %s\n" "$p" "$(cat "$p")"
  done
  echo "=== CPU Governor / EPP ==="
  if [ -e /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
    printf "  governor (unique): %s\n" "$(sort -u /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null | tr '\n' ' ')"
  fi
  if [ -e /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference ]; then
    printf "  EPP      (unique): %s\n" "$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference 2>/dev/null | tr '\n' ' ')"
  fi
  if command -v powerprofilesctl >/dev/null 2>&1; then
    printf "  powerprofilesctl : %s\n" "$(powerprofilesctl get 2>/dev/null || echo unavailable)"
  fi
}

require_root() {
  if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: '$cmd' writes to /sys and requires root (run with: sudo $0 $cmd)" >&2
    exit 1
  fi
}

set_dpm() {
  local val="$1"
  for p in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
    [ -w "$p" ] && printf '%s\n' "$val" > "$p"
  done
}

set_epp() {
  local val="$1"
  for p in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    [ -w "$p" ] && printf '%s\n' "$val" > "$p"
  done
}

set_gov() {
  local val="$1"
  for p in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
    [ -w "$p" ] && printf '%s\n' "$val" > "$p"
  done
}

case "$cmd" in
  status)
    show_status
    ;;
  boost)
    require_root
    set_dpm high
    set_epp power
    show_status
    ;;
  auto)
    require_root
    set_dpm auto
    set_epp balance_performance
    show_status
    ;;
  perf)
    require_root
    set_gov performance
    set_dpm auto
    show_status
    ;;
  *)
    echo "Usage: $0 {status|boost|auto|perf}" >&2
    exit 2
    ;;
esac
