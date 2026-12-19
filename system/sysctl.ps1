# Noah's system controls: volume, mute, screen brightness, lock, sleep. Run by systemControls.ts, one action per
# call, and it prints ONE line of JSON: {"ok":true,...} or {"ok":false,"error":"..."}.
#
#   sysctl.ps1 volume-get | volume-set <0-100> | mute-get | mute-set <0|1> | brightness-get | brightness-set <0-100> | lock | sleep
#
# Windows' own interfaces only (Core Audio for sound, DDC/CI then WMI for brightness), nothing to install.
param([Parameter(Mandatory = $true)][string]$Action, [string]$Value = "")
$ErrorActionPreference = "Stop"

function Out-Json($o) { [Console]::Out.WriteLine(($o | ConvertTo-Json -Compress)) }

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume {
  int RegisterControlChangeNotify(IntPtr p);
  int UnregisterControlChangeNotify(IntPtr p);
  int GetChannelCount(out uint n);
  int SetMasterVolumeLevel(float db, ref Guid ctx);
  int SetMasterVolumeLevelScalar(float level, ref Guid ctx);
  int GetMasterVolumeLevel(out float db);
  int GetMasterVolumeLevelScalar(out float level);
  int SetChannelVolumeLevel(uint ch, float db, ref Guid ctx);
  int SetChannelVolumeLevelScalar(uint ch, float level, ref Guid ctx);
  int GetChannelVolumeLevel(uint ch, out float db);
  int GetChannelVolumeLevelScalar(uint ch, out float level);
  int SetMute([MarshalAs(UnmanagedType.Bool)] bool mute, ref Guid ctx);
  int GetMute([MarshalAs(UnmanagedType.Bool)] out bool mute);
}

[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
  int Activate(ref Guid iid, int clsCtx, IntPtr activationParams, [MarshalAs(UnmanagedType.IUnknown)] out object iface);
}

[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
  int EnumAudioEndpoints(int dataFlow, int stateMask, out IntPtr devices);
  int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice device);
}

[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
class MMDeviceEnumeratorClass { }

public static class NoahAudio {
  static IAudioEndpointVolume Endpoint() {
    var enumerator = (IMMDeviceEnumerator)new MMDeviceEnumeratorClass();
    IMMDevice dev;
    Marshal.ThrowExceptionForHR(enumerator.GetDefaultAudioEndpoint(0, 1, out dev));   // render, multimedia
    Guid iid = typeof(IAudioEndpointVolume).GUID;
    object o;
    Marshal.ThrowExceptionForHR(dev.Activate(ref iid, 23, IntPtr.Zero, out o));       // CLSCTX_ALL
    return (IAudioEndpointVolume)o;
  }
  public static int GetVolume() { float v; Marshal.ThrowExceptionForHR(Endpoint().GetMasterVolumeLevelScalar(out v)); return (int)Math.Round(v * 100); }
  public static void SetVolume(int pct) { Guid g = Guid.Empty; Marshal.ThrowExceptionForHR(Endpoint().SetMasterVolumeLevelScalar(Math.Max(0, Math.Min(100, pct)) / 100f, ref g)); }
  public static bool GetMute() { bool m; Marshal.ThrowExceptionForHR(Endpoint().GetMute(out m)); return m; }
  public static void SetMute(bool m) { Guid g = Guid.Empty; Marshal.ThrowExceptionForHR(Endpoint().SetMute(m, ref g)); }
}

[StructLayout(LayoutKind.Sequential, Pack = 1, CharSet = CharSet.Unicode)]
struct PHYSICAL_MONITOR {
  public IntPtr hPhysicalMonitor;
  [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string szPhysicalMonitorDescription;
}

public static class NoahDisplay {
  delegate bool MonitorEnumProc(IntPtr hMon, IntPtr hdc, IntPtr rect, IntPtr data);
  [DllImport("user32.dll")] static extern bool EnumDisplayMonitors(IntPtr hdc, IntPtr clip, MonitorEnumProc cb, IntPtr data);
  [DllImport("dxva2.dll")] static extern bool GetNumberOfPhysicalMonitorsFromHMONITOR(IntPtr h, out uint n);
  [DllImport("dxva2.dll")] static extern bool GetPhysicalMonitorsFromHMONITOR(IntPtr h, uint n, [Out] PHYSICAL_MONITOR[] arr);
  [DllImport("dxva2.dll")] static extern bool GetMonitorBrightness(IntPtr h, out uint min, out uint cur, out uint max);
  [DllImport("dxva2.dll")] static extern bool SetMonitorBrightness(IntPtr h, uint value);
  [DllImport("dxva2.dll")] static extern bool DestroyPhysicalMonitors(uint n, PHYSICAL_MONITOR[] arr);

  // Calls `each` for every monitor that answers DDC/CI brightness; returns how many did.
  static int ForEachMonitor(Func<IntPtr, uint, uint, uint, bool> each) {
    int answered = 0;
    EnumDisplayMonitors(IntPtr.Zero, IntPtr.Zero, (IntPtr hMon, IntPtr hdc, IntPtr rect, IntPtr data) => {
      uint n;
      if (!GetNumberOfPhysicalMonitorsFromHMONITOR(hMon, out n) || n == 0) return true;
      var arr = new PHYSICAL_MONITOR[n];
      if (!GetPhysicalMonitorsFromHMONITOR(hMon, n, arr)) return true;
      foreach (var m in arr) {
        uint min, cur, max;
        if (GetMonitorBrightness(m.hPhysicalMonitor, out min, out cur, out max)) { if (each(m.hPhysicalMonitor, min, cur, max)) answered++; }
      }
      DestroyPhysicalMonitors(n, arr);
      return true;
    }, IntPtr.Zero);
    return answered;
  }
  // First monitor's brightness as a percent, or -1 if none answers.
  public static int Get() {
    int result = -1;
    ForEachMonitor((h, min, cur, max) => { if (result < 0 && max > min) result = (int)Math.Round((cur - min) * 100.0 / (max - min)); return true; });
    return result;
  }
  // Sets every monitor that answers; returns how many were set.
  public static int Set(int pct) {
    pct = Math.Max(0, Math.Min(100, pct));
    return ForEachMonitor((h, min, cur, max) => max > min && SetMonitorBrightness(h, (uint)(min + Math.Round((max - min) * pct / 100.0))));
  }
}
"@

function Get-Brightness {
  $ddc = [NoahDisplay]::Get()
  if ($ddc -ge 0) { return $ddc }
  try { return [int](Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction Stop | Select-Object -First 1).CurrentBrightness } catch { return -1 }
}

function Set-Brightness([int]$pct) {
  if ([NoahDisplay]::Set($pct) -gt 0) { return $true }
  try {
    $m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop | Select-Object -First 1
    if ($null -eq $m) { return $false }
    Invoke-CimMethod -InputObject $m -MethodName WmiSetBrightness -Arguments @{ Timeout = 1; Brightness = [byte]$pct } | Out-Null
    return $true
  } catch { return $false }
}

try {
  switch ($Action) {
    "volume-get"     { Out-Json @{ ok = $true; volume = [NoahAudio]::GetVolume(); muted = [NoahAudio]::GetMute() } }
    "volume-set"     { [NoahAudio]::SetVolume([int]$Value); Out-Json @{ ok = $true; volume = [NoahAudio]::GetVolume(); muted = [NoahAudio]::GetMute() } }
    "mute-get"       { Out-Json @{ ok = $true; muted = [NoahAudio]::GetMute(); volume = [NoahAudio]::GetVolume() } }
    "mute-set"       { [NoahAudio]::SetMute($Value -eq "1"); Out-Json @{ ok = $true; muted = [NoahAudio]::GetMute(); volume = [NoahAudio]::GetVolume() } }
    "brightness-get" {
      $b = Get-Brightness
      if ($b -lt 0) { Out-Json @{ ok = $false; error = "this screen doesn't let software change its brightness (many external monitors need DDC/CI turned on in their own menu)" } }
      else { Out-Json @{ ok = $true; brightness = $b } }
    }
    "brightness-set" {
      if (-not (Set-Brightness ([int]$Value))) { Out-Json @{ ok = $false; error = "this screen doesn't let software change its brightness (many external monitors need DDC/CI turned on in their own menu)" } }
      else { Out-Json @{ ok = $true; brightness = (Get-Brightness) } }
    }
    "lock"           { Start-Process rundll32.exe -ArgumentList "user32.dll,LockWorkStation"; Out-Json @{ ok = $true } }
    "sleep"          { Start-Process rundll32.exe -ArgumentList "powrprof.dll,SetSuspendState 0,1,0"; Out-Json @{ ok = $true } }
    default          { Out-Json @{ ok = $false; error = "unknown action $Action" } }
  }
} catch {
  Out-Json @{ ok = $false; error = $_.Exception.Message }
}
