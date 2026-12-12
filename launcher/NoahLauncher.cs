// N.O.A.H. launcher — a tray app that does what typing `npm run dev` does,
// without needing a terminal: starts Ollama + SearXNG (via the existing
// scripts/ensure-*.ts), starts the server, opens the UI once it's ready, and
// on Quit shuts Noah down gracefully (same Ctrl+C path as a terminal, so the
// session still gets archived and the speech/vision services get stopped).
// Closing Noah's window quits too.
//
// Built with the C# compiler that ships with Windows (see build.ps1), so it
// has no install requirements. Kept to C# 5 syntax for that reason.
//
// The exe must live in the repo root (next to server.ts).

using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Management;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

namespace Noah
{
    static class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
            bool background = Array.IndexOf(args, "--background") >= 0;
            bool quit = Array.IndexOf(args, "--quit") >= 0;
            bool createdNew;
            using (Mutex mutex = new Mutex(true, "NOAH_Launcher_SingleInstance", out createdNew))
            {
                if (quit)
                {
                    // `Noah.exe --quit` asks the running instance to shut Noah down
                    // gracefully and exit (same as the tray menu's Quit).
                    if (!createdNew)
                    {
                        EventWaitHandle ev = new EventWaitHandle(false, EventResetMode.AutoReset, TrayApp.QuitEventName);
                        ev.Set();
                    }
                    return;
                }

                if (!createdNew)
                {
                    // Already running — ask that instance to bring its window up
                    // (unless this was an autostart duplicate).
                    if (!background)
                    {
                        EventWaitHandle ev = new EventWaitHandle(false, EventResetMode.AutoReset, TrayApp.OpenEventName);
                        ev.Set();
                    }
                    return;
                }

                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new TrayApp(background));
            }
        }
    }

    class TrayApp : ApplicationContext
    {
        public const string QuitEventName = "NOAH_Launcher_Quit";
        public const string OpenEventName = "NOAH_Launcher_Open";
        const string Url = "http://localhost:3000";
        const string RunKey = @"Software\Microsoft\Windows\CurrentVersion\Run";
        const string RunValueName = "NOAH";
        const long MaxLogBytes = 5 * 1024 * 1024;

        readonly string root;
        readonly string logPath;
        readonly string nodeExe;
        readonly string tsxCli;
        readonly SynchronizationContext ui;
        readonly NotifyIcon tray;
        readonly ToolStripMenuItem statusItem;
        readonly ToolStripMenuItem restartItem;
        readonly ToolStripMenuItem startupItem;
        readonly System.Windows.Forms.Timer pollTimer;
        readonly object logLock = new object();

        Process server;
        Process ensureProc;
        volatile bool cancelStart;
        volatile bool stopping;
        volatile bool busy;          // a start/stop/restart sequence is in flight
        bool external;               // something else (e.g. a dev terminal) already runs Noah
        bool announced;              // "ready" balloon / browser-open already done this launch
        bool openWhenReady;
        string state = "starting";
        int pollInFlight;
        readonly System.Windows.Forms.Timer windowTimer;
        bool watchWindow;            // an app window has been asked for
        IntPtr uiWindow;             // that window, once it has appeared
        int windowMisses;
        bool quitting;

        public TrayApp(bool background)
        {
            // Application.Run hasn't installed a context yet at this point, so
            // SynchronizationContext.Current would be null here.
            ui = new WindowsFormsSynchronizationContext();
            root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            openWhenReady = !background;

            if (!File.Exists(Path.Combine(root, "server.ts")))
            {
                MessageBox.Show("Noah.exe has to live in the N.O.A.H. repo root, next to server.ts.\n\nLooked in: " + root,
                    "N.O.A.H.", MessageBoxButtons.OK, MessageBoxIcon.Error);
                Environment.Exit(1);
            }

            Directory.CreateDirectory(Path.Combine(root, "logs"));
            logPath = Path.Combine(root, "logs", "noah.log");
            RotateLog();

            nodeExe = FindNode();
            tsxCli = Path.Combine(root, "node_modules", "tsx", "dist", "cli.mjs");

            statusItem = new ToolStripMenuItem("Starting...");
            statusItem.Enabled = false;

            ToolStripMenuItem openItem = new ToolStripMenuItem("Open N.O.A.H.");
            openItem.Font = new Font(openItem.Font, FontStyle.Bold);
            openItem.Click += delegate { OpenUi(); };

            ToolStripMenuItem browserItem = new ToolStripMenuItem("Open in browser");
            browserItem.Click += delegate { OpenInBrowser(); };

            ToolStripMenuItem logItem = new ToolStripMenuItem("View log");
            logItem.Click += delegate { OpenLog(); };

            restartItem = new ToolStripMenuItem("Restart");
            restartItem.Click += delegate { Restart(); };

            startupItem = new ToolStripMenuItem("Start with Windows");
            startupItem.Checked = IsStartupEnabled();
            startupItem.Click += delegate { ToggleStartup(); };

            ToolStripMenuItem quitItem = new ToolStripMenuItem("Quit");
            quitItem.Click += delegate { Quit(); };

            ContextMenuStrip menu = new ContextMenuStrip();
            menu.Items.Add(statusItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(openItem);
            menu.Items.Add(browserItem);
            menu.Items.Add(logItem);
            menu.Items.Add(restartItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(startupItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(quitItem);

            tray = new NotifyIcon();
            tray.Icon = LoadTrayIcon();
            tray.ContextMenuStrip = menu;
            tray.DoubleClick += delegate { OpenUi(); };
            tray.Visible = true;
            SetState("starting");

            pollTimer = new System.Windows.Forms.Timer();
            pollTimer.Interval = 3000;
            pollTimer.Tick += delegate { Poll(); };
            pollTimer.Start();

            windowTimer = new System.Windows.Forms.Timer();
            windowTimer.Interval = 1500;
            windowTimer.Tick += delegate { CheckWindow(); };
            windowTimer.Start();

            // Listen for `Noah.exe --quit` from another process.
            EventWaitHandle quitEvent = new EventWaitHandle(false, EventResetMode.AutoReset, QuitEventName);
            Thread quitListener = new Thread(delegate ()
            {
                quitEvent.WaitOne();
                ui.Post(delegate { Quit(); }, null);
            });
            quitListener.IsBackground = true;
            quitListener.Start();

            // Listen for a second launch (e.g. the desktop shortcut clicked while
            // Noah is already running) — bring the existing window up instead.
            EventWaitHandle openEvent = new EventWaitHandle(false, EventResetMode.AutoReset, OpenEventName);
            Thread openListener = new Thread(delegate ()
            {
                while (true)
                {
                    openEvent.WaitOne();
                    ui.Post(delegate { OpenUi(); }, null);
                }
            });
            openListener.IsBackground = true;
            openListener.Start();

            StartAll();
        }

        // ---------- state / UI ----------

        void SetState(string s)
        {
            state = s;
            string text;
            switch (s)
            {
                case "starting": text = "Starting..."; break;
                case "ready": text = external ? "Running (started elsewhere)" : "Running"; break;
                case "stopping": text = "Stopping..."; break;
                case "stopped": text = "Stopped"; break;
                default: text = s; break;
            }
            statusItem.Text = "N.O.A.H. - " + text;
            tray.Text = "N.O.A.H. - " + text;
            restartItem.Enabled = !busy && !external;
        }

        void Balloon(string title, string body, ToolTipIcon icon)
        {
            tray.BalloonTipTitle = title;
            tray.BalloonTipText = body;
            tray.BalloonTipIcon = icon;
            tray.ShowBalloonTip(4000);
        }

        // Opens Noah in its own standalone window: Microsoft Edge's app mode
        // (no tabs or address bar), with a dedicated profile so the window, its
        // mic/camera permissions and its cookies stay separate from normal
        // browsing. If that window is already open it's brought to the front
        // instead of opening a second one. Falls back to the default browser
        // if Edge isn't installed.
        void OpenUi()
        {
            try
            {
                IntPtr existing = FindUiWindow();
                if (existing != IntPtr.Zero)
                {
                    if (IsIconic(existing)) ShowWindow(existing, SW_RESTORE);
                    SetForegroundWindow(existing);
                    watchWindow = true;
                    return;
                }

                string edge = FindEdge();
                if (edge == null) { OpenInBrowser(); return; }

                Directory.CreateDirectory(UiProfileDir);
                string args =
                    "--app=" + Url +
                    " --user-data-dir=\"" + UiProfileDir + "\"" +
                    " --window-size=1440,900" +
                    " --no-first-run --no-default-browser-check";
                ProcessStartInfo psi = new ProcessStartInfo(edge, args);
                psi.UseShellExecute = false;
                Process.Start(psi);
                watchWindow = true;
            }
            catch (Exception ex)
            {
                Log("launcher: couldn't open app window (" + ex.Message + ") - falling back to the browser.");
                OpenInBrowser();
            }
        }

        static void OpenInBrowser()
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo(Url);
                psi.UseShellExecute = true;
                Process.Start(psi);
            }
            catch { }
        }

        static string UiProfileDir
        {
            get
            {
                return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "NOAH", "ui-profile");
            }
        }

        static string FindEdge()
        {
            string[] candidates = {
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86), @"Microsoft\Edge\Application\msedge.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), @"Microsoft\Edge\Application\msedge.exe")
            };
            foreach (string c in candidates) if (File.Exists(c)) return c;
            return null;
        }

        // The window belongs to the Edge "browser" process started with our
        // dedicated profile — find it by command line (renderer/GPU helper
        // processes carry a --type= flag and own no top-level window).
        static IntPtr FindUiWindow()
        {
            try
            {
                using (ManagementObjectSearcher s = new ManagementObjectSearcher(
                    "SELECT ProcessId, CommandLine FROM Win32_Process WHERE Name = 'msedge.exe'"))
                {
                    foreach (ManagementObject mo in s.Get())
                    {
                        string cmd = mo["CommandLine"] as string;
                        if (cmd == null) continue;
                        if (cmd.IndexOf(UiProfileDir, StringComparison.OrdinalIgnoreCase) < 0) continue;
                        if (cmd.IndexOf("--type=", StringComparison.OrdinalIgnoreCase) >= 0) continue;
                        try
                        {
                            using (Process p = Process.GetProcessById(Convert.ToInt32(mo["ProcessId"])))
                            {
                                if (p.MainWindowHandle != IntPtr.Zero) return p.MainWindowHandle;
                            }
                        }
                        catch { }
                    }
                }
            }
            catch { }
            return IntPtr.Zero;
        }

        // Closing Noah's window quits Noah. Nothing happens until a window has
        // actually been seen, so a background start (Start with Windows) stays in
        // the tray until it has been opened. A Noah started somewhere else is
        // left alone, and a plain browser tab can't be watched.
        void CheckWindow()
        {
            if (!watchWindow || quitting || external) return;
            if (uiWindow != IntPtr.Zero && IsWindow(uiWindow)) { windowMisses = 0; return; }

            IntPtr found = FindUiWindow();
            if (found != IntPtr.Zero) { uiWindow = found; windowMisses = 0; return; }
            if (uiWindow == IntPtr.Zero) return;       // still on its way up
            if (++windowMisses < 2) return;            // gone twice running, not a blink

            Log("launcher: Noah's window was closed - quitting.");
            Quit();
        }

        const int SW_RESTORE = 9;
        const uint WM_CLOSE = 0x0010;
        [DllImport("user32.dll")]
        static extern bool PostMessage(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
        [DllImport("user32.dll")]
        static extern bool SetForegroundWindow(IntPtr hWnd);
        [DllImport("user32.dll")]
        static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
        [DllImport("user32.dll")]
        static extern bool IsIconic(IntPtr hWnd);
        [DllImport("user32.dll")]
        static extern bool IsWindow(IntPtr hWnd);

        // The .ico is embedded as a resource (see build.ps1) so we can ask for the
        // small-icon size directly — the exe's associated icon is always 32px,
        // which Windows then shrinks blurrily for the tray.
        static Icon LoadTrayIcon()
        {
            try
            {
                using (Stream s = System.Reflection.Assembly.GetExecutingAssembly().GetManifestResourceStream("Noah.noah.ico"))
                {
                    if (s != null) return new Icon(s, SystemInformation.SmallIconSize);
                }
            }
            catch { }
            try { return Icon.ExtractAssociatedIcon(Application.ExecutablePath); }
            catch { return SystemIcons.Application; }
        }

        void OpenLog()
        {
            try { Process.Start("notepad.exe", "\"" + logPath + "\""); } catch { }
        }

        // ---------- start ----------

        void StartAll()
        {
            if (IsServerUp())
            {
                // A dev terminal (or an earlier run) already has Noah up — don't fight over the port.
                external = true;
                announced = true;
                SetState("ready");
                Log("launcher: Noah already responding on " + Url + " - not starting a second copy.");
                if (openWhenReady) OpenUi();
                return;
            }

            external = false;
            announced = false;
            stopping = false;
            cancelStart = false;
            busy = true;
            SetState("starting");

            Thread t = new Thread(StartWorker);
            t.IsBackground = true;
            t.Start();
        }

        void StartWorker()
        {
            try
            {
                Log("---- launcher: starting " + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + " ----");

                if (nodeExe == null || !File.Exists(tsxCli))
                {
                    Log("launcher: can't find node.exe or node_modules\\tsx (run `npm install` in the repo).");
                    Fail("Couldn't find Node or tsx - run `npm install`. See log.");
                    return;
                }

                // Same two steps as package.json's `predev`. Each one is designed
                // to never block startup on failure, so we just run them to completion.
                string[] scripts = { "scripts/ensure-ollama.ts", "scripts/ensure-searxng.ts" };
                foreach (string script in scripts)
                {
                    if (cancelStart) return;
                    Log("launcher: running " + script);
                    ensureProc = Launch("\"" + tsxCli + "\" " + script, false);
                    ensureProc.WaitForExit();
                    ensureProc = null;
                }

                if (cancelStart) return;

                Log("launcher: starting server (tsx watch server.ts)");
                Process p = Launch("\"" + tsxCli + "\" watch server.ts", true);
                server = p;
                busy = false;
                ui.Post(delegate { restartItem.Enabled = !external; }, null);
            }
            catch (Exception ex)
            {
                Log("launcher: start failed: " + ex);
                Fail("Failed to start - see log.");
            }
        }

        void Fail(string message)
        {
            busy = false;
            ui.Post(delegate
            {
                SetState("stopped");
                Balloon("N.O.A.H.", message, ToolTipIcon.Error);
            }, null);
        }

        Process Launch(string args, bool watchForExit)
        {
            ProcessStartInfo psi = new ProcessStartInfo(nodeExe, args);
            psi.WorkingDirectory = root;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;   // still gets a hidden console, which the Ctrl+C shutdown relies on
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;

            Process p = new Process();
            p.StartInfo = psi;
            p.OutputDataReceived += delegate (object s, DataReceivedEventArgs e) { if (e.Data != null) Log(e.Data); };
            p.ErrorDataReceived += delegate (object s, DataReceivedEventArgs e) { if (e.Data != null) Log(e.Data); };
            if (watchForExit)
            {
                p.EnableRaisingEvents = true;
                p.Exited += delegate { ui.Post(delegate { OnServerExited(); }, null); };
            }
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            return p;
        }

        void OnServerExited()
        {
            if (stopping) return;
            Log("launcher: server process exited on its own.");
            SetState("stopped");
            Balloon("N.O.A.H. stopped", "The server exited unexpectedly. Right-click the tray icon > View log.", ToolTipIcon.Warning);
        }

        // ---------- health polling ----------

        void Poll()
        {
            if (busy && state != "starting") return;
            if (Interlocked.Exchange(ref pollInFlight, 1) == 1) return;

            ThreadPool.QueueUserWorkItem(delegate
            {
                bool up = IsServerUp();
                Interlocked.Exchange(ref pollInFlight, 0);
                ui.Post(delegate { OnPoll(up); }, null);
            });
        }

        void OnPoll(bool up)
        {
            if (stopping || state == "stopping" || state == "stopped") return;

            if (up && state != "ready")
            {
                SetState("ready");
                if (!announced)
                {
                    announced = true;
                    Balloon("N.O.A.H. is ready", "Double-click the tray icon to open it.", ToolTipIcon.Info);
                    if (openWhenReady) OpenUi();
                }
            }
            else if (!up && state == "ready" && !external)
            {
                // tsx watch restarts the server after file changes (e.g. an approved
                // self-modification) — that's a brief dip, not a failure.
                SetState("starting");
            }
        }

        static bool IsServerUp()
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(Url + "/api/status");
                req.Timeout = 1500;
                req.ReadWriteTimeout = 1500;
                using (HttpWebResponse res = (HttpWebResponse)req.GetResponse())
                {
                    return (int)res.StatusCode == 200;
                }
            }
            catch { return false; }
        }

        // ---------- stop / restart / quit ----------

        void StopServer()
        {
            stopping = true;
            cancelStart = true;

            Process ep = ensureProc;
            if (ep != null) { try { if (!ep.HasExited) KillTree(ep.Id); } catch { } }

            Process p = server;
            if (p == null) return;
            try
            {
                if (p.HasExited) return;

                Log("launcher: sending Ctrl+C for a graceful shutdown (archives the session)...");
                SendCtrlC(p.Id);
                if (!p.WaitForExit(20000))
                {
                    Log("launcher: didn't exit within 20s - force-killing the process tree.");
                    KillTree(p.Id);
                    p.WaitForExit(5000);
                }
                else
                {
                    Log("launcher: server exited cleanly.");
                }
            }
            catch (Exception ex) { Log("launcher: stop error: " + ex.Message); }
            finally
            {
                server = null;
                SweepServiceProcesses();
            }
        }

        // The server's own shutdown handler is supposed to stop the speech/vision
        // services, but in testing the vision service (spawned detached, so it
        // doesn't see our Ctrl+C) was left running — the server process seems to
        // get cut off mid-shutdown. Backstop: after stopping, kill any leftover
        // python.exe whose command line points into this repo (the service venvs),
        // so quitting Noah never leaves the camera/mic services orphaned.
        void SweepServiceProcesses()
        {
            try
            {
                string needle = root + "\\";
                using (ManagementObjectSearcher s = new ManagementObjectSearcher(
                    "SELECT ProcessId, CommandLine FROM Win32_Process WHERE Name = 'python.exe' OR Name = 'pythonw.exe'"))
                {
                    foreach (ManagementObject mo in s.Get())
                    {
                        string cmd = mo["CommandLine"] as string;
                        if (cmd != null && cmd.IndexOf(needle, StringComparison.OrdinalIgnoreCase) >= 0)
                        {
                            int pid = Convert.ToInt32(mo["ProcessId"]);
                            Log("launcher: cleaning up leftover service process " + pid);
                            KillTree(pid);
                        }
                    }
                }
            }
            catch (Exception ex) { Log("launcher: service cleanup skipped: " + ex.Message); }
        }

        void Restart()
        {
            if (busy || external) return;
            busy = true;
            SetState("stopping");
            Thread t = new Thread(delegate ()
            {
                StopServer();
                ui.Post(delegate { busy = false; openWhenReady = false; if (!quitting) StartAll(); }, null);
            });
            t.IsBackground = true;
            t.Start();
        }

        void Quit()
        {
            if (quitting) return;
            quitting = true;
            windowTimer.Stop();

            // Close Noah's app window too — otherwise it's left open on a dead page.
            // (Only when we own the server; a dev-terminal Noah keeps running.)
            if (!external)
            {
                IntPtr w = FindUiWindow();
                if (w != IntPtr.Zero) PostMessage(w, WM_CLOSE, IntPtr.Zero, IntPtr.Zero);
            }

            pollTimer.Stop();
            tray.ContextMenuStrip.Enabled = false;
            SetState("stopping");

            Thread t = new Thread(delegate ()
            {
                if (!external) StopServer();
                ui.Post(delegate
                {
                    tray.Visible = false;
                    tray.Dispose();
                    Application.Exit();
                }, null);
            });
            t.IsBackground = false;
            t.Start();
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool AttachConsole(uint dwProcessId);
        [DllImport("kernel32.dll", SetLastError = true, ExactSpelling = true)]
        static extern bool FreeConsole();
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool SetConsoleCtrlHandler(IntPtr handlerRoutine, bool add);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool GenerateConsoleCtrlEvent(uint dwCtrlEvent, uint dwProcessGroupId);

        // Windows has no "send SIGINT to pid" — the only way to deliver Ctrl+C
        // is to attach to the target's (hidden) console and broadcast it there.
        // We ignore the event ourselves while attached, then detach again.
        static void SendCtrlC(int pid)
        {
            FreeConsole();
            if (!AttachConsole((uint)pid)) return;
            try
            {
                SetConsoleCtrlHandler(IntPtr.Zero, true);
                GenerateConsoleCtrlEvent(0, 0);   // CTRL_C_EVENT to everything on that console
                Thread.Sleep(300);
            }
            finally
            {
                FreeConsole();
                SetConsoleCtrlHandler(IntPtr.Zero, false);
            }
        }

        static void KillTree(int pid)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo("taskkill", "/PID " + pid + " /T /F");
                psi.CreateNoWindow = true;
                psi.UseShellExecute = false;
                using (Process k = Process.Start(psi)) { k.WaitForExit(10000); }
            }
            catch { }
        }

        // ---------- start with Windows ----------

        static bool IsStartupEnabled()
        {
            try
            {
                using (RegistryKey k = Registry.CurrentUser.OpenSubKey(RunKey, false))
                {
                    return k != null && k.GetValue(RunValueName) != null;
                }
            }
            catch { return false; }
        }

        void ToggleStartup()
        {
            try
            {
                using (RegistryKey k = Registry.CurrentUser.OpenSubKey(RunKey, true))
                {
                    if (k == null) return;
                    if (IsStartupEnabled())
                    {
                        k.DeleteValue(RunValueName, false);
                    }
                    else
                    {
                        k.SetValue(RunValueName, "\"" + Application.ExecutablePath + "\" --background");
                    }
                }
            }
            catch (Exception ex) { Log("launcher: couldn't change startup setting: " + ex.Message); }
            startupItem.Checked = IsStartupEnabled();
        }

        // ---------- helpers ----------

        static string FindNode()
        {
            string path = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string dir in path.Split(';'))
            {
                if (string.IsNullOrWhiteSpace(dir)) continue;
                try
                {
                    string candidate = Path.Combine(dir.Trim().Trim('"'), "node.exe");
                    if (File.Exists(candidate)) return candidate;
                }
                catch { }
            }
            string fallback = @"C:\Program Files\nodejs\node.exe";
            return File.Exists(fallback) ? fallback : null;
        }

        void RotateLog()
        {
            try
            {
                FileInfo fi = new FileInfo(logPath);
                if (fi.Exists && fi.Length > MaxLogBytes)
                {
                    string old = logPath + ".old";
                    if (File.Exists(old)) File.Delete(old);
                    File.Move(logPath, old);
                }
            }
            catch { }
        }

        void Log(string line)
        {
            try
            {
                lock (logLock)
                {
                    File.AppendAllText(logPath, line + Environment.NewLine, Encoding.UTF8);
                }
            }
            catch { }
        }

        protected override void ExitThreadCore()
        {
            if (tray != null) tray.Visible = false;
            base.ExitThreadCore();
        }
    }
}
