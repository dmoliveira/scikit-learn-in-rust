//! A small synchronous Chrome DevTools client for the Three.js playbook.
//! The temporary profile and loopback socket belong to a single command.
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use tungstenite::{Message, WebSocket};

const TIMEOUT: Duration = Duration::from_secs(25);

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub struct Browser {
    socket: WebSocket<TcpStream>,
    _process: Process,
    profile: tempfile::TempDir,
    session: Option<Value>,
    seq: u64,
    download: Option<String>,
    committed: Option<String>,
}

fn executable() -> PathBuf {
    env::var_os("CHROME_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if cfg!(target_os = "macos") {
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome".into()
            } else if cfg!(windows) {
                r"C:\Program Files\Google\Chrome\Application\chrome.exe".into()
            } else if !std::path::Path::new("/usr/bin/google-chrome").is_file()
                && std::path::Path::new("/usr/bin/chromium").is_file()
            {
                "/usr/bin/chromium".into()
            } else {
                "google-chrome".into()
            }
        })
}

// Chrome writes the ephemeral port and browser path into its fresh profile.
// The second line has no trailing newline: wait for a complete browser UUID
// before using a file that may still be in the middle of a write.
fn profile_endpoint(contents: &str) -> Option<String> {
    let mut lines = contents.lines();
    let port = lines.next()?.parse::<std::num::NonZeroU16>().ok()?;
    let path = lines.next()?;
    let id = path.strip_prefix("/devtools/browser/")?;
    if id.len() != 36
        || lines.next().is_some()
        || !id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
    {
        return None;
    }
    Some(format!("ws://127.0.0.1:{port}{path}"))
}

// Only a still-running child that never published an endpoint can be retried.
fn wait_for_endpoint(child: &mut Child, profile: &Path) -> Result<Option<String>> {
    let stderr = child
        .stderr
        .take()
        .context("expected a Chrome stderr pipe")?;
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        // Keep draining stderr for the lifetime of the process. Some
        // headless shells announce their endpoint only on this stream.
        for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
            if let Some(url) = line.strip_prefix(b"DevTools listening on ") {
                let _ = tx.send(String::from_utf8_lossy(url).trim().to_owned());
            }
        }
    });
    let port_file = profile.join("DevToolsActivePort");
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if let Some(status) = child.try_wait()? {
            bail!("Chrome exited before opening DevTools: {status}");
        }
        if let Ok(contents) = fs::read_to_string(&port_file)
            && let Some(url) = profile_endpoint(&contents)
        {
            return Ok(Some(url));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(None);
        }
        let interval = remaining.min(Duration::from_millis(50));
        match rx.recv_timeout(interval) {
            Ok(url) => return Ok(Some(url)),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            // A wrapper may close the pipe but still publish the file.
            Err(mpsc::RecvTimeoutError::Disconnected) => thread::sleep(interval),
        }
    }
}

fn start_chrome(profile: &Path) -> Result<Option<(Process, String)>> {
    let mut chrome = Command::new(executable());
    // Hosted Linux runners have no hardware GPU.
    if cfg!(target_os = "linux") && env::var_os("CI").is_some() {
        chrome.args(["--use-gl=angle", "--use-angle=swiftshader"]);
    }
    let mut process = Process(
        chrome
            .args([
                "--headless",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                "--remote-debugging-port=0",
                "--remote-debugging-address=127.0.0.1",
            ])
            .arg(format!("--user-data-dir={}", profile.display()))
            .arg("about:blank")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("install Chrome or set CHROME_PATH to its executable")?,
    );
    // On timeout drop Process here, killing and reaping the stalled child
    // before the caller removes the profile and creates a fresh one.
    Ok(wait_for_endpoint(&mut process.0, profile)?.map(|url| (process, url)))
}

fn launch_with_profile(
    dir: &Path,
    mut start: impl FnMut(&Path) -> Result<Option<(Process, String)>>,
) -> Result<(Process, tempfile::TempDir, String)> {
    for attempt in 1..=2 {
        let profile = tempfile::Builder::new().prefix("chrome-").tempdir_in(dir)?;
        if let Some((process, url)) = start(profile.path())? {
            return Ok((process, profile, url));
        }
        if attempt == 1 {
            eprintln!(
                "Chrome was still starting after {TIMEOUT:?}; retrying once with a fresh profile"
            );
        }
    }
    bail!(
        "Chrome stayed alive without a DevTools announcement or complete DevToolsActivePort on both {TIMEOUT:?} attempts"
    )
}

impl Browser {
    pub fn launch() -> Result<Self> {
        let (process, profile, url) =
            launch_with_profile(&super::root()?.join("target"), start_chrome)?;
        let addr: SocketAddr = url
            .strip_prefix("ws://")
            .and_then(|s| s.split('/').next())
            .context("unexpected DevTools address")?
            .parse()?;
        ensure!(addr.ip().is_loopback(), "expected local Chrome");
        let tcp = TcpStream::connect_timeout(&addr, TIMEOUT)?;
        tcp.set_read_timeout(Some(TIMEOUT))?;
        tcp.set_write_timeout(Some(TIMEOUT))?;
        let (socket, _) = tungstenite::client(url.as_str(), tcp)?;
        let mut browser = Self {
            socket,
            _process: process,
            profile,
            session: None,
            seq: 0,
            download: None,
            committed: None,
        };
        browser.call(
            "Browser.setDownloadBehavior",
            json!({"behavior":"allowAndName",
            "downloadPath":browser.profile.path(),"eventsEnabled":true}),
        )?;
        let target = browser.call("Target.createTarget", json!({"url":"about:blank"}))?;
        let session = browser.call(
            "Target.attachToTarget",
            json!({"targetId":target["targetId"],"flatten":true}),
        )?;
        browser.session = Some(session["sessionId"].clone());
        browser.call("Page.bringToFront", json!({}))?;
        browser.call("Page.enable", json!({}))?;
        browser.call("Runtime.enable", json!({}))?;
        browser.call(
            "Emulation.setEmulatedMedia",
            json!({"features":[{"name":"prefers-reduced-motion","value":"reduce"}]}),
        )?;
        Ok(browser)
    }

    fn receive(&mut self, deadline: Instant) -> Result<Value> {
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            ensure!(!remaining.is_zero(), "Chrome command timed out");
            self.socket.get_ref().set_read_timeout(Some(remaining))?;
            let Message::Text(body) = self.socket.read()? else {
                continue;
            };
            let v: Value = serde_json::from_str(&body)?;
            match v["method"].as_str() {
                Some("Runtime.exceptionThrown") => {
                    bail!("browser exception: {}", v["params"]["exceptionDetails"])
                }
                // Frame commit can precede the Page.navigate response. Only the
                // top-level document is relevant; subresources may still be loading.
                Some("Page.frameNavigated") if v["params"]["frame"]["parentId"].is_null() => {
                    self.committed = v["params"]["frame"]["loaderId"].as_str().map(str::to_owned);
                }
                Some("Browser.downloadProgress") if v["params"]["state"] == "completed" => {
                    self.download = v["params"]["guid"].as_str().map(str::to_owned);
                }
                Some("Browser.downloadProgress") if v["params"]["state"] == "canceled" => {
                    bail!("Chrome canceled the download")
                }
                _ => {}
            }
            return Ok(v);
        }
    }

    pub fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        self.call_with_timeout(method, params, TIMEOUT)
    }

    fn call_with_timeout(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value> {
        self.seq += 1;
        let mut msg = json!({"id":self.seq,"method":method,"params":params});
        if let Some(session) = &self.session {
            msg["sessionId"] = session.clone();
        }
        self.socket.send(Message::text(msg.to_string()))?;
        let deadline = Instant::now() + timeout;
        loop {
            let mut v = self
                .receive(deadline)
                .with_context(|| format!("waiting for {method}"))?;
            if v["id"] == self.seq {
                ensure!(v["error"].is_null(), "{method}: {}", v["error"]);
                return Ok(v["result"].take());
            }
        }
    }

    pub fn resize(&mut self, width: u32, height: u32, scale: f64) -> Result<()> {
        self.call(
            "Emulation.setDeviceMetricsOverride",
            json!({"width":width,"height":height,
            "deviceScaleFactor":scale,"mobile":false}),
        )?;
        Ok(())
    }

    pub fn open(&mut self, url: &str) -> Result<()> {
        let status = self.call("Page.navigate", json!({"url":url}))?;
        ensure!(
            status["errorText"].is_null(),
            "failed to load {url}: {status}"
        );
        // Fragment-only navigations reuse the document and have no loader.
        if let Some(loader) = status["loaderId"].as_str() {
            let deadline = Instant::now() + TIMEOUT;
            while self.committed.as_deref() != Some(loader) {
                self.receive(deadline)
                    .with_context(|| format!("committing navigation to {url}"))?;
            }
        }
        // Read the actual document state instead of depending on delivery of
        // a one-shot lifecycle notification. Allow for cold software WebGL on CI.
        self.evaluate(
            "if (document.readyState !== 'complete') {
                await new Promise(resolve=>window.addEventListener('load',resolve,{once:true}));
             }
             await document.fonts.ready; await frame()",
            Duration::from_secs(75),
        )
        .with_context(|| format!("loading {url}"))?;
        Ok(())
    }

    pub fn eval(&mut self, body: &str) -> Result<Value> {
        self.evaluate(body, TIMEOUT)
    }

    fn evaluate(&mut self, body: &str, timeout: Duration) -> Result<Value> {
        let expr = format!(
            "(async()=>{{const el=id=>document.getElementById(id),frame=()=>new Promise(requestAnimationFrame);{body}}})()"
        );
        let mut v = self.call_with_timeout(
            "Runtime.evaluate",
            json!({"expression":expr,"awaitPromise":true,
            "returnByValue":true,"userGesture":true,"timeout":timeout.as_millis()-1000}),
            timeout,
        )?;
        ensure!(
            v["exceptionDetails"].is_null(),
            "page evaluation failed: {}",
            v["exceptionDetails"]
        );
        Ok(v["result"]["value"].take())
    }

    pub fn screenshot(&mut self) -> Result<Vec<u8>> {
        let result = self.call("Page.captureScreenshot", json!({"format":"png"}))?;
        Ok(BASE64_STANDARD.decode(result["data"].as_str().context("missing screenshot")?)?)
    }

    pub fn download(&mut self, click: &str) -> Result<Vec<u8>> {
        self.download = None;
        self.eval(click)?;
        let deadline = Instant::now() + TIMEOUT;
        while self.download.is_none() {
            self.receive(deadline).context("waiting for the download")?;
        }
        let id = self.download.take().unwrap();
        ensure!(
            id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'),
            "unexpected download ID"
        );
        Ok(fs::read(self.profile.path().join(id))?)
    }

    pub fn download_png(&mut self) -> Result<Vec<u8>> {
        let bytes = self.download("el('saveFigure').click()")?;
        ensure!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n") && bytes.len() > 50000,
            "expected rendered PNG"
        );
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partial_port_file_cannot_select_a_browser() {
        let path = "/devtools/browser/a103fef4-eeaf-4f41-af31-abc012345678";
        let file = format!("43121\n{path}");
        for end in 0..file.len() {
            assert_eq!(profile_endpoint(&file[..end]), None, "prefix {end}");
        }
        for text in [file, format!("43121\r\n{path}\r\n")] {
            assert_eq!(
                profile_endpoint(&text),
                Some(format!("ws://127.0.0.1:43121{path}"))
            );
        }
        for port in ["0", "65536", "other:43121"] {
            assert_eq!(profile_endpoint(&format!("{port}\n{path}")), None);
        }
        assert_eq!(profile_endpoint(&format!("43121\n{path}\nother")), None);
        assert_eq!(
            profile_endpoint(&format!("43121\n{}", path.replace('-', "/"))),
            None
        );
    }

    #[test]
    fn early_exit_reports_the_child_status() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut starts = 0;
        let error = launch_with_profile(dir.path(), |profile| {
            starts += 1;
            let mut child = Process(
                Command::new(env::current_exe()?)
                    .arg("--list")
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()?,
            );
            Ok(wait_for_endpoint(&mut child.0, profile)?.map(|url| (child, url)))
        })
        .err()
        .context("unexpected browser")?;
        assert!(error.to_string().contains("Chrome exited"), "{error}");
        assert_eq!(starts, 1);
        Ok(())
    }

    #[test]
    fn a_stalled_browser_gets_one_clean_profile_and_no_third_attempt() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut profiles = Vec::new();
        let error = launch_with_profile(dir.path(), |profile| {
            for previous in &profiles {
                assert!(!Path::new(previous).exists());
            }
            let port = profile.join("DevToolsActivePort");
            assert!(!port.exists());
            fs::write(port, "43121\n/devtools/browser/incomplete")?;
            profiles.push(profile.to_owned());
            Ok(None)
        })
        .err()
        .context("unexpected browser")?;
        assert!(error.to_string().contains("both"), "{error}");
        assert_eq!(profiles.len(), 2);
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        Ok(())
    }
}
