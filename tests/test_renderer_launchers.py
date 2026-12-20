"""Native launcher behavior, including killing a blocked renderer process."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import pytest

from woof import bridge_assets, bridges

NAMES = ("rw_ensbatch", "rw_compare", "rw_verify", "rw_scorecard", "rw_nowcast_frames")


@pytest.fixture(scope="module")
def binaries():
    """The folder where the five launchers and rw_wrfbatch were built together.

    A launcher runs the rw_wrfbatch beside it, so all six must share a folder.
    RW_LAUNCHER_TEST_DIR names one outright and must hold them.  Otherwise the
    folders woof resolves its renderer from, best first: WOOF_RW_WRFBATCH's
    (every staged-natives environment sets it), this checkout's
    tools/rustwx/target/release, the staged bridges.  This looked only in
    target/release, so a machine with every native staged elsewhere errored
    11 times (3.0.16 run of 15 Dec 2026); a machine with none says so.
    """
    from woof import rustwx

    suffix = ".exe" if os.name == "nt" else ""
    wanted = [name + suffix for name in (*NAMES, "rw_wrfbatch")]
    explicit = os.environ.get("RW_LAUNCHER_TEST_DIR")
    if explicit:
        root = Path(explicit)
        for name in wanted:
            assert (root / name).is_file(), f"RW_LAUNCHER_TEST_DIR holds no {name}: {root / name}"
        return root, suffix
    folders = list(dict.fromkeys(path.parent for path in rustwx.renderer_candidates()))
    for root in folders:
        if all((root / name).is_file() for name in wanted):
            return root, suffix
    pytest.skip("needs rw_ensbatch, rw_compare, rw_verify, rw_scorecard, rw_nowcast_frames and "
                "rw_wrfbatch built side by side; none of " + ", ".join(map(str, folders))
                + " holds all six. Build them: " + bridges.rustwx_build_hint())


def _rustc():
    """rustc as woof finds cargo: PATH, else the rustup shim beside cargo (a non-login shell)."""
    found = shutil.which("rustc")
    if found:
        return found
    cargo = bridges.cargo_executable()
    if cargo:
        sibling = Path(cargo).with_name("rustc" + (".exe" if os.name == "nt" else ""))
        if sibling.is_file():
            return str(sibling)
    return None


@pytest.mark.parametrize("name", NAMES)
def test_launcher_contains_its_contract_and_stamp(binaries, name):
    root, suffix = binaries
    path = root / (name + suffix)
    bridge_assets.verify_contract_marker(name, path)
    revisions = bridge_assets.embedded_source_revisions(path.read_bytes())
    assert len(revisions) == 1
    assert revisions == bridge_assets.embedded_source_revisions((root / ("rw_wrfbatch" + suffix)).read_bytes())
    assert subprocess.run([str(path), "--abi"], capture_output=True).returncode == 0


@pytest.fixture(scope="module")
def probe(tmp_path_factory, binaries):
    """A stand-in rw_wrfbatch. A launcher asks its renderer for its version first and runs only a matching one, so the
    stand-in gives the real renderer's answer."""
    root = tmp_path_factory.mktemp("launcher-probe")
    renderer = binaries[0] / ("rw_wrfbatch" + binaries[1])
    version = subprocess.run([str(renderer), "--abi-version"], check=True, capture_output=True, text=True).stdout.strip()
    source = root / "probe.rs"
    source.write_text(r'''
use std::{io::{self, Read}, time::Duration};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--abi-version") => println!("{}", r#"@VERSION@"#),
        Some("block") => {
            std::fs::write(&args[2], std::process::id().to_string()).unwrap();
            loop { std::thread::sleep(Duration::from_secs(1)); }
        }
        _ => {
            for arg in &args { println!("arg={arg}"); }
            let mut input = String::new(); io::stdin().read_to_string(&mut input).unwrap();
            print!("stdin={input}"); eprintln!("probe stderr"); std::process::exit(39);
        }
    }
}
'''.replace("@VERSION@", version))
    suffix = ".exe" if os.name == "nt" else ""
    executable = root / ("rw_wrfbatch" + suffix)
    rustc = _rustc()
    if rustc is None:
        pytest.skip("the stand-in renderer is compiled with rustc, and no Rust toolchain is "
                    "reachable here (PATH, $CARGO_HOME/bin, ~/.cargo/bin)")
    subprocess.run([rustc, str(source), "-o", str(executable)], check=True, capture_output=True)
    return root


@pytest.mark.parametrize("name", NAMES)
def test_argument_stdin_streams_and_exit_code(binaries, probe, name):
    root, suffix = binaries
    launcher = probe / (name + suffix)
    shutil.copy2(root / launcher.name, launcher)
    args = [str(launcher), "echo", "", "a b", 'a"b', "c\\d", "snow-雪"]
    # Bytes, not a text pipe: on Windows a text pipe writes "\r\n" and reads it back as "\n", so the
    # launcher's stdin and stdout passthrough would be proved only up to line endings.
    completed = subprocess.run(args, input=b"input text\n", capture_output=True)
    assert completed.returncode == 39
    assert completed.stdout == ("".join(f"arg={arg}\n" for arg in args) + "stdin=input text\n").encode("utf-8")
    assert completed.stderr == b"probe stderr\n"


def alive(pid):
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
        kernel.CloseHandle(ctypes.c_void_p(handle))
        return code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_killed_launcher_leaves_no_renderer(binaries, probe):
    root, suffix = binaries
    launcher = probe / ("rw_compare" + suffix)
    # copy2 preserves the shared build's read-only mode. Replace the earlier
    # test's owned copy rather than trying to overwrite that executable.
    launcher.unlink(missing_ok=True)
    shutil.copy2(root / launcher.name, launcher)
    pid_file = probe / "child.pid"
    child = subprocess.Popen([str(launcher), "block", str(pid_file)])
    pid = None
    try:
        deadline = time.monotonic() + 10
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists(), "renderer did not start"
        pid = int(pid_file.read_text())
        assert alive(pid)
        if os.name != "nt":
            assert pid == child.pid, "Linux launcher must replace itself"
        child.kill()
        child.wait(timeout=10)
        deadline = time.monotonic() + 10
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not alive(pid), f"renderer {pid} survived its launcher"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        if pid is not None and alive(pid):
            os.kill(pid, signal.SIGTERM)
