#!/usr/bin/env python3
"""Cross-platform llama.cpp executable discovery and bootstrap.

Every script in this skill goes through this module so Windows, Linux and macOS
share one resolution rule:

  * Windows          -> ``llama.exe`` / ``llama-bench.exe`` / ``llama-server.exe``
  * Linux / macOS    -> ``llama`` / ``llama-bench`` / ``llama-server``

When no llama binary is found on PATH, the official installer is run once:

  * Windows          irm https://llama.app/install.ps1 | iex
  * Linux / macOS    curl -LsSf https://llama.app/install.sh | sh

The modern llama CLI is unified (``llama bench`` / ``llama server``). When a
standalone ``llama-bench`` / ``llama-server`` is missing but the unified ``llama``
is present, :func:`ensure_llama` returns the unified binary; callers already add
the ``bench`` / ``server`` subcommand when the basename does not contain it.
"""
import os
import platform
import shutil
import subprocess
import sys

IS_WINDOWS = platform.system() == "Windows"
EXE_SUFFIX = ".exe" if IS_WINDOWS else ""

GENERIC = {"cli": "llama", "bench": "llama-bench", "server": "llama-server"}
INSTALL_SH = "curl -LsSf https://llama.app/install.sh | sh"
INSTALL_PS = "irm https://llama.app/install.ps1 | iex"


def default_exe(role="cli"):
    """Platform-correct default binary name for *role* (cli/bench/server)."""
    return GENERIC.get(role, "llama") + EXE_SUFFIX


def _without_suffix(name):
    return name[:-4] if name.lower().endswith(".exe") else name


def normalize_exe(exe, role=None):
    """Fix only the suffix of llama-looking names; leave real paths untouched."""
    if not exe:
        return default_exe(role or "cli")
    exe = os.path.expanduser(str(exe).strip().strip('"'))
    # An explicit path that already exists is authoritative, even without .exe.
    if os.path.isfile(exe):
        return exe
    if os.path.basename(exe).lower().startswith("llama"):
        exe = _without_suffix(exe) + EXE_SUFFIX
    return exe


def _bin_dirs():
    """Extra directories the official installers use, not always on PATH yet."""
    home = os.path.expanduser("~")
    dirs = [os.path.join(home, ".local", "bin")]
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA",
                               os.path.join(home, "AppData", "Local"))
        dirs += [os.path.join(local, "llama"),
                 os.path.join(local, "Programs", "llama"),
                 os.path.join(home, "llama.cpp", "build", "bin")]
    else:
        dirs += ["/usr/local/bin", "/opt/homebrew/bin"]
    return [d for d in dirs if os.path.isdir(d)]


def _find(exe):
    """Return an existing path for *exe*, or None. Checks PATH + install dirs."""
    exe = normalize_exe(exe)
    names = [exe]
    alt = _without_suffix(exe) + ("" if IS_WINDOWS else ".exe")
    if alt != exe:
        names.append(alt)
    for name in names:
        if os.path.dirname(name):
            if os.path.isfile(name):
                return name
            continue
        found = shutil.which(name)
        if found:
            return found
        for d in _bin_dirs():
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
    return None


def find_unified():
    """Locate the unified ``llama`` binary, if installed."""
    return _find(default_exe("cli"))


def _refresh_path():
    p = os.path.join(os.path.expanduser("~"), ".local", "bin")
    if os.path.isdir(p) and p not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")


def install_llama(verbose=True):
    """Run the official installer for the current OS. Raises on failure."""
    if IS_WINDOWS:
        argv = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-Command", INSTALL_PS]
        label = INSTALL_PS
    else:
        argv = ["sh", "-c", INSTALL_SH]
        label = INSTALL_SH
    if verbose:
        print("# llama not found; installing: %s" % label, file=sys.stderr,
              flush=True)
    try:
        subprocess.run(argv, check=True)
    except Exception as exc:
        raise RuntimeError("failed to install llama (%s). Install manually with: %s"
                           % (exc, label)) from exc
    _refresh_path()


def ensure_llama(exe=None, role=None, auto_install=True, verbose=True):
    """Resolve *exe* for *role*, installing llama if nothing is available.

    Returns a path (or plain name) that is safe to pass to ``subprocess``.
    ``auto_install=False`` never touches the network and is used by report
    generators that only render text.
    """
    wanted = normalize_exe(exe, role)
    found = _find(wanted)
    if found:
        return found
    if role in ("bench", "server"):
        unified = find_unified()
        if unified:
            if verbose:
                print("# using unified CLI %s for '%s'" % (unified, role),
                      file=sys.stderr, flush=True)
            return unified
    if not auto_install:
        return wanted
    install_llama(verbose=verbose)
    found = _find(wanted)
    if found:
        return found
    if role in ("bench", "server"):
        unified = find_unified()
        if unified:
            return unified
    label = INSTALL_PS if IS_WINDOWS else INSTALL_SH
    raise RuntimeError("llama still not found after install; check PATH or run: %s"
                       % label)


def cli_argv(exe, role):
    """argv prefix: [exe] for standalone binaries, [exe, role] for unified CLI."""
    exe = normalize_exe(exe, role)
    base = os.path.basename(exe).lower()
    return [exe] if role in base else [exe, role]


if __name__ == "__main__":
    for _role in ("cli", "bench", "server"):
        print("%-6s %s" % (_role, ensure_llama(default_exe(_role), _role)))
