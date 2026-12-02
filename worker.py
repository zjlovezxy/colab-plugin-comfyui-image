import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

RUN_DIR = Path(os.environ.get("PLUGIN_RUN_DIR", "/tmp/comfyui-image"))
STATUS_FILE = Path(os.environ.get("PLUGIN_STATUS_FILE", RUN_DIR / "status.json"))
HEARTBEAT_FILE = Path(os.environ.get("PLUGIN_HEARTBEAT", RUN_DIR / "heartbeat"))
HF_TOKEN = os.environ.get("PLUGIN_HF_TOKEN", "").strip()
DRIVE_DIR = os.environ.get("PLUGIN_DRIVE_DIR", "").strip()

COMFY_DIR = Path("/content/ComfyUI")
PORT = int(os.environ.get("PLUGIN_INPUT_PORT", "8188"))
INSTALL_EXTRA = os.environ.get("PLUGIN_INPUT_INSTALL_EXTRA_NODES", "1") == "1"

HF_REPO = os.environ.get("PLUGIN_INPUT_HF_REPO", "").strip()
MODEL_FILE = os.environ.get("PLUGIN_INPUT_MODEL_FILE", "").strip()
TE_REPO = os.environ.get("PLUGIN_INPUT_TEXT_ENCODER_REPO", "").strip()
TE_FILE = os.environ.get("PLUGIN_INPUT_TEXT_ENCODER_FILE", "").strip()
VAE_REPO = os.environ.get("PLUGIN_INPUT_VAE_REPO", "").strip()
VAE_FILE = os.environ.get("PLUGIN_INPUT_VAE_FILE", "").strip()

stop_event = threading.Event()
server_proc = None


def write_status(state, stage, message, progress=None, outputs=None):
    payload = {"state": state, "stage": stage, "message": message}
    if progress is not None:
        payload["progress"] = float(progress)
    if outputs is not None:
        payload["outputs"] = outputs
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATUS_FILE)


def touch_heartbeat():
    HEARTBEAT_FILE.parent.mkdir(parents=True, exist_ok=True)
    HEARTBEAT_FILE.touch()


def run_cmd(cmd, cwd=None, log_name="setup.log"):
    log_path = RUN_DIR / log_name
    with open(log_path, "ab") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        while proc.poll() is None:
            touch_heartbeat()
            if stop_event.is_set():
                proc.terminate()
                raise RuntimeError("Run cancelled")
            time.sleep(5)
        if proc.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{tail}")


def setup_drive_links():
    if not DRIVE_DIR:
        return
    base = Path(DRIVE_DIR) / "ComfyUI-Image"
    for sub in ("output", "models/unet", "models/diffusion_models", "models/text_encoders", "models/vae"):
        target = base / sub
        target.mkdir(parents=True, exist_ok=True)
        link = COMFY_DIR / sub
        if link.is_symlink():
            continue
        if link.exists():
            shutil.rmtree(link)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
    print(f"Google Drive linked at {base}", flush=True)


def install_comfyui():
    write_status("running", "install", "Installing ComfyUI...", 0.1)
    if not COMFY_DIR.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)])
    write_status("running", "install", "Installing Python dependencies...", 0.4)
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(COMFY_DIR / "requirements.txt"), "huggingface_hub"])

    if INSTALL_EXTRA:
        custom_dir = COMFY_DIR / "custom_nodes"
        custom_dir.mkdir(parents=True, exist_ok=True)

        write_status("running", "install", "Installing ComfyUI-GGUF...", 0.7)
        gguf_dir = custom_dir / "ComfyUI-GGUF"
        if not gguf_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", str(gguf_dir)])
        if (gguf_dir / "requirements.txt").exists():
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(gguf_dir / "requirements.txt")])

        write_status("running", "install", "Installing ComfyUI-Manager...", 0.85)
        mgr_dir = custom_dir / "ComfyUI-Manager"
        if not mgr_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/ltdrdata/ComfyUI-Manager.git", str(mgr_dir)])

    setup_drive_links()
    write_status("running", "install", "ComfyUI ready", 1.0)


def download_hf_file(repo_id, filename, dest_dir):
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / Path(filename).name
    if target.exists():
        print(f"Already exists, skipping: {target}", flush=True)
        return str(target)

    from huggingface_hub import hf_hub_download

    print(f"Downloading {repo_id} / {filename} -> {dest_dir}", flush=True)
    done = threading.Event()

    def _keep_alive():
        while not done.is_set():
            touch_heartbeat()
            done.wait(10)

    t = threading.Thread(target=_keep_alive, daemon=True)
    t.start()
    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(dest_dir),
            token=HF_TOKEN or None,
        )
        return path
    finally:
        done.set()
        t.join(timeout=2)


def download_models():
    tasks = []
    if HF_REPO and MODEL_FILE:
        sub = "unet" if MODEL_FILE.lower().endswith(".gguf") else "diffusion_models"
        tasks.append(("Main model", HF_REPO, MODEL_FILE, COMFY_DIR / "models" / sub))
    if TE_REPO and TE_FILE:
        tasks.append(("Text Encoder", TE_REPO, TE_FILE, COMFY_DIR / "models" / "text_encoders"))
    if VAE_REPO and VAE_FILE:
        tasks.append(("VAE", VAE_REPO, VAE_FILE, COMFY_DIR / "models" / "vae"))

    if not tasks:
        write_status("running", "download", "No model files specified, skipping download", 1.0)
        return []

    downloaded = []
    for idx, (label, repo, fname, dest) in enumerate(tasks):
        write_status("running", "download", f"Downloading {label}: {fname}", idx / len(tasks))
        p = download_hf_file(repo, fname, dest)
        downloaded.append(p)
    write_status("running", "download", "All models downloaded", 1.0)
    return downloaded


def is_comfy_busy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/queue", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("queue_running") or data.get("queue_pending"))
    except Exception:
        return False


def wait_for_server():
    url = f"http://127.0.0.1:{PORT}/system_stats"
    for _ in range(90):
        if stop_event.is_set():
            return False
        if server_proc and server_proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early with code {server_proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        touch_heartbeat()
        time.sleep(2)
    raise RuntimeError("Timed out waiting for ComfyUI to start")


def handle_sigterm(signum, frame):
    stop_event.set()
    if server_proc and server_proc.poll() is None:
        server_proc.terminate()


def main():
    global server_proc
    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    touch_heartbeat()

    try:
        install_comfyui()
        download_models()

        write_status("running", "server", f"Starting ComfyUI on port {PORT}...", 0.5)
        comfy_log = open(RUN_DIR / "comfyui.log", "ab")
        server_proc = subprocess.Popen(
            [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(PORT)],
            cwd=str(COMFY_DIR),
            stdout=comfy_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        if wait_for_server():
            outputs = {"port": PORT}
            if HF_REPO and MODEL_FILE:
                outputs["model"] = f"{HF_REPO}/{MODEL_FILE}"
            if DRIVE_DIR:
                outputs["drive_dir"] = f"{DRIVE_DIR}/ComfyUI-Image"
            write_status("ready", "server", "ComfyUI is ready", 1.0, outputs=outputs)
            print(f"ComfyUI ready on 127.0.0.1:{PORT}", flush=True)

            while not stop_event.is_set() and server_proc.poll() is None:
                if is_comfy_busy():
                    touch_heartbeat()
                time.sleep(20)
    except Exception as exc:
        write_status("failed", "server", str(exc))
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    finally:
        if server_proc and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    main()
