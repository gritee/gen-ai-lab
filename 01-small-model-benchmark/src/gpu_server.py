"""Rent one Vast.ai GPU, serve models on it one after another with vLLM, tear it down.

Standard library only (plus the system `ssh`), so it runs without installing anything. Talks to
the Vast.ai REST API directly with the key from ~/.config/vastai/vast_api_key (or $VAST_API_KEY).

As a library (what run_experiment.py does):

    with VllmServer(provider_cfg, vllm_cfg) as server:       # rents the GPU, waits for SSH
        for hf_id in model_ids:
            server.serve(hf_id)     # stops the previous model, starts this one, waits for health
            server.base_url         # http://ip:port, OpenAI API under /v1, metrics at /metrics

The GPU is destroyed on exit from the `with` block, including on exceptions and Ctrl-C.
One rental serves every model, so all models are measured on the same hardware.

How models are switched: the instance is rented in Vast's ssh mode with the stock vLLM image,
which leaves it idle with sshd running. serve() then runs `vllm serve <model> ...` over SSH.
This needs an SSH key registered with your Vast account; see README.md (one-time setup).

As a CLI, for poking at it by hand:

    python src/gpu_server.py up configs/exp01.yaml Qwen/Qwen2.5-0.5B-Instruct
    python src/gpu_server.py status
    python src/gpu_server.py down <instance_id>     # or: down --all
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://console.vast.ai/api"
VLLM_PORT = 8000
VLLM_LOG = "/tmp/vllm.log"        # on the rented machine
GPU_FREE_MIB = 1000               # GPU memory below this means the previous model is gone
LABEL_PREFIX = "genai-lab-bench"   # lets `down --all` find machines this code made, and nothing else


class ProvisionError(RuntimeError):
    pass


def _api_key():
    key = os.environ.get("VAST_API_KEY")
    if key:
        return key.strip()
    path = Path.home() / ".config" / "vastai" / "vast_api_key"
    if path.exists():
        return path.read_text().strip()
    raise ProvisionError("No Vast.ai API key: set VAST_API_KEY or run `vastai set api-key <key>`.")


def _call(method, path, body=None, retries=3):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        API + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {_api_key()}", "Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                text = resp.read().decode()
                return json.loads(text) if text else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            # 429 and 5xx are worth retrying; anything else is our mistake or a gone offer.
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise ProvisionError(f"{method} {path} -> HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise ProvisionError(f"{method} {path} failed: {e}") from e


def _parse_query(query):
    """'num_gpus=1 gpu_name=RTX_4090 reliability>0.98' -> Vast search body."""
    ops = [">=", "<=", "!=", "=", ">", "<"]
    names = {"=": "eq", ">": "gt", "<": "lt", ">=": "gte", "<=": "lte", "!=": "neq"}
    out = {}
    for term in query.split():
        for op in ops:   # two-character operators first
            if op in term:
                key, value = term.split(op, 1)
                break
        else:
            raise ProvisionError(f"Bad search term {term!r}")
        if value.lower() in ("true", "false"):
            parsed = value.lower() == "true"
        else:
            try:
                parsed = float(value) if "." in value else int(value)
            except ValueError:
                parsed = value.replace("_", " ")   # gpu_name=RTX_4090 -> "RTX 4090"
        out.setdefault(key, {})[names[op]] = parsed
    return out


def search_offers(provider):
    """Rentable offers matching the config's search_query, cheapest first."""
    body = _parse_query(provider["search_query"])
    body.update({"type": "on-demand", "limit": 50, "order": [["dph_total", "asc"]], "allocated_storage": provider["disk_gb"]})
    return _call("POST", "/v0/bundles/", body).get("offers", [])


def _create(offer_id, provider, vllm, label):
    env = {f"-p {VLLM_PORT}:{VLLM_PORT}": "1"}
    if os.environ.get("HF_TOKEN"):
        env["HF_TOKEN"] = os.environ["HF_TOKEN"]
    # runtype "ssh": Vast starts the image with sshd injected and leaves it idle. The vLLM
    # server is started later, per model, over SSH. No custom image, no onstart script.
    resp = _call("PUT", f"/v0/asks/{offer_id}/", {
        "image": vllm["image"],
        "disk": provider["disk_gb"],
        "runtype": "ssh",
        "env": env,
        "label": label,
        "cancel_unavail": True,   # fail instead of making a stopped instance if the offer is gone
    })
    if not resp.get("success"):
        raise ProvisionError(f"Create failed: {resp}")
    return resp["new_contract"]


def destroy(instance_id):
    _call("DELETE", f"/v0/instances/{instance_id}/")


def get_instance(instance_id):
    resp = _call("GET", f"/v0/instances/{instance_id}/?owner=me")
    inst = resp.get("instances")
    if isinstance(inst, list):
        inst = inst[0] if inst else None
    return inst


def list_instances():
    # The v0 list endpoint is deprecated; v1 is paginated.
    instances, token = [], None
    while True:
        qs = "?limit=25" + (f"&after_token={token}" if token else "")
        resp = _call("GET", "/v1/instances/" + qs)
        instances += [i for i in resp.get("instances") or [] if str(i.get("label", "")).startswith(LABEL_PREFIX)]
        token = resp.get("next_token")
        if not token:
            return instances


def _endpoint(inst):
    """Public base URL for the vLLM port, or None until the port mapping exists."""
    mapping = (inst.get("ports") or {}).get(f"{VLLM_PORT}/tcp")
    ip = inst.get("public_ipaddr")
    if not mapping or not ip:
        return None
    return f"http://{ip.strip()}:{mapping[0]['HostPort']}"


def _healthy(base_url):
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=10) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        return False


def validate_config(provider, vllm):
    """Check what this module needs, before anything is rented, so a typo costs nothing.

    Raises ProvisionError listing every problem at once.
    """
    problems = []
    for section, cfg, required in (
        ("provider", provider, ("offer_id", "search_query", "disk_gb", "ssh_key_file")),
        ("vllm", vllm, ("image", "args")),
    ):
        if not isinstance(cfg, dict):
            problems.append(f"{section}: expected a mapping, got {type(cfg).__name__}")
            continue
        problems += [f"{section}.{k} is missing" for k in required if cfg.get(k) in (None, "")]
    if isinstance(vllm, dict) and not isinstance(vllm.get("args"), dict):
        problems.append("vllm.args: expected a mapping of flag name to value")
    if isinstance(provider, dict) and provider.get("ssh_key_file"):
        if not Path(provider["ssh_key_file"]).expanduser().is_file():
            problems.append(f"provider.ssh_key_file not found: {provider['ssh_key_file']}")
    if not shutil.which("ssh"):
        problems.append("`ssh` not found on PATH")
    if problems:
        raise ProvisionError("Invalid config: " + "; ".join(problems))


class VllmServer:
    """Context manager: rent a GPU, serve models on it with vLLM one at a time, destroy on exit.

    Callers use base_url, but the server runs on a rented machine that bills by the hour until
    closed. Always use this in a `with` block.
    """

    def __init__(self, provider, vllm, boot_timeout_s=900, model_timeout_s=1200, log=print):
        validate_config(provider, vllm)   # fail before anything is rented
        self.provider, self.vllm = provider, vllm
        self.boot_timeout_s, self.model_timeout_s = boot_timeout_s, model_timeout_s
        self.log = log
        self.instance_id = None
        self.base_url = None        # set only while a model is healthy
        self.model = None           # Hugging Face ID currently being served
        self.price_per_hour = None  # dph actually charged, from the instance record
        self.gpu_name = None        # which hardware the fallback search actually landed on
        self.machine_id = None
        self._endpoint_url = None   # public URL of the vLLM port
        self._ssh_host = self._ssh_port = None

    def __enter__(self):
        try:
            self._launch()
            self._wait_ready()
        except BaseException:
            self.close()   # __exit__ is not called if __enter__ raises
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def _launch(self):
        label = f"{LABEL_PREFIX}-{int(time.time())}"
        candidates = [self.provider["offer_id"]]
        tried = set()
        errors = []
        searched = False
        while True:
            offer_id = next((o for o in candidates if o not in tried), None)
            if offer_id is None:
                if searched:
                    raise ProvisionError("No offer could be rented. Errors: " + "; ".join(errors[-3:]))
                self.log("Configured offer unavailable; searching for a replacement")
                candidates += [o["id"] for o in search_offers(self.provider)]
                searched = True
                continue
            tried.add(offer_id)
            try:
                self.log(f"Renting offer {offer_id}")
                self.instance_id = _create(offer_id, self.provider, self.vllm, label)
                self.log(f"Instance {self.instance_id} created")
                return
            except ProvisionError as e:
                errors.append(str(e))
                self.log(f"  offer {offer_id} failed: {e}")

    def _wait_ready(self):
        """Wait until the instance is running and accepts SSH logins."""
        deadline = time.time() + self.boot_timeout_s
        last_status = None
        while time.time() < deadline:
            inst = get_instance(self.instance_id)
            if inst is None:
                raise ProvisionError(f"Instance {self.instance_id} disappeared")
            status = inst.get("actual_status")
            if status != last_status:
                self.log(f"  status: {status}")
                last_status = status
            if status in ("exited", "stopped", "offline"):
                raise ProvisionError(f"Instance went to {status!r}: {inst.get('status_msg')}")
            if status == "running" and inst.get("ssh_host") and inst.get("ssh_port"):
                self._ssh_host, self._ssh_port = inst["ssh_host"], inst["ssh_port"]
                self._endpoint_url = _endpoint(inst)
                if self._endpoint_url and self._ssh("true", timeout=20).returncode == 0:
                    self.price_per_hour = inst.get("dph_total")
                    self.gpu_name = inst.get("gpu_name")
                    self.machine_id = inst.get("machine_id")
                    self.log(f"Ready: {self.gpu_name}, machine {self.machine_id}, ${self.price_per_hour}/h")
                    return
            time.sleep(10)
        raise ProvisionError(f"Not reachable over SSH after {self.boot_timeout_s}s (last status {last_status!r})")

    def _ssh(self, command, timeout=60):
        """Run a command on the rented machine. Never raises; inspect returncode (255 = SSH failed).

        Host keys are not checked: the machine is brand new and gets destroyed after the run.
        """
        argv = ["ssh", "-i", str(Path(self.provider["ssh_key_file"]).expanduser()),
                "-p", str(self._ssh_port),
                "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-o", "LogLevel=ERROR",
                f"root@{self._ssh_host}", command]
        try:
            return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(argv, 255, "", "ssh timed out")

    def serve(self, hf_id):
        """Stop whatever model is loaded, start `hf_id`, and return once it is healthy."""
        if not hf_id:
            raise ProvisionError("hf_id is empty")
        if self.instance_id is None:
            raise ProvisionError("serve() called outside the `with` block")
        self._stop_model()
        flags = " ".join(f"--{k} {shlex.quote(str(v))}" for k, v in self.vllm["args"].items())
        # /etc/environment carries the container env (e.g. HF_TOKEN) that SSH sessions lack.
        command = (f"set -a; [ -f /etc/environment ] && . /etc/environment; set +a; "
                   f"nohup vllm serve {shlex.quote(hf_id)} --host 0.0.0.0 --port {VLLM_PORT} {flags} "
                   f"> {VLLM_LOG} 2>&1 < /dev/null & echo started")
        self.log(f"Starting vLLM: {hf_id}")
        r = self._ssh(command)
        if r.returncode != 0:
            raise ProvisionError(f"Could not start vLLM over SSH: {r.stderr.strip()}")
        self._wait_healthy(hf_id)

    def _wait_healthy(self, hf_id):
        deadline = time.time() + self.model_timeout_s
        next_process_check = time.time() + 30
        while time.time() < deadline:
            if _healthy(self._endpoint_url):
                self.base_url, self.model = self._endpoint_url, hf_id
                self.log(f"Healthy at {self.base_url}")
                return
            if time.time() >= next_process_check:
                next_process_check = time.time() + 30
                # `[v]llm` keeps the pattern from matching this very command line.
                alive = self._ssh('pgrep -f "[v]llm serve" > /dev/null')
                if alive.returncode == 1:   # 255 would be an SSH hiccup, not a dead server
                    raise ProvisionError(f"vLLM exited while loading {hf_id}:\n{self._log_excerpt()}")
            time.sleep(5)
        raise ProvisionError(f"{hf_id} not healthy after {self.model_timeout_s}s:\n{self._log_excerpt()}")

    def _log_excerpt(self):
        """Short diagnosis for an error message. A vLLM crash often ends in a generic traceback
        whose real cause (CUDA, memory, driver) is logged much earlier, so show both."""
        # Case-sensitive "SomeError:" finds the exception line, not the INFO/ERROR log prefixes;
        # cut keeps vLLM's very long config lines out of the message.
        first = self._ssh(f'grep -n -m 4 -E "[A-Za-z]+(Error|Exception):" {VLLM_LOG} | cut -c1-300').stdout.strip()
        tail = self._ssh(f"tail -n 8 {VLLM_LOG}").stdout.strip()
        return f"first error lines:\n{first or '(none)'}\nlast lines:\n{tail}"

    def save_log(self, path):
        """Copy the vLLM log of the current or last model to `path`. Best effort: never raises."""
        r = self._ssh(f"cat {VLLM_LOG}", timeout=60)
        if r.returncode == 0:
            Path(path).write_text(r.stdout)
        return r.returncode == 0

    def _stop_model(self):
        """Kill vLLM and wait until the GPU memory is actually free for the next model."""
        self.base_url = self.model = None
        # `[v]llm` / `[V]LLM` keep the patterns from matching this very command line.
        self._ssh('pkill -f "[v]llm serve"; pkill -f "[V]LLM::"; true')
        deadline = time.time() + 120
        used = None
        while time.time() < deadline:
            r = self._ssh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
            try:
                used = max(int(x) for x in r.stdout.split())
            except ValueError:
                used = None
            if used is not None and used < GPU_FREE_MIB:
                return
            time.sleep(3)
        raise ProvisionError(f"GPU memory still in use after stopping vLLM (used: {used} MiB)")

    def logs(self):
        """Request container logs; best effort, for debugging a machine that will not start."""
        try:
            return _call("PUT", f"/v0/instances/request_logs/{self.instance_id}/", {"tail": "200"})
        except ProvisionError as e:
            return {"error": str(e)}

    def close(self):
        """Destroy the instance and confirm it is gone. Safe to call twice."""
        if self.instance_id is None:
            return
        iid, self.instance_id = self.instance_id, None
        self.base_url = self.model = None
        last = None
        for attempt in range(5):
            try:
                destroy(iid)
                if get_instance(iid) is None:
                    self.log(f"Instance {iid} destroyed")
                    return
            except ProvisionError as e:
                last = e
            time.sleep(3)
        # Billing continues for a machine left running. Make the failure impossible to miss.
        print(f"!!! COULD NOT CONFIRM TEARDOWN OF INSTANCE {iid} ({last}). "
              f"Destroy it by hand: vastai destroy instance {iid}", file=sys.stderr)


def _cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="launch, wait for health, print URL, then wait for Enter and tear down")
    up.add_argument("config")
    up.add_argument("hf_id")
    sub.add_parser("status", help="list instances made by this code")
    down = sub.add_parser("down", help="destroy an instance")
    down.add_argument("instance_id", nargs="?")
    down.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if args.cmd == "up":
        import yaml  # only the CLI needs it
        cfg = yaml.safe_load(Path(args.config).read_text())
        with VllmServer(cfg["provider"], cfg["vllm"]) as server:
            server.serve(args.hf_id)
            print(f"\nReady: {server.base_url}/v1   (instance {server.instance_id})")
            input("Press Enter to tear down...")
    elif args.cmd == "status":
        found = list_instances()
        for i in found:
            print(i["id"], i.get("actual_status"), i.get("public_ipaddr"), f"${i.get('dph_total')}/h", i.get("label"))
        if not found:
            print("No instances running.")
    elif args.cmd == "down":
        ids = [i["id"] for i in list_instances()] if args.all else [args.instance_id]
        if not args.all and not args.instance_id:
            ap.error("give an instance id or --all")
        for iid in ids:
            destroy(iid)
            print(f"Destroyed {iid}")


if __name__ == "__main__":
    try:
        _cli()
    except ProvisionError as e:
        sys.exit(f"error: {e}")
