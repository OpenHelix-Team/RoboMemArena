"""Resident original VLA with explicit episode seed reset, no online scene truth.

CPU wrapper has only stdlib dependencies. Main delegates historical Args/main and
runtime.serve.create_policy (including its source snapshot). Before env creation,
client.infer({'_campaign_seed': seed, '_campaign_episode': id}) must succeed
exactly once for that episode ID. A seed may repeat for another task/candidate.
The historical WebSocket server adds server_timing to the returned ack on wire.
No completion inference or implicit retry: parent owns episode terminal receipts.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import sys
from threading import Lock
import uuid


FIXED_SEEDS = (70, 79, 91, 97, 99)
VLA_CONFIG = "pi05_libero_robomemarena_fullvlm_v2_noflip_dataset"
NORM_ASSET_ID = "robomemarena_fullvlm_v2_noflip_dataset_v2"


def check_norm_source(assets, campaign):
    # Historical bind_checkpoint_assets derives this asset_id from the frozen
    # config's repo_id basename; hash the file that factory actually consumes.
    root, norm = Path(assets["vla_checkpoint"]), Path(assets["norm_path"])
    if (campaign["vla_config"] != VLA_CONFIG or norm != root / "assets" / NORM_ASSET_ID / "norm_stats.json"
            or norm.resolve().parent.parent.parent != root.resolve()):
        raise ValueError("Require original config and exact checkpoint-local factory norm source")
    return norm


def allowed_seeds(value):
    if (not isinstance(value, (list, tuple)) or not value
            or any(type(seed) is not int for seed in value) or len(set(value)) != len(value)):
        raise ValueError("Expected a nonempty unique integer seed list")
    seeds = tuple(value)
    if not all(50 <= seed <= 99 for seed in seeds):
        raise ValueError("Service capability seeds must be within50..99; never100/101")
    return seeds


def seeds_from_environment(environ=None):
    env = os.environ if environ is None else environ
    if "ONLINE_SERVER_SEEDS_JSON" not in env:
        raise ValueError("Missing approved ONLINE_SERVER_SEEDS_JSON")
    return allowed_seeds(json.loads(env["ONLINE_SERVER_SEEDS_JSON"]))


def validate_service_identity(value):
    """Validate the wire schema without importing a model or trusting env user."""
    fields = {"schema", "service_instance", "unix_user", "slurm_job_id", "slurm_step_id", "node", "cuda_uuid",
              "producer_commit", "vla_checkpoint", "vla_config", "norm_sha256", "vla_lock_sha256",
              "wrapper_sha256", "official_commit", "allowed_seeds", "port"}
    if not isinstance(value, dict) or set(value) != fields or value["schema"] != "online-vla-service-identity-v2":
        raise ValueError("Incomplete/unrecognized service identity")
    value = deepcopy(value)
    instance = uuid.UUID(value["service_instance"])
    if instance.version != 4 or str(instance) != value["service_instance"]:
        raise ValueError("Require canonical random UUID4 service instance")
    for key in ("producer_commit", "official_commit"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{40}", value[key]):
            raise ValueError("Invalid source identity: " + key)
    for key in ("norm_sha256", "vla_lock_sha256", "wrapper_sha256"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{64}", value[key]):
            raise ValueError("Invalid byte identity: " + key)
    allowed_users = json.loads(os.environ["TASK7_ALLOWED_USERS_JSON"])
    if type(allowed_users) is not list or any(type(name) is not str or not name for name in allowed_users):
        raise ValueError("Expected TASK7_ALLOWED_USERS_JSON to contain Unix account names")
    if value["unix_user"] not in allowed_users:
        raise ValueError("Unapproved service owner")
    for key in ("slurm_job_id", "slurm_step_id"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[0-9]+", value[key]):
            raise ValueError("Require numeric native service Job/Step")
    if (not isinstance(value["cuda_uuid"], str) or not re.fullmatch(
            r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value["cuda_uuid"])
            or not isinstance(value["node"], str) or not re.fullmatch(r"ACD1-[0-9]+", value["node"])
            or not isinstance(value["vla_checkpoint"], str) or not Path(value["vla_checkpoint"]).is_absolute()
            or not isinstance(value["vla_config"], str) or not value["vla_config"]
            or type(value["port"]) is not int or not 1 <= value["port"] <= 65535):
        raise ValueError("Invalid service GPU/node/checkpoint/config/port")
    allowed_seeds(value["allowed_seeds"])
    return value


def identity_from_environment(root, assets, campaign, seeds):
    """Fail before the historical factory if launcher identity/source drifted."""
    value = validate_service_identity(json.loads(os.environ["ONLINE_SERVICE_IDENTITY_JSON"]))
    lock_raw = (root / "locks/vla35999.json").read_bytes()
    lock = json.loads(lock_raw)
    norm = check_norm_source(assets, campaign)
    expected = {
        "unix_user": pwd.getpwuid(os.getuid()).pw_name,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        "node": socket.gethostname().split(".", 1)[0],
        "cuda_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "producer_commit": subprocess.check_output(
            ["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "vla_checkpoint": assets["vla_checkpoint"], "vla_config": campaign["vla_config"],
        "norm_sha256": campaign["norm_sha256"], "vla_lock_sha256": hashlib.sha256(lock_raw).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "official_commit": campaign["official_commit"], "allowed_seeds": list(seeds)}
    if (any(value[key] != target for key, target in expected.items())
            or os.geteuid() != os.getuid() or lock["path"] != assets["vla_checkpoint"]
            or lock["norm_sha256"] != campaign["norm_sha256"]
            or hashlib.sha256(norm.read_bytes()).hexdigest() != campaign["norm_sha256"]):
        raise ValueError("Service identity differs from native process/frozen model/source")
    return value


class EpisodeSeedPolicy:
    """Proxy the exact JAX policy; audit callback receives counters only.

    make_key is jax.random.key in production. seed_host optionally reproduces
    historical Python/NumPy/Torch host seeding. Neither callback's return value
    supplies actions. Normal infer inputs/kwargs/results pass through unchanged.
    """
    def __init__(self, policy, seeds, *, make_key, audit, seed_host=None, service_identity=None):
        if getattr(policy, "_is_pytorch_model", None) is not False or not hasattr(policy, "_rng"):
            raise ValueError("Episode seed reset requires the original JAX Policy")
        if not callable(make_key) or not callable(audit) or (seed_host is not None and not callable(seed_host)):
            raise TypeError("Expected injected seed and write-only audit callbacks")
        self._policy = policy
        self._seeds = allowed_seeds(seeds)
        self._identity = None if service_identity is None else validate_service_identity(service_identity)
        if self._identity is not None and tuple(self._identity["allowed_seeds"]) != self._seeds:
            raise ValueError("Wrapper seed policy differs from service identity")
        self._make_key, self._seed_host, self._audit = make_key, seed_host, audit
        self._used = set()
        self._seed, self._episode, self._calls = None, None, 0
        self._failed = False
        self._lock = Lock()

    @property
    def _is_pytorch_model(self):
        return self._policy._is_pytorch_model

    @property
    def _rng(self):
        return self._policy._rng

    @_rng.setter
    def _rng(self, value):
        # Historical server.main sets this on the wrapper returned by factory.
        # Startup pinning must reach the underlying policy, but is NOT an RPC
        # episode reset and cannot unlock action inference.
        self._policy._rng = value

    @property
    def metadata(self):
        if self._identity is None:
            return self._policy.metadata
        result = deepcopy(self._policy.metadata)
        if not isinstance(result, dict) or "campaign_service" in result:
            raise ValueError("Original metadata must not shadow campaign service identity")
        result["campaign_service"] = deepcopy(self._identity)
        return result

    def infer(self, observation, **kwargs):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent/reentrant seed or infer request")
        try:
            if self._failed:
                raise RuntimeError("Failed episode server requires a new process after its receipt")
            control = isinstance(observation, dict) and any(
                isinstance(key, str) and key.startswith("_campaign_") for key in observation)
            if control:
                if set(observation) != {"_campaign_seed", "_campaign_episode"} or kwargs:
                    raise ValueError("Seed control request requires exactly _campaign_seed and _campaign_episode")
                seed = observation["_campaign_seed"]
                episode = observation["_campaign_episode"]
                if (type(seed) is not int or seed not in self._seeds or not isinstance(episode, str)
                        or not 1 <= len(episode) <= 128 or not episode.strip() or episode in self._used):
                    raise ValueError("Unapproved seed, invalid episode ID or already-used episode ID")
            elif self._seed is None:
                raise RuntimeError("Explicit episode seed reset required before policy inference")
            try:
                if control:
                    if self._seed_host is not None:
                        self._seed_host(seed)
                    self._rng = self._make_key(seed)
                    self._audit({"event": "seed_reset", "campaign_seed": seed, "campaign_episode": episode, "policy_calls": 0})
                    self._seed, self._episode, self._calls = seed, episode, 0
                    self._used.add(episode)
                    return {"campaign_seed": seed, "campaign_episode": episode, "policy_calls": 0}
                index = self._calls + 1
                self._audit({"event": "policy_call_start", "campaign_seed": self._seed,
                             "campaign_episode": self._episode, "policy_call_index": index})
                result = self._policy.infer(observation, **kwargs)
                self._calls = index
                self._audit({"event": "policy_call_complete", "campaign_seed": self._seed,
                             "campaign_episode": self._episode, "policy_call_index": index})
                return result
            except BaseException as exc:
                self._failed = True
                try:
                    self._audit({"event": "seed_reset_failed" if control else "policy_call_failed",
                                 "campaign_seed": seed if control else self._seed,
                                 "campaign_episode": episode if control else self._episode,
                                 "policy_call_index": None if control else index,
                                 "error_type": type(exc).__name__})
                except BaseException:
                    pass  # Preserve original model/reset/audit exception.
                raise
        finally:
            self._lock.release()


def serve_historical(entry, args, *, seeds, audit, make_key, seed_host=None, service_identity=None):
    """Keep historical startup key assignment, factory snapshot and main intact."""
    seeds = allowed_seeds(seeds)
    factory = entry.create_policy
    previous = entry.server.create_policy

    def create_policy(actual_args):
        return EpisodeSeedPolicy(factory(actual_args), seeds, make_key=make_key,
                                 audit=audit, seed_host=seed_host, service_identity=service_identity)

    entry.server.create_policy = create_policy
    try:
        return entry.server.main(args)
    finally:
        entry.server.create_policy = previous


def main():
    seeds = seeds_from_environment()  # Fail before any heavyweight/model import.
    root = Path(__file__).resolve().parents[1]
    assets = json.loads((root / "configs/assets.json").read_text())
    campaign = json.loads((root / "campaign.json").read_text())
    identity = identity_from_environment(root, assets, campaign, seeds)
    out = Path(os.environ["OUT_ROOT"])
    if not out.is_absolute() or not out.is_dir():
        raise ValueError("Require existing absolute parent-owned OUT_ROOT")
    with (out / "online_server_seed_audit.jsonl").open("x", encoding="utf-8") as stream:
        def audit(value):
            stream.write(json.dumps(value, allow_nan=False) + "\n")
            stream.flush()

        # runtime.serve uses the historical script import of provenance; no
        # source file or stable OpenPI policy/server is modified.
        sys.path[:0] = [str(root), str(root / "runtime")]
        from runtime import serve as entry
        args = entry.server.tyro.cli(entry.server.Args)
        if (not isinstance(args.policy, entry.server.Checkpoint)
                or Path(args.policy.dir).resolve() != Path(assets["vla_checkpoint"]).resolve()
                or args.policy.config != campaign["vla_config"] or args.default_prompt is not None or args.record
                or args.port != identity["port"]):
            raise ValueError("Require original self-contained VLA35999 with no prompt fallback/PolicyRecorder")
        import jax

        def seed_host(seed):
            entry.server.random.seed(seed)
            entry.server.np.random.seed(seed)
            entry.server.torch.manual_seed(seed)
            if entry.server.torch.cuda.is_available():
                entry.server.torch.cuda.manual_seed_all(seed)

        entry.server.logging.basicConfig(level=entry.server.logging.INFO, force=True)
        serve_historical(entry, args, seeds=seeds, audit=audit,
                         make_key=jax.random.key, seed_host=seed_host, service_identity=identity)


if __name__ == "__main__":
    main()
