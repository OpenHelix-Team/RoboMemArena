"""Run the historical self-contained server, recording imported baseline code."""
import importlib.util
from pathlib import Path
import sys

from provenance import snapshot_imports

path = Path(__file__).resolve().parents[1] / "vendor/counting/scripts/serve_policy_selfcontained.py"
spec = importlib.util.spec_from_file_location("_frozen_counting_server", path)
server = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = server
spec.loader.exec_module(server)
original = server.create_policy


def create_policy(args):
    policy = original(args)
    snapshot_imports("server")
    return policy


if __name__ == "__main__":
    server.create_policy = create_policy
    server.logging.basicConfig(level=server.logging.INFO, force=True)
    server.main(server.tyro.cli(server.Args))
