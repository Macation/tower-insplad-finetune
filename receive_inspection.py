"""Receive verified inspection records from a Jetson over SFTP."""

import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import posixpath
import socket
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from inspection_records import MANIFEST, MAX_MANIFEST_BYTES, event_id_supported, read_manifest, utc_now

DEFAULT_HOST = "192.168.55.1"
DEFAULT_FINGERPRINT = "SHA256:MS8p4kXlVmAoRA9/W0WZvA41Ob8dHtiDqBWsX+XJsOU"
WINDOWS_DATA = Path("D:/CodexData/workspaces/jetson-inspection")


def load_ssh():
    runtime = WINDOWS_DATA / "windows-runtime"
    if os.name == "nt" and runtime.is_dir():
        sys.path.insert(0, str(runtime))
    import paramiko
    return paramiko


@contextmanager
def connect(host, port, user, password, fingerprint, key=None):
    ssh = load_ssh()
    with socket.create_connection((host, port), timeout=8) as connection:
        transport = ssh.Transport(connection)
        try:
            transport.banner_timeout = 8
            transport.auth_timeout = 10
            transport.start_client(timeout=8)
            host_key = transport.get_remote_server_key()
            digest = base64.b64encode(hashlib.sha256(host_key.asbytes()).digest()).decode().rstrip("=")
            if not hmac.compare_digest(f"SHA256:{digest}", fingerprint):
                raise ValueError(f"SSH host key mismatch for {host}")
            if key is None:
                transport.auth_password(user, password, fallback=False)
            else:
                transport.auth_publickey(user, key)
            transport.set_keepalive(10)
            yield transport
        finally:
            transport.close()


def verify_file(handle, item, target=None):
    digest = hashlib.sha256()
    remaining = item["bytes"]
    while remaining:
        chunk = handle.read(min(remaining, 256 * 1024))
        if not chunk:
            raise ValueError(f"Incomplete transfer for {item['name']}")
        digest.update(chunk)
        if target is not None:
            target.write(chunk)
        remaining -= len(chunk)
    if handle.read(1) or not hmac.compare_digest(digest.hexdigest(), item["sha256"]):
        raise ValueError(f"Checksum mismatch for {item['name']}")


def receive_bundle(sftp, remote_path, destination, event_id):
    with sftp.open(posixpath.join(remote_path, MANIFEST), "rb") as remote:
        manifest_bytes = remote.read(MAX_MANIFEST_BYTES + 1)
    manifest = read_manifest(manifest_bytes, event_id)
    final = destination / event_id
    if final.exists():
        if (final / MANIFEST).read_bytes() != manifest_bytes:
            raise ValueError(f"Local record differs for {event_id}")
        for item in manifest["files"]:
            with (final / item["name"]).open("rb") as source:
                verify_file(source, item)
        return False

    with tempfile.TemporaryDirectory(dir=destination, prefix=f".{event_id}.") as stage:
        stage = Path(stage).resolve()
        if stage.parent != destination:
            raise ValueError("Invalid receive staging location")
        for item in manifest["files"]:
            remote_file = posixpath.join(remote_path, item["name"])
            with sftp.open(remote_file, "rb") as source, (stage / item["name"]).open("wb") as target:
                verify_file(source, item, target)
        (stage / MANIFEST).write_bytes(manifest_bytes)
        (stage / "received.json").write_text(
            json.dumps({"received_at_utc": utc_now()}, indent=2) + "\n", encoding="utf-8"
        )
        try:
            os.rename(stage, final)
        except FileExistsError:
            if (final / MANIFEST).read_bytes() != manifest_bytes:
                raise ValueError(f"Conflicting local record for {event_id}")
            return False
    print(f"Received {event_id} {manifest['kind']} {manifest['mission']}", flush=True)
    return True


def receive_available(sftp, remote_root, destination, checked):
    count = 0
    for entry in sorted(sftp.listdir_attr(remote_root), key=lambda item: item.filename):
        event_id = entry.filename
        if not event_id_supported(event_id) or not stat.S_ISDIR(entry.st_mode):
            continue
        if event_id in checked:
            continue
        try:
            count += receive_bundle(sftp, posixpath.join(remote_root, event_id), destination, event_id)
        except ValueError as error:
            print(f"Record {event_id} rejected: {error}", file=sys.stderr, flush=True)
            continue
        checked.add(event_id)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", default=22, type=int)
    parser.add_argument("--user", default="jetson")
    parser.add_argument("--fingerprint", default=DEFAULT_FINGERPRINT)
    parser.add_argument("--key", type=Path, help="Use an existing authorized SSH private key")
    parser.add_argument("--remote", default="tower_inspection/data/ready")
    parser.add_argument("--out", type=Path, default=WINDOWS_DATA / "received" if os.name == "nt" else Path("received"))
    parser.add_argument("--watch", type=float, metavar="SECONDS")
    args = parser.parse_args()
    if args.watch is not None and args.watch <= 0:
        parser.error("--watch must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    ssh = load_ssh()
    key = None
    password = None
    if args.key is None:
        password = getpass.getpass("Jetson SSH password: ")
    else:
        try:
            key = ssh.PKey.from_path(args.key)
        except ssh.PasswordRequiredException:
            key = ssh.PKey.from_path(args.key, passphrase=getpass.getpass("SSH key passphrase: ").encode())
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    checked = set()
    while True:
        try:
            with connect(args.host, args.port, args.user, password, args.fingerprint, key) as transport:
                with ssh.SFTPClient.from_transport(transport) as sftp:
                    sftp.get_channel().settimeout(12)
                    remote_root = posixpath.join(sftp.normalize("."), args.remote)
                    while True:
                        count = receive_available(sftp, remote_root, destination, checked)
                        if args.watch is None:
                            print(f"{count} new record(s)", flush=True)
                            return
                        time.sleep(args.watch)
        except ssh.AuthenticationException:
            raise SystemExit("Jetson SSH authentication failed")
        except (OSError, EOFError, ssh.SSHException) as error:
            if args.watch is None:
                raise SystemExit(f"SFTP connection failed: {error}") from error
            print(f"Waiting for Jetson: {error}", file=sys.stderr, flush=True)
            time.sleep(max(1, args.watch))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
