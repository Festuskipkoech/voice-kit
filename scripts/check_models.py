"""Check models.toml against the Hugging Face repositories it points at.

For every file listed in the registry this confirms that the file exists in
the repository and that its SHA-256 equals the checksum in models.toml.

  * Large files (stored with Git LFS) are checked from the repository
    listing, which carries their SHA-256, so nothing is downloaded.
  * Small files (tokenizers, config.json) are not stored with LFS. They are
    downloaded and hashed. A small file bigger than --max-download-mb is
    reported as unverifiable instead of being downloaded.

The path of each file is built the way scripts/download_models.py builds it:
<registry path>/<file>. A file in the repository that no model uses is only
reported as a note.

Usage:
    python3 scripts/check_models.py --registry models.toml

Exit codes:
    0  every file is present and its checksum matches
    1  a file is missing, has no checksum, or has the wrong checksum
    2  the Hugging Face API could not be read (network, or repo not found)
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    import tomllib
except ImportError:  # Python older than 3.11
    import tomli as tomllib  # type: ignore

ENDPOINT = "https://huggingface.co"
DEFAULT_MAX_DOWNLOAD_MB = 20
_NEXT_LINK = re.compile(r'<([^>]+)>\s*;\s*rel="next"')


class HubError(Exception):
    """The Hugging Face API could not be read. Not a registry problem."""


def load_registry(path):
    with open(path, "rb") as f:
        return tomllib.load(f)["models"]


def http_get(url, retries=3, timeout=30):
    """Return (body, headers) for url. Transient errors are retried."""
    headers = {"User-Agent": "voicekit-check-models"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), dict(response.headers)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise HubError(f"{url}: HTTP {e.code}") from e
            last = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
        time.sleep(2**attempt)
    raise HubError(f"{url}: {last}")


def list_repo(repo, fetch=http_get, endpoint=ENDPOINT):
    """Map path -> {"size": int, "sha256": str or None} for every file in repo.

    sha256 is only known for LFS files; it is None for small plain files.
    """
    url = f"{endpoint}/api/models/{repo}/tree/main?recursive=true"
    files = {}
    while url:
        body, headers = fetch(url)
        for item in json.loads(body):
            if item.get("type") != "file":
                continue
            lfs = item.get("lfs") or {}
            files[item["path"]] = {
                "size": item.get("size", 0),
                "sha256": lfs.get("oid"),
            }
        link = next((v for k, v in headers.items() if k.lower() == "link"), "")
        match = _NEXT_LINK.search(link)
        url = match.group(1) if match else None
    return files


def check_registry(registry, listings, download, max_bytes):
    """Compare the registry with the repository listings.

    listings:  repo -> output of list_repo
    download:  function (repo, path) -> bytes, used for small plain files
    Returns (ok, problems, notes), each a list of text lines.
    """
    ok, problems, notes = [], [], []
    used = {}

    for name, entry in sorted(registry.items()):
        repo = entry["repo"]
        listing = listings[repo]
        files = entry.get("files", [])
        if not files:
            notes.append(f"{name}: no files listed, nothing to check")
            continue

        for filename in files:
            path = f"{entry['path']}/{filename}"
            used.setdefault(repo, set()).add(path)
            label = f"{name}: {path}"

            want = (entry.get("sha256") or {}).get(filename)
            if not want:
                problems.append(f"{label}: no checksum in the registry")
                continue

            info = listing.get(path)
            if info is None:
                problems.append(f"{label}: not found in {repo}")
                continue

            if info["sha256"]:
                got = info["sha256"]
            elif info["size"] > max_bytes:
                problems.append(
                    f"{label}: {info['size']} bytes is too large to download and verify"
                )
                continue
            else:
                got = hashlib.sha256(download(repo, path)).hexdigest()

            if got == want:
                ok.append(label)
            else:
                problems.append(
                    f"{label}: checksum mismatch (registry {want}, hub {got})"
                )

    for repo, listing in sorted(listings.items()):
        unused = set(listing) - used.get(repo, set()) - {".gitattributes"}
        for path in sorted(unused):
            notes.append(f"unused file in {repo}: {path}")

    return ok, problems, notes


def main(argv=None, fetch=http_get):
    parser = argparse.ArgumentParser(
        description="Check models.toml against Hugging Face"
    )
    parser.add_argument("--registry", default="models.toml")
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument(
        "--max-download-mb",
        type=int,
        default=DEFAULT_MAX_DOWNLOAD_MB,
        help="largest plain (non-LFS) file that is downloaded to be hashed",
    )
    args = parser.parse_args(argv)

    registry = load_registry(args.registry)
    repos = sorted({entry["repo"] for entry in registry.values()})

    def download(repo, path):
        quoted = urllib.parse.quote(path)
        body, _ = fetch(f"{args.endpoint}/{repo}/resolve/main/{quoted}")
        return body

    try:
        listings = {r: list_repo(r, fetch, args.endpoint) for r in repos}
        ok, problems, notes = check_registry(
            registry, listings, download, args.max_download_mb * 1024 * 1024
        )
    except HubError as e:
        print(f"ERROR: could not read Hugging Face: {e}", file=sys.stderr)
        return 2

    for line in ok:
        print(f"ok       {line}")
    for line in notes:
        print(f"note     {line}")
    for line in problems:
        print(f"PROBLEM  {line}")
    print(f"\n{len(ok)} ok, {len(problems)} problems, {len(notes)} notes")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())