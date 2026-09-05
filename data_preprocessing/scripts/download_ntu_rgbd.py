from __future__ import annotations

import argparse
import concurrent.futures
import getpass
import http.cookiejar
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path


BASE_URL = "https://rose1.ntu.edu.sg"
LOGIN_PATH = "/login/?next=/dataset/actionRecognition/download"
DOWNLOAD_PATH = "/dataset/actionRecognition/download"

NTU60_FILES = {
    "skeleton": tuple(range(157, 158)),
    "rgb": tuple(range(125, 142)),
}
NTU120_EXTRA_FILES = {
    "skeleton": tuple(range(158, 159)),
    "rgb": tuple(range(142, 157)),
}


@dataclass(frozen=True, slots=True)
class RemoteFile:
    download_id: int
    filename: str
    size: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Authenticated, resumable downloader for NTU RGB+D archives."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("ntu60", "ntu120"), default="ntu60")
    parser.add_argument(
        "--modality",
        action="append",
        choices=("skeleton", "rgb"),
        help="Repeat to select modalities; defaults to skeleton and RGB.",
    )
    parser.add_argument(
        "--download-id",
        type=int,
        action="append",
        default=None,
        help="Download only explicit ROSE Lab file ids; overrides dataset/modality selection.",
    )
    parser.add_argument(
        "--cookie-file",
        type=Path,
        default=None,
        help="Netscape-format cookie jar from an authenticated ROSE Lab session.",
    )
    parser.add_argument("--username", default=os.environ.get("ROSE_USERNAME"))
    parser.add_argument("--parallel-files", type=int, default=4)
    parser.add_argument("--segments-per-file", type=int, default=1)
    parser.add_argument("--list-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.parallel_files < 1 or args.segments_per_file < 1:
        raise ValueError("parallel-files and segments-per-file must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    password = os.environ.get("ROSE_PASSWORD")
    if args.username and not password and args.cookie_file is None and sys.stdin.isatty():
        password = getpass.getpass("ROSE Lab password: ")
    opener = authenticated_opener(
        cookie_file=args.cookie_file,
        username=args.username,
        password=password,
    )
    ids = selected_download_ids(
        dataset=args.dataset,
        modalities=tuple(args.modality or ("skeleton", "rgb")),
        explicit_ids=args.download_id,
    )
    remote_files = [inspect_remote_file(opener, download_id) for download_id in ids]
    for item in remote_files:
        print(f"{item.download_id}: {item.filename} ({item.size} bytes)")
    if args.list_only:
        return 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel_files) as pool:
        futures = {
            pool.submit(
                download_remote_file,
                opener,
                item,
                args.output_dir,
                args.segments_per_file,
            ): item
            for item in remote_files
        }
        for future in concurrent.futures.as_completed(futures):
            item = futures[future]
            path = future.result()
            print(f"complete: {item.filename} -> {path}")
    return 0


def selected_download_ids(
    *,
    dataset: str,
    modalities: tuple[str, ...],
    explicit_ids: list[int] | None,
) -> tuple[int, ...]:
    if explicit_ids:
        return tuple(dict.fromkeys(int(value) for value in explicit_ids))
    groups = dict(NTU60_FILES)
    if dataset == "ntu120":
        groups = {
            key: NTU60_FILES[key] + NTU120_EXTRA_FILES[key]
            for key in NTU60_FILES
        }
    return tuple(
        download_id
        for modality in modalities
        for download_id in groups[modality]
    )


def authenticated_opener(
    *,
    cookie_file: Path | None,
    username: str | None,
    password: str | None,
) -> urllib.request.OpenerDirector:
    cookies = http.cookiejar.MozillaCookieJar(str(cookie_file) if cookie_file else None)
    if cookie_file is not None and cookie_file.is_file():
        cookies.load(ignore_discard=True, ignore_expires=True)
        # curl writes session cookies with an expiry value of 0. Python treats
        # that as Unix epoch unless it is normalized back to a session cookie.
        for cookie in cookies:
            if cookie.expires == 0:
                cookie.expires = None
                cookie.discard = True
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookies))
    if session_is_valid(opener):
        return opener
    if not username or not password:
        raise RuntimeError(
            "ROSE Lab login is required. Supply --cookie-file with a valid session, "
            "or set ROSE_USERNAME and ROSE_PASSWORD."
        )

    login_url = BASE_URL + LOGIN_PATH
    login_html = opener.open(login_url).read().decode("utf-8")
    match = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', login_html)
    if match is None:
        raise RuntimeError("Unable to find the ROSE Lab CSRF token")
    payload = urllib.parse.urlencode(
        {
            "csrfmiddlewaretoken": match.group(1),
            "username": username,
            "password": password,
            "next": DOWNLOAD_PATH,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        BASE_URL + "/login/",
        data=payload,
        headers={"Referer": login_url},
    )
    opener.open(request).read()
    if not session_is_valid(opener):
        raise RuntimeError("ROSE Lab login failed; check the supplied credentials")
    if cookie_file is not None:
        cookie_file.parent.mkdir(parents=True, exist_ok=True)
        cookies.save(ignore_discard=True, ignore_expires=True)
        os.chmod(cookie_file, 0o600)
    return opener


def session_is_valid(opener: urllib.request.OpenerDirector) -> bool:
    response = opener.open(BASE_URL + DOWNLOAD_PATH)
    final_url = response.geturl()
    body = response.read(4096).decode("utf-8", errors="ignore")
    return "/login/" not in final_url and "Login for Dataset" not in body


def inspect_remote_file(
    opener: urllib.request.OpenerDirector, download_id: int
) -> RemoteFile:
    request = urllib.request.Request(
        f"{BASE_URL}{DOWNLOAD_PATH}/{download_id}",
        method="HEAD",
    )
    with opener.open(request) as response:
        disposition = response.headers.get("Content-Disposition", "")
        match = re.search(r"filename=\"?([^\";]+)", disposition)
        if match is None:
            raise RuntimeError(f"Download {download_id} did not provide a filename")
        size_header = response.headers.get("Content-Length")
        if size_header is None:
            raise RuntimeError(f"Download {download_id} did not provide Content-Length")
        return RemoteFile(download_id, Path(match.group(1)).name, int(size_header))


def download_remote_file(
    opener: urllib.request.OpenerDirector,
    remote: RemoteFile,
    output_dir: Path,
    segments: int,
) -> Path:
    destination = output_dir / remote.filename
    part_dir = output_dir / f".{remote.filename}.parts"
    if destination.is_file() and destination.stat().st_size == remote.size:
        if part_dir.is_dir():
            shutil.rmtree(part_dir)
        return destination
    if segments == 1:
        _download_single(opener, remote, destination)
        return destination

    existing = destination.stat().st_size if destination.is_file() else 0
    if existing > remote.size:
        raise RuntimeError(f"Existing file is larger than remote file: {destination}")
    part_dir.mkdir(parents=True, exist_ok=True)
    ranges = segment_ranges(existing, remote.size, segments)
    part_paths = [
        part_dir / f"part_{index:03d}_{start}_{end}"
        for index, (start, end) in enumerate(ranges)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=segments) as pool:
        futures = [
            pool.submit(
                _download_range,
                opener,
                remote.download_id,
                start,
                end,
                part_path,
            )
            for (start, end), part_path in zip(ranges, part_paths, strict=True)
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    with destination.open("ab" if existing else "wb") as target:
        for part_path in part_paths:
            with part_path.open("rb") as source:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    if destination.stat().st_size != remote.size:
        raise RuntimeError(
            f"Assembled size mismatch for {remote.filename}: "
            f"{destination.stat().st_size} != {remote.size}"
        )
    shutil.rmtree(part_dir)
    return destination


def segment_ranges(start: int, stop: int, segments: int) -> list[tuple[int, int]]:
    if not 0 <= start < stop:
        raise ValueError(f"Expected 0 <= start < stop, got start={start}, stop={stop}")
    count = min(segments, stop - start)
    return [
        (
            start + (stop - start) * index // count,
            start + (stop - start) * (index + 1) // count - 1,
        )
        for index in range(count)
    ]


def _download_single(
    opener: urllib.request.OpenerDirector,
    remote: RemoteFile,
    destination: Path,
) -> None:
    existing = destination.stat().st_size if destination.is_file() else 0
    if existing > remote.size:
        raise RuntimeError(f"Existing file is larger than remote file: {destination}")
    if existing == remote.size:
        return
    request = urllib.request.Request(
        f"{BASE_URL}{DOWNLOAD_PATH}/{remote.download_id}",
        headers={"Range": f"bytes={existing}-{remote.size - 1}"} if existing else {},
    )
    mode = "ab" if existing else "wb"
    with opener.open(request) as response:
        if existing and response.status != 206:
            raise RuntimeError(f"Server ignored resume range for {remote.filename}")
        with destination.open(mode) as target:
            shutil.copyfileobj(response, target, length=8 * 1024 * 1024)
    if destination.stat().st_size != remote.size:
        raise RuntimeError(
            f"Downloaded size mismatch for {remote.filename}: "
            f"{destination.stat().st_size} != {remote.size}"
        )


def _download_range(
    opener: urllib.request.OpenerDirector,
    download_id: int,
    start: int,
    end: int,
    destination: Path,
) -> None:
    expected = end - start + 1
    existing = destination.stat().st_size if destination.is_file() else 0
    if existing > expected:
        raise RuntimeError(f"Range part is too large: {destination}")
    if existing == expected:
        return
    request = urllib.request.Request(
        f"{BASE_URL}{DOWNLOAD_PATH}/{download_id}",
        headers={"Range": f"bytes={start + existing}-{end}"},
    )
    with opener.open(request) as response:
        if response.status != 206:
            raise RuntimeError(f"Server ignored byte range for download {download_id}")
        with destination.open("ab" if existing else "wb") as target:
            shutil.copyfileobj(response, target, length=8 * 1024 * 1024)
    if destination.stat().st_size != expected:
        raise RuntimeError(
            f"Range size mismatch for {destination}: {destination.stat().st_size} != {expected}"
        )


if __name__ == "__main__":
    sys.exit(main())
