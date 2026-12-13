"""Prepare the verified evaluation package without assuming a Dataset folder name."""

from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_project(working=Path("/kaggle/working"), inputs=Path("/kaggle/input")):
    working, inputs = Path(working).resolve(), Path(inputs).resolve()
    if not working.is_dir():
        raise RuntimeError("Hãy chạy notebook bằng kernel Kaggle.")
    root = working / "smart-buildings"
    marker = "sb_kaggle_package.json"
    required = {"kaggle_requirements.txt", "run_kaggle_experiments.py", "pyproject.toml"}

    def package_record(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data.get("kind") != "smart-buildings-kaggle-evaluation"
                or data.get("schema_version") != 1 or not isinstance(data.get("files"), dict)
                or not required.issubset(data["files"])):
            raise RuntimeError(f"Gói không có đủ file chạy đánh giá: {path}")
        for name, expected in data["files"].items():
            rel = PurePosixPath(name)
            if (rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name
                    or not isinstance(expected, str) or len(expected) != 64
                    or any(c not in "0123456789abcdef" for c in expected)):
                raise RuntimeError(f"Đường dẫn hoặc hash không hợp lệ trong gói: {name}")
        return data

    existing = root / marker
    identity = file_sha(existing) if existing.is_file() else None
    if identity:
        record = package_record(existing)
        missing = []
        for name, expected in record["files"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()):
                raise RuntimeError(f"Đường dẫn vượt thư mục dự án: {name}")
            if not path.is_file():
                missing.append(name)
            elif file_sha(path) != expected:
                raise RuntimeError(f"File đã thay đổi: {name}. Hãy giữ checkpoint và dùng workspace mới.")
        if not missing:
            print("Đã kiểm tra gói:", root)
            return root

    def install(source):
        record = package_record(source / marker)
        # Validate the whole source and all existing destinations before copying.
        pending = []
        for name, expected in record["files"].items():
            origin, target = (source / name).resolve(), (root / name).resolve()
            if not origin.is_relative_to(source.resolve()) or not target.is_relative_to(root.resolve()):
                raise RuntimeError(f"Đường dẫn vượt thư mục dự án: {name}")
            if not origin.is_file() or file_sha(origin) != expected:
                raise RuntimeError(f"Dataset bị thiếu hoặc hỏng file: {name}")
            if target.exists():
                if not target.is_file() or file_sha(target) != expected:
                    raise RuntimeError(f"Không ghi đè file đã thay đổi: {name}. Hãy giữ checkpoint và dùng workspace mới.")
            else:
                pending.append((origin, target))
        for origin, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".bootstrap.tmp")
            shutil.copyfile(origin, temporary)
            temporary.replace(target)
        if not existing.exists():
            temporary = existing.with_name(marker + ".bootstrap.tmp")
            shutil.copyfile(source / marker, temporary)
            temporary.replace(existing)
        print("Đã chuẩn bị gói:", root, "| bổ sung", len(pending), "file")
        return root

    packages = list(inputs.rglob(marker)) if inputs.is_dir() else []
    matches = [p for p in packages if identity is None or file_sha(p) == identity]
    if matches:
        if len({file_sha(p) for p in matches}) != 1:
            raise RuntimeError("Có nhiều phiên bản gói. Chỉ đính kèm một phiên bản Dataset muốn dùng.")
        return install(matches[0].parent)

    # Kaggle may leave an uploaded ZIP intact, or change its display filename.
    archives = []
    member = "smart-buildings/" + marker
    for path in inputs.rglob("*.zip") if inputs.is_dir() else []:
        try:
            with zipfile.ZipFile(path) as archive:
                if member in archive.namelist():
                    digest = hashlib.sha256(archive.read(member)).hexdigest()
                    if identity is None or digest == identity:
                        archives.append((path, digest))
        except zipfile.BadZipFile:
            continue
    if not archives:
        raise RuntimeError("Chưa có đủ gói trong /kaggle/working và không tìm thấy Dataset tương ứng. "
                           "Dùng Add Input để đính kèm Dataset chứa smart_buildings_kaggle_bundle.zip, rồi chạy lại ô này.")
    if len({digest for _, digest in archives}) != 1:
        raise RuntimeError("Có nhiều phiên bản ZIP. Chỉ đính kèm một phiên bản gói muốn dùng.")
    with tempfile.TemporaryDirectory(prefix="sb-unpack-", dir=working) as directory:
        directory = Path(directory).resolve()
        # This explicit path check also bounds the TemporaryDirectory cleanup.
        if not directory.is_relative_to(working):
            raise RuntimeError("Thư mục giải nén vượt workspace")
        with zipfile.ZipFile(archives[0][0]) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise RuntimeError("ZIP có đường dẫn trùng lặp")
            for info in archive.infolist():
                rel = PurePosixPath(info.filename)
                if (rel.is_absolute() or ".." in rel.parts or "\\" in info.filename
                        or ":" in info.filename or not (directory / info.filename).resolve().is_relative_to(directory)
                        or (info.external_attr >> 16) & 0o170000 == 0o120000):
                    raise RuntimeError("Đường dẫn không hợp lệ trong ZIP")
            archive.extractall(directory)
        return install(directory / "smart-buildings")
