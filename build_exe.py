import os
import re
import shutil
import subprocess
import sys
import zipfile
from fnmatch import fnmatch


APP_NAME = "HDA436T-485-MB-OB"
DEFAULT_VERSION = "0.1.0"
REQUIRED_PYTHON_VERSION = (3, 10, 13)
ICON_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]

EXCLUDE_MODULES = [
    "PySide6",
    "PySide2",
    "PyQt6",
    "IPython",
    "jupyter",
    "jupyter_rfb",
    "notebook",
    "nbformat",
    "pytest",
    "sphinx",
    "dask",
    "scipy",
    "numba",
    "llvmlite",
    "h5py",
    "mpi4py",
    "pandas",
    "skimage",
    "black",
    "tkinter",
    "zmq",
]

RUNTIME_DLL_PATTERNS = [
    "ffi*.dll",
    "libssl*.dll",
    "libcrypto*.dll",
    "libexpat*.dll",
    "expat.dll",
    "liblzma*.dll",
    "libbz2*.dll",
    "libmpdec*.dll",
    "zlib*.dll",
    "libpng*.dll",
    "libjpeg*.dll",
    "Qt5*_conda.dll",
]


def check_python_version():
    current = sys.version_info[:3]
    if current != REQUIRED_PYTHON_VERSION:
        required_text = ".".join(str(part) for part in REQUIRED_PYTHON_VERSION)
        current_text = ".".join(str(part) for part in current)
        raise RuntimeError(
            f"Build requires Python {required_text}, current Python is {current_text}. "
            "Please create and use the verified build environment: "
            f"conda create -n hda436t_build python={required_text} -y"
        )


def ensure_icon_ico(project_dir):
    icon_png = os.path.join(project_dir, "icon", "icon.png")
    icon_ico = os.path.join(project_dir, "icon", "icon.ico")
    if os.path.exists(icon_ico) or not os.path.exists(icon_png):
        return icon_ico

    from PIL import Image

    image = Image.open(icon_png).convert("RGBA")
    image.save(icon_ico, format="ICO", sizes=ICON_SIZES)
    return icon_ico


def read_version(project_dir):
    version_path = os.path.join(project_dir, "version.txt")
    if not os.path.exists(version_path):
        with open(version_path, "w", encoding="utf-8") as f:
            f.write(DEFAULT_VERSION + "\n")
        return DEFAULT_VERSION

    with open(version_path, "r", encoding="utf-8") as f:
        version = f.readline().strip()
    return version or DEFAULT_VERSION


def safe_version_name(version):
    return re.sub(r"[^0-9A-Za-z._-]+", "_", version).strip("._-") or DEFAULT_VERSION


def iter_runtime_dlls(conda_bin):
    if not os.path.isdir(conda_bin):
        return
    for dll_name in os.listdir(conda_bin):
        lower_name = dll_name.lower()
        if any(fnmatch(lower_name, pattern.lower()) for pattern in RUNTIME_DLL_PATTERNS):
            yield os.path.join(conda_bin, dll_name)


def write_release_zip(project_dir, version):
    safe_version = safe_version_name(version)
    package_name = f"{APP_NAME}_v{safe_version}"
    package_dir = os.path.join(project_dir, "dist", package_name)
    release_dir = os.path.join(project_dir, "release")
    zip_name = f"{package_name}.zip"
    zip_path = os.path.join(release_dir, zip_name)

    if not os.path.isdir(package_dir):
        raise RuntimeError(f"Build output not found: {package_dir}")

    os.makedirs(release_dir, exist_ok=True)
    if os.path.exists(zip_path):
        os.remove(zip_path)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(package_dir):
            for filename in files:
                if filename.lower() == "version.txt":
                    continue
                path = os.path.join(root, filename)
                rel_path = os.path.relpath(path, package_dir)
                zf.write(path, os.path.join(package_name, rel_path))

    return zip_path


def move_versioned_dist(project_dir, version):
    safe_version = safe_version_name(version)
    source_dir = os.path.join(project_dir, "dist", APP_NAME)
    package_name = f"{APP_NAME}_v{safe_version}"
    target_dir = os.path.join(project_dir, "dist", package_name)

    if not os.path.isdir(source_dir):
        raise RuntimeError(f"Build output not found: {source_dir}")
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.replace(source_dir, target_dir)
    return target_dir


def main():
    check_python_version()
    project_dir = os.path.dirname(os.path.abspath(__file__))
    version = read_version(project_dir)
    src_dir = os.path.join(project_dir, "src")
    entry_script = os.path.join(src_dir, "hda436t_app", "main.py")
    icon_ico = ensure_icon_ico(project_dir)
    conda_bin = os.path.join(sys.prefix, "Library", "bin")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        APP_NAME,
        "--add-data",
        f"{os.path.join(project_dir, 'icon')}{os.pathsep}icon",
        "--paths",
        src_dir,
    ]

    if os.path.isdir(conda_bin):
        cmd[10:10] = ["--paths", conda_bin]
        for dll_path in iter_runtime_dlls(conda_bin):
            cmd[10:10] = ["--add-binary", f"{dll_path}{os.pathsep}."]

    for module_name in EXCLUDE_MODULES:
        cmd[10:10] = ["--exclude-module", module_name]

    if os.path.exists(icon_ico):
        cmd.extend(["--icon", icon_ico])

    cmd.append(entry_script)

    env = os.environ.copy()
    env["QT_API"] = "pyqt5"
    if os.path.isdir(conda_bin):
        env["PATH"] = conda_bin + os.pathsep + env.get("PATH", "")
    subprocess.check_call(cmd, cwd=project_dir, env=env)
    package_dir = move_versioned_dist(project_dir, version)
    exe_path = os.path.join(package_dir, f"{APP_NAME}.exe")
    zip_path = write_release_zip(project_dir, version)
    print(package_dir)
    print(exe_path)
    print(zip_path)


if __name__ == "__main__":
    main()
