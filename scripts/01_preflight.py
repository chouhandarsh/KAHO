"""Report local hardware, detector operators and download access. No dataset access or training."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audit"


def probe_url(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as reply:
            return {"status": reply.status, "redirected": reply.url != url}
    except OSError as exc:
        return {"error": str(exc)}


def package_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def gpu_check(seed):
    import torch
    import torchvision

    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    with torch.no_grad():
        matrix = torch.eye(16, device="cuda")
        vec = torch.ones(16, 1, device="cuda")
        torch.testing.assert_close(matrix @ vec, vec)
        boxes = torch.tensor([[0., 0., 4., 4.], [0., 0., 4., 4.]], device="cuda")
        scores = torch.tensor([0.9, 0.8], device="cuda")
        if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
            raise RuntimeError("Unexpected NMS result")
        pool = torchvision.ops.roi_align(
            torch.ones(1, 1, 8, 8, device="cuda"), [boxes[:1]], (2, 2), aligned=True
        )
        torch.testing.assert_close(pool, torch.ones_like(pool))
        torch.cuda.synchronize()
    return {
        "gpu": torch.cuda.get_device_name(), "cuda_build": torch.version.cuda,
        "capability": list(torch.cuda.get_device_capability()),
        "passed": ["matrix multiplication", "NMS", "RoIAlign"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage1.yaml")
    parser.add_argument("--offline", action="store_true", help="Skip public URL HEAD probes")
    args = parser.parse_args()
    # JSON syntax is a YAML 1.2 subset readable before PyYAML is installed.
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "stage1.log"), logging.StreamHandler()])
    report = {"time": datetime.now().astimezone().isoformat(), "python": sys.executable,
              "version": platform.python_version(), "platform": platform.platform(),
              "disk_free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 2),
              "packages": {name: package_version(name) for name in
                           ["numpy", "torch", "torchvision", "psutil", "PyYAML", "pandas",
                            "Pillow", "scipy", "shapely", "pycocotools", "detectron2", "matplotlib"]}}
    try:
        import psutil
        ram = psutil.virtual_memory()
        report["ram_gib"] = {"total": round(ram.total / 2**30, 2),
                             "available": round(ram.available / 2**30, 2)}
        actual = hashlib.sha256(Path(cfg["manuscript"]).read_bytes()).hexdigest()
        report["pdf_sha256"] = actual
        if actual != cfg["sha256"]:
            raise RuntimeError("Manuscript changed. Recheck equation numbers and definitions.")
        report["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
             "--format=csv"], text=True).strip().splitlines()
        if not args.offline:
            report["url_probes"] = {name: probe_url(url) for name, url in cfg["network_checks"].items()}
            for name, status in report["url_probes"].items():
                logging.info("HEAD %s %s", name, status)
        report["gpu_check"] = gpu_check(cfg["seeds"][0])
        logging.info("GPU operators passed. Dataset and detector readiness are separate checks.")
    except Exception as exc:
        report["failure"] = repr(exc)
        logging.exception("Preflight failed")
        raise
    finally:
        path = OUT / ("offline.json" if args.offline else "preflight.json")
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
