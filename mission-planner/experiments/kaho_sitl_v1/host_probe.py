"""Record local runtime evidence without starting or changing a simulator."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from common import DEFAULT_RUN, save_json


def capture(argv, timeout=20):
    try:
        result = subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return dict(command=argv,error=str(exc))
    def decode(text):
        encoding = "utf-16-le" if b"\x00" in text else "utf-8"
        return text.decode(encoding,errors="replace").strip()
    return dict(command=argv,returncode=result.returncode,stdout=decode(result.stdout),stderr=decode(result.stderr))


def main(output, gpu_python):
    result = dict(observed_utc=datetime.now(timezone.utc).isoformat(),
                  platform=platform.platform(), cpu_architecture=platform.machine(),
                  logical_cpus=os.cpu_count(), python=sys.version, executable=sys.executable)
    result["executables"] = {name:shutil.which(name) for name in
                             ("python","uv","wsl","ffmpeg","gst-launch-1.0","gz","nvidia-smi")}
    result["probes"] = [
        capture(["wsl.exe","--list","--verbose"]),
        capture(["nvidia-smi","--query-gpu=name,memory.total,memory.used,driver_version","--format=csv,noheader"]),
        capture(["powershell.exe","-NoProfile","-Command",
                 "Get-Process -Name MissionPlanner,ArduRover,ArduCopter,gz,gzserver,ffmpeg -ErrorAction SilentlyContinue | Select-Object Name,Id,Path | ConvertTo-Json -Compress"]),
        capture([str(gpu_python),"-B","-c",
                 "import sys, torch, torchvision, numpy, PIL; print(sys.version); print(torch.__version__,torchvision.__version__,numpy.__version__,PIL.__version__); print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'unavailable')"],
                timeout=60),
    ]
    sockets = capture(["netstat","-ano"])
    if "stdout" in sockets:
        ports=(5760,5762,8554,5600,5601,5602,14550,14551)
        sockets["stdout"] = "\n".join(line.strip() for line in sockets["stdout"].splitlines()
                                     if any(":"+str(port)+" " in line for port in ports))
    result["probes"].append(sockets)
    output.parent.mkdir(parents=True,exist_ok=True)
    save_json(output,result)
    print(output,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--gpu-python",type=Path,default=Path(r"D:\Pytorch\venv\Scripts\python.exe"))
    args=parser.parse_args()
    main(args.run.resolve()/"environment.json",args.gpu_python)
