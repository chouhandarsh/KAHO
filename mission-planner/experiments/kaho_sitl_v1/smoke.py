"""One command for arithmetic tests, a frozen donor matrix and the GPU restore check."""
import argparse
from pathlib import Path
import subprocess

from common import DEFAULT_RUN, HERE
from freeze import freeze


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-python",type=Path,default=Path(r"D:\Pytorch\venv\Scripts\python.exe"))
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN.parent/"reproduced_smoke")
    args=parser.parse_args()
    path=args.run.resolve()
    freeze(path)
    commands = [
        ["-m","unittest","discover","-s",str(HERE),"-p","test_*.py","-v"],
        [str(HERE/"h1.py"),"--run",str(path),"--scope","smoke"],
        [str(HERE/"detector_smoke.py"),"--run",str(path)],
        [str(HERE/"analyze.py"),"--run",str(path),"--scope","smoke"],
    ]
    for command in commands:
        subprocess.run([str(args.gpu_python),"-B","-u",*command],check=True)
