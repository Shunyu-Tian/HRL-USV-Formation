"""Portable paths; external native binaries are deliberately not distributed."""
import os
import sys
from pathlib import Path
REPO_ROOT=Path(__file__).resolve().parent
CLIENT_SRC=REPO_ROOT/'client/src'
SOURCE_ROOT=REPO_ROOT/'src'
ENGINE_PROJECT=REPO_ROOT/'engine'
SIMULATOR_ROOT=Path(os.environ.get('HOLOOCEAN_SIMULATOR_ROOT',str(REPO_ROOT/'simulator_package/simulator/Windows')))
SIMULATOR_EXE=SIMULATOR_ROOT/'Holodeck/Binaries/Win64/Holodeck.exe'
RUNTIME_MANIFEST=Path(os.environ.get('HOLOOCEAN_RUNTIME_MANIFEST',str(REPO_ROOT/'simulator_package/configs/packaged_runtime.json')))
RUN_ROOT=Path(os.environ.get('HOLOOCEAN_RUN_ROOT',str(REPO_ROOT/'runs/native')))
def activate():
    for p in (REPO_ROOT,CLIENT_SRC,SOURCE_ROOT,REPO_ROOT/'navigation'):
        if str(p) not in sys.path:sys.path.append(str(p))
def engine_command(map_name):
    if not SIMULATOR_EXE.is_file():raise FileNotFoundError(f'Provide external simulator: {SIMULATOR_EXE}')
    return [str(SIMULATOR_EXE),map_name]
