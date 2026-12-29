W=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export EMSDK=$W/tools/emsdk EM_CONFIG=$(cygpath -m $W)/tools/emsdk/.emscripten
export EMSDK_PYTHON=$(cygpath -m $W/tools/emsdk/python/*/python.exe)
export PATH=$W/tools/emsdk/upstream/emscripten:$W/tools/emsdk/upstream/bin:$(ls -d $W/tools/emsdk/node/*/ | head -1):$W/tools/venv/Scripts:$PATH
