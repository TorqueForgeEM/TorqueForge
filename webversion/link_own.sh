# TorqueForge's own 2D field solver (native/ of the program) as WebAssembly: web/tfcore.js, web/tfcore.wasm
#   bash link_own.sh [folder "native" of the program]
. ./env.sh; N=${1:-../native}; O=build_own; mkdir -p $O
F="-std=c++17 -fwasm-exceptions -fdeclspec -msimd128 -Wno-ignored-attributes -Wno-unknown-attributes"
pids=()
em++ $F -O2 -DTANGLE_AS_LIBRARY -c $N/tangle/tangle.cpp -o $O/tangle.o & pids+=($!)
em++ $F -O2 -c $N/tangle/float256.cpp -o $O/float256.o & pids+=($!)
em++ $F -O2 -c $N/mesh_api.cpp -o $O/mesh_api.o & pids+=($!)
em++ $F -O3 -ffast-math -fno-finite-math-only -c $N/solver.cpp -o $O/solver.o & pids+=($!)
for p in "${pids[@]}"; do wait $p || exit 1; done
em++ -O3 -fwasm-exceptions -msimd128 $O/*.o -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=2GB -sSTACK_SIZE=8MB -sFORCE_FILESYSTEM -sWASM_ASYNC_COMPILATION=0 \
  -sENVIRONMENT=worker,node -sINCOMING_MODULE_JS_API=instantiateWasm,print,printErr,wasmBinary \
  -sEXPORTED_FUNCTIONS=_tf_mesh,_tf_mesh_free,_tf_mesh_size,_tf_mesh_get,_tf_mesh_ages,_tf_create,_tf_free,_tf_solve,_tf_gap,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=FS,HEAPU8 -o web/tfcore.js && ls -la web/tfcore.*
