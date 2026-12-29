# Builds NGSolve for the Windows setup from its unmodified source, without the solvers of SuiteSparse (UMFPACK, CHOLMOD),
# parts of which are under the GNU GPL. Everything else is as in the package of the publisher (tests\build_pip.ps1 of
# NGSolve): Python 3.12, Visual C++, AVX2, linked against the published netgen-mesher and ngsolve-openblas.
#
#   powershell -ExecutionPolicy Bypass -File packaging\ngsolve\build.ps1 -Python <python 3.12> -Out <folder>
#
# Needs Git and Visual Studio 2022 (C++). .github\workflows\ngsolve.yml runs it on a computer of GitHub.
param([string]$Python = "python", [string]$Out = "ngsolve-wheel", [string]$Work = "ngsolve-src")
$ErrorActionPreference = "Stop"
$Version = "6.2.2608"  # the Netgen of the setup has the same version
$Commit = "37cb7f9049921c87deec9250fb444754d1e31ab7"
function Step([scriptblock]$Block) { & $Block; if ($LASTEXITCODE) { throw "Failed ($LASTEXITCODE): $Block" } }

New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
Step { git clone --depth 1 --branch "v$Version" https://github.com/NGSolve/ngsolve.git $Work }
if ((git -C $Work rev-parse HEAD) -ne $Commit) { throw "The tag v$Version is not the commit $Commit" }
Step { git -C $Work submodule update --init --depth 1 external_dependencies/netgen }

Step { & $Python -m pip install build delvewheel==1.13.4 "scikit-build-core>=0.10" pybind11-stubgen ninja cmake numpy }
Step { & $Python -m pip install netgen-occt==7.8.1 netgen-occt-devel==7.8.1 "netgen-mesher==$Version" ngsolve-openblas==0.3.33 }

$prefix = (& $Python -c "import sys; print(sys.base_prefix.replace(chr(92), '/'))")
$env:NETGEN_ARCH = "avx2"
$env:CMAKE_ARGS = "-DCMAKE_PREFIX_PATH=$prefix -DPython3_ROOT_DIR=$prefix"
Push-Location $Work
try {
    Step { & $Python -m build --wheel --no-isolation --outdir dist "-Ccmake.define.USE_UMFPACK=OFF" "-Ccmake.define.BUILD_UMFPACK=OFF" "-Ccmake.define.USE_CCACHE=OFF" . }
    $wheel = Get-ChildItem dist\*.whl
    Step { & $Python -m delvewheel repair --ignore-existing --namespace-pkg "netgen;netgen.libs;netgen.include" --exclude "nglib.dll" --exclude "ngcore.dll" --exclude "TK*.dll" --exclude "libopenblas*.dll" --exclude "openblas*.dll" -w $Out $wheel.FullName }
} finally { Pop-Location }
Get-ChildItem $Out
