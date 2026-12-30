# Phase 2 - CPU expert placement

The fork can now calculate and test where experts should live. Only the CPU tests call this code.
Inference, the GGUF loader, GPU memory allocation and CUDA kernels are unchanged.

## What a plan does

1. Read tensor metadata to determine the size of each expert's up, gate and down weights. Group compatible layers by size.
2. Use recent activation counts to score experts. With no history, divide the available slots across layers.
3. Select experts within a byte budget. Exclusive placement gives each resident expert one home in VRAM or RAM. Inclusive placement also keeps a RAM copy of VRAM weights.
4. Produce an ordered list of moves and check that the resulting slot assignments are valid. Tests replay these moves with synthetic payloads on the CPU. They do not transfer GPU weights.

For example, given two 32 MiB experts used once and three times, a single available slot should hold the second expert and cover 75% of the weighted bytes. This example is a regression test in [test-expert-plan.cpp](../tests/test-expert-plan.cpp).

## Source and review record

Started from [llama.cpp 533fce6b4d](https://github.com/ggml-org/llama.cpp/commit/533fce6b4d613fcd1dc9ed64510d41608aee9cb7).
Imported selected files from [saturnsky/ranma.cpp 18734d11ba](https://github.com/saturnsky/ranma.cpp/tree/18734d11bada13089da926fc4d6bf652cd0f1020) under the same [MIT license](../LICENSE).
The two repositories' license texts match. No RANMA checkout is required to build.

Two Sol 6.2 agents handled the header import and CPU tests separately. The integration review compared the imports with the pinned source, checked the current model loader, registered the targets in [CMake](../tests/CMakeLists.txt) and added two regression cases.

| Files | Local changes and verification |
| --- | --- |
| [expert-geometry.h](../ggml/src/ggml-cuda/expert-geometry.h), [expert-location.h](../ggml/src/ggml-cuda/expert-location.h), [expert-storage.h](../ggml/src/ggml-cuda/expert-storage.h), [expert-redraw.h](../ggml/src/ggml-cuda/expert-redraw.h) | Byte-identical to RANMA. The planner test needs redraw for shrinking a VRAM arena. |
| [expert-plan.h](../ggml/src/ggml-cuda/expert-plan.h) | Scores sum to roughly 10^12. Multiplying them by bytes in a 64-bit integer wrapped in the 32 MiB test. The test first failed on hit rate, then on RAM selection. Both now use double precision before multiplication. Very close weighted scores can round to a tie. Actual allocation sizes and budgets remain integers. |
| [expert-score.h](../ggml/src/ggml-cuda/expert-score.h) | Finish the CRC complement in 32 bits before widening to remove MSVC warning C4319. CRC vectors pass. |
| [Geometry](../tests/test-expert-geometry.cpp) | Upstream lacks EXL3_M3. Q5_K stands in for the synthetic rotation-row fixture. This does not test EXL3 support. A new case verifies rejection of a fused gate/up bank. |
| [Plan](../tests/test-expert-plan.cpp) | Added the large-score case for fresh and fixed VRAM capacities and RAM selection. Includes 200 randomized comparisons to an independent reference. |
| [Score](../tests/test-expert-score.cpp) and [exclusive](../tests/test-expert-exclusive.cpp) | Unchanged. Six scenarios replay 40 placement transitions each, including rejection of corrupted assignments. |
| [Storage](../tests/test-expert-storage.cpp) | New CPU test for alignment, class merging, resident and staging offsets, byte totals and ring budgets. |

## Reproduce on Windows

Run in a Visual Studio 2022 developer PowerShell with CMake and CTest available. The targets link only to the bundled ggml-base library. No GPU or model download is required.

```powershell
cmake -S . -B build-phase2 -G 'Visual Studio 17 2022' -A x64 -DGGML_CUDA=OFF -DGGML_HIP=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_MTMD=OFF
$targets = 'test-expert-geometry test-expert-plan test-expert-score test-expert-exclusive test-expert-storage'.Split(' ')
foreach ($config in 'Release', 'Debug') {
    cmake --build build-phase2 --config $config --target @targets --parallel 6
    if ($LASTEXITCODE) { throw 'Build failed' }
    ctest --test-dir build-phase2 -C $config -R '^test-expert-' --no-tests=error --output-on-failure
    if ($LASTEXITCODE) { throw 'Tests failed' }
}
```

Verified on Windows x64 with MSVC 19.44. All five tests passed in Release and Debug. Only these five targets and their dependencies were built. No throughput or memory savings have been measured.

## Before CUDA integration

Inspect the intended GGUF's tensor names. [Qwen4Exp](../src/models/qwen4exp.cpp) uses [create_tensor_gate_up_exps](../src/llama-model.cpp), which accepts fused or separate projections. This planner requires separate up, gate and down tensors. A fused model needs a compatible layout or a clear rejection before allocation. The actual model file has not been inspected.

Keep an unmodified inference baseline for comparison. The next implementation step is to replay a validated exclusive plan against bounded host and device arenas and verify the payloads before connecting inference.
