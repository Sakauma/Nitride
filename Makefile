CC = gcc
CXX ?= g++
CXX_STD ?= -std=c++20
PYTHON ?= python3
UNAME_M := $(shell uname -m 2>/dev/null || echo unknown)
TEGRA_ORIN := $(shell if [ -f /proc/device-tree/compatible ] && tr '\0' '\n' </proc/device-tree/compatible 2>/dev/null | grep -qi tegra234; then echo 1; else echo 0; fi)
ARCH_CFLAGS :=
ifeq ($(UNAME_M),aarch64)
ifeq ($(TEGRA_ORIN),1)
ARCH_CFLAGS += -mcpu=cortex-a78ae
endif
endif
CFLAGS ?= -O3 -fno-math-errno -fPIC -Wall -Wextra -fopenmp $(ARCH_CFLAGS)
CXXFLAGS ?= $(CXX_STD) -O3 -Wall -Wextra $(ARCH_CFLAGS)
LDFLAGS = -shared -lm -ldl
SANITIZER_CFLAGS ?= -O1 -g -fPIC -Wall -Wextra -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer
SANITIZER_CXXFLAGS ?= $(CXX_STD) -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer $(ARCH_CFLAGS)
SANITIZER_LDFLAGS ?= -shared -lm -ldl -fsanitize=address,undefined
CUDA_SMOKE_OPS ?= add matmul conv2d softmax quantize_linear dequantize_linear
CUDA_SMOKE_ARGS = $(foreach op,$(CUDA_SMOKE_OPS),--op $(op))
CIBW_BUILD ?= cp312-manylinux_x86_64
CIBW_BUILD_FULL ?= cp310-manylinux_x86_64 cp311-manylinux_x86_64 cp312-manylinux_x86_64
CIBW_ARCHS_LINUX ?= x86_64
PERF_BASELINE ?= docs/performance_fixed_runner_baseline.json
PERF_MAX_REGRESSION ?= 0.10
PERF_REPEAT ?= 20
PERF_RUNNER_ID ?= fixed-linux-x64-perf
PERF_WARMUP ?= 5

TARGET = tensor_ops.so
SANITIZER_TARGET = tensor_ops_asan.so
CUDA_RUNTIME_TARGET = tensor_ops_cuda.so
STANDALONE_RUNNER = otplan_runner
CHAT_RUNNER = otplan_chat
SERVE_RUNNER = otplan_serve
ORINFLOW_CLI = orinflow_cli
ORINFLOW_CLI_ASAN = orinflow_cli_asan
SDK_PREFIX ?= $(CURDIR)/dist_sdk
SRC_DIR = tensor_ops
SRCS = $(wildcard $(SRC_DIR)/*.c)
HEADERS = $(wildcard $(SRC_DIR)/*.h) $(wildcard $(SRC_DIR)/internal/*.h)
CPP_HEADERS = $(wildcard include/orinflow/*.h) $(wildcard include/orinflow/*.hpp) $(wildcard c_runtime/*.h) $(wildcard c_runtime/*.hpp)

all: $(TARGET)

.PHONY: all clean check test cuda-runtime standalone-runner chat-runner serve-runner orinflow-cli install-sdk jetpack6-sdk orin-profile-verify audit abi-check benchmark benchmark-baseline-check benchmark-fixed-runner-check benchmark-smoke benchmark-smoke-report manylinux-wheelhouse-check manylinux-wheelhouse-check-full manylinux-wheels manylinux-wheels-full model-smoke onnx-semantic-matrix onnx-semantic-matrix-refresh package-smoke release-artifacts release-dashboard release-preflight release-trend-history release-trend-history-refresh sanitize sanitize-cpp release-check verify verify-cpu verify-cuda-smoke verify-cuda-full

$(TARGET): $(SRCS) $(HEADERS)
	@echo "Compiling C extension..."
	@set -e; \
	tc_flag=""; \
	if [ "$(UNAME_M)" = "x86_64" ]; then \
		probe_dir="$$(mktemp -d)"; \
		trap 'rm -rf "$$probe_dir"' EXIT; \
		printf '%s\n' \
			'#include <omp.h>' \
			'int main(void) { return omp_get_max_threads() > 0 ? 0 : 1; }' > "$$probe_dir/deps.c"; \
		if ! $(CC) $(CFLAGS) -c "$$probe_dir/deps.c" -o "$$probe_dir/deps.o" >/dev/null 2>"$$probe_dir/deps.err"; then \
			dep_err="$$(grep -m1 -E 'fatal error:|error:' "$$probe_dir/deps.err" 2>/dev/null || head -n 1 "$$probe_dir/deps.err" 2>/dev/null || true)"; \
			echo "ERROR: compiler $(CC) cannot build required C backend dependencies (<omp.h>): $${dep_err:-compile failed}" >&2; \
			rm -rf "$$probe_dir"; \
			trap - EXIT; \
			exit 2; \
		fi; \
		printf '%s\n' \
			'#include <stddef.h>' \
			'#include <omp.h>' \
			'#if !defined(__GNUC__) || defined(__clang__) || !defined(__x86_64__) || defined(__SANITIZE_ADDRESS__)' \
			'#error "target_clones x86_64 GCC multiversioning not applicable"' \
			'#endif' \
			'__attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))' \
			'static float orinflow_tc_probe_sum(const float* a, size_t n) {' \
			'    float s = 0.0f;' \
			'    for (size_t i = 0; i < n; ++i) { s += a[i]; }' \
			'    return s;' \
			'}' \
			'float orinflow_tc_probe_entry(const float* a, size_t n);' \
			'float orinflow_tc_probe_entry(const float* a, size_t n) {' \
			'    if (omp_get_max_threads() < 1) return -1.0f;' \
			'    return orinflow_tc_probe_sum(a, n);' \
			'}' > "$$probe_dir/probe.c"; \
		if $(CC) $(CFLAGS) -o "$$probe_dir/probe.so" "$$probe_dir/probe.c" $(LDFLAGS) >/dev/null 2>"$$probe_dir/probe.err"; then \
			probe_ok=1; \
			cc_mach="$$($(CC) -dumpmachine 2>/dev/null || true)"; \
			is_cross=0; \
			case " $(CFLAGS) $(LDFLAGS) " in *"--sysroot"*) is_cross=1 ;; esac; \
			if [ -n "$${CROSS_COMPILE:-}" ]; then is_cross=1; fi; \
			if [ -n "$$cc_mach" ]; then \
				case "$$cc_mach" in x86_64*linux*) ;; *) is_cross=1 ;; esac; \
			fi; \
			if [ "$$is_cross" -eq 0 ]; then \
				printf '%s\n' \
					'#include <dlfcn.h>' \
					'#include <math.h>' \
					'#include <stddef.h>' \
					'#include <string.h>' \
					'typedef float (*entry_fn)(const float*, size_t);' \
					'int main(int argc, char** argv) {' \
					'    if (argc < 2) return 2;' \
					'    void* h = dlopen(argv[1], RTLD_NOW);' \
					'    if (!h) return 3;' \
					'    void* sym = dlsym(h, "orinflow_tc_probe_entry");' \
					'    if (!sym) { dlclose(h); return 4; }' \
					'    entry_fn fn = NULL;' \
					'    memcpy(&fn, &sym, sizeof(fn));' \
					'    const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};' \
					'    float r = fn(a, 4);' \
					'    dlclose(h);' \
					'    return (fabsf(r - 10.0f) <= 1e-5f) ? 0 : 5;' \
					'}' > "$$probe_dir/probe_run.c"; \
				if ! $(CC) -O0 "$$probe_dir/probe_run.c" -o "$$probe_dir/probe_run" -ldl -lm >/dev/null 2>>"$$probe_dir/probe.err" || \
				   ! "$$probe_dir/probe_run" "$$probe_dir/probe.so" >/dev/null 2>>"$$probe_dir/probe.err"; then \
					probe_ok=0; \
				fi; \
			fi; \
			if [ "$$probe_ok" -eq 1 ]; then \
				tc_flag="-DTENSOR_OPS_ENABLE_TARGET_CLONES=1"; \
				echo "INFO: target_clones(x86-64-v4/v3) probe passed for $(CC); enabling multiversioning ($$tc_flag)."; \
			else \
				echo "INFO: target_clones(x86-64-v4/v3) runtime load/call probe failed for $(CC); falling back to generic optimized build (CFLAGS: $(CFLAGS))."; \
			fi; \
		else \
			first_err="$$(grep -m1 -E 'error:' "$$probe_dir/probe.err" 2>/dev/null || head -n 1 "$$probe_dir/probe.err" 2>/dev/null || true)"; \
			echo "INFO: target_clones(x86-64-v4/v3) probe unsupported for $(CC) ($${first_err:-compile/link failed}); falling back to generic optimized build (CFLAGS: $(CFLAGS))."; \
		fi; \
		rm -rf "$$probe_dir"; \
		trap - EXIT; \
	fi; \
	if [ -n "$$tc_flag" ]; then \
		echo "$(CC) $(CFLAGS) $$tc_flag -o $@ $(SRCS) $(LDFLAGS)"; \
		$(CC) $(CFLAGS) $$tc_flag -o $@ $(SRCS) $(LDFLAGS); \
	else \
		echo "$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDFLAGS)"; \
		$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDFLAGS); \
	fi
	rm -f nn/$(TARGET)
	@echo "Build successful: $(TARGET)"

clean:
	rm -f $(TARGET) $(SANITIZER_TARGET) $(CUDA_RUNTIME_TARGET) $(STANDALONE_RUNNER) $(CHAT_RUNNER) $(SERVE_RUNNER) $(ORINFLOW_CLI) $(ORINFLOW_CLI_ASAN) nn/$(TARGET) nn/$(CUDA_RUNTIME_TARGET)
	@echo "Cleaned up."

check: all
	$(PYTHON) -m py_compile \
		orinflow/__init__.py orinflow/benchmark.py orinflow/vision_benchmark.py orinflow/orin_profiler.py orinflow/cli.py nn/__init__.py nn/hadamard_lora.py nn/optimizer.py nn/c_graph_executor.py nn/arch_ops.py nn/otplan.py nn/llm_ops.py nn/llm_tools.py nn/vlm_ops.py nn/vlm_quant_tools.py nn/hf_converter.py nn/gguf_converter.py nn/paged_scheduler.py nn/vlm_pipeline.py nn/qwen_vl_tower.py nn/dinov3_sam2.py nn/qwen_hybrid_mtp.py nn/qwen_vl_hybrid_mtp.py nn/vision_quant_tc.py nn/json_grammar.py tools/llm_toolkit.py nn/custom_ops.py nn/trt_backend.py nn/trt_calibrator.py nn/trt_plugin_template.py nn/cuda_backend.py nn/Operators.py nn/ONNXImport.py nn/ModelInitParas.py nn/GraphVisualization.py \
		tools/__init__.py tools/cli.py tools/health_check.py tools/verify_all.py tools/audit_ops.py tools/audit_operator_data.py \
		tools/commands/__init__.py tools/commands/create_model.py tools/commands/create_graph_ops_model.py \
	tools/commands/graph_logic.py tools/commands/verify_graph.py tools/commands/numerical_correctness.py \
	tools/abi_manifest.py tools/benchmark_runtime.py tools/gdn_wy_prefill_bench.py tools/nsa_sparse_attn_bench.py tools/nsa_int4_paged_bench.py tools/vision_quant_tc_bench.py tools/orin_multimodal_profile.py tools/model_suite.py tools/onnx_semantic_matrix.py tools/package_smoke.py tools/release_artifacts.py tools/release_check.py tools/release_dashboard.py tools/release_preflight.py tools/release_trend_history.py tools/run_sanitized_tests.py tools/wheelhouse_smoke.py \
	tools/numerical/__init__.py tools/numerical/cli.py tools/numerical/compare.py tools/numerical/cuda.py \
	tools/numerical/data.py tools/numerical/dtype.py tools/numerical/runner.py tools/numerical/runner_config.py \
	tools/numerical/runner_cuda_inputs.py tools/numerical/runner_cuda_params.py tools/numerical/runner_inputs.py \
	tools/numerical/runner_nps.py tools/numerical/runner_params.py tools/numerical/runner_special_outputs.py
	@echo "Static Python compile check passed."

test:
	$(PYTHON) -m pytest -q

audit:
	$(PYTHON) tools/audit_ops.py --output docs/reports/operator_coverage.md

abi-check:
	$(PYTHON) tools/abi_manifest.py --check

benchmark: all
	$(PYTHON) tools/benchmark_runtime.py

benchmark-baseline-check: all
	$(PYTHON) tools/benchmark_runtime.py --warmup 1 --repeat 3 --baseline docs/performance_baseline.json --max-regression 0 --json result/benchmark_baseline_check.json

benchmark-fixed-runner-check: all
	PERF_RUNNER_ID="$(PERF_RUNNER_ID)" $(PYTHON) tools/benchmark_runtime.py --warmup $(PERF_WARMUP) --repeat $(PERF_REPEAT) --baseline $(PERF_BASELINE) --baseline-kind fixed_runner --require-runner-id "$(PERF_RUNNER_ID)" --require-baseline-kind fixed_runner --max-regression $(PERF_MAX_REGRESSION) --json result/benchmark_fixed_runner_check.json

benchmark-smoke: all
	$(PYTHON) tools/benchmark_runtime.py --smoke --warmup 1 --repeat 3

benchmark-smoke-report: all
	$(PYTHON) tools/benchmark_runtime.py --smoke --warmup 1 --repeat 3 --json result/benchmark_smoke.json

manylinux-wheels:
	CIBW_BUILD="$(CIBW_BUILD)" CIBW_ARCHS_LINUX="$(CIBW_ARCHS_LINUX)" $(PYTHON) -m cibuildwheel --platform linux --output-dir wheelhouse

manylinux-wheelhouse-check:
	$(PYTHON) tools/wheelhouse_smoke.py wheelhouse --require-platform manylinux

manylinux-wheels-full:
	CIBW_BUILD="$(CIBW_BUILD_FULL)" CIBW_ARCHS_LINUX="$(CIBW_ARCHS_LINUX)" $(PYTHON) -m cibuildwheel --platform linux --output-dir wheelhouse

manylinux-wheelhouse-check-full:
	$(PYTHON) tools/wheelhouse_smoke.py wheelhouse --require-platform manylinux --require-python-tag cp310 --require-python-tag cp311 --require-python-tag cp312

model-smoke: all
	$(PYTHON) tools/model_suite.py

onnx-semantic-matrix:
	$(PYTHON) tools/onnx_semantic_matrix.py --check --json docs/onnx_semantic_matrix.json --markdown docs/onnx_semantic_matrix.md

onnx-semantic-matrix-refresh:
	$(PYTHON) tools/onnx_semantic_matrix.py --write --json docs/onnx_semantic_matrix.json --markdown docs/onnx_semantic_matrix.md

package-smoke:
	$(PYTHON) tools/package_smoke.py

release-artifacts:
	$(PYTHON) tools/release_artifacts.py --keep-artifacts

release-dashboard:
	$(PYTHON) tools/release_dashboard.py

release-preflight:
	$(PYTHON) tools/release_preflight.py

release-trend-history:
	$(PYTHON) tools/release_trend_history.py

release-trend-history-refresh:
	$(PYTHON) tools/release_trend_history.py --refresh --write

$(SANITIZER_TARGET): $(SRCS) $(HEADERS)
	@echo "Compiling sanitized C backend..."
	$(CC) $(SANITIZER_CFLAGS) -o $@ $(SRCS) $(SANITIZER_LDFLAGS)
	@echo "Sanitized build successful: $(SANITIZER_TARGET)"

$(ORINFLOW_CLI_ASAN): c_runtime/orinflow_cli.cpp c_runtime/otplan_chat_cli.cpp c_runtime/otplan_serve_cli.cpp $(CPP_HEADERS)
	@echo "Compiling sanitized C++20 OrinFlow CLI & server..."
	$(CXX) $(SANITIZER_CXXFLAGS) -Iinclude -Ic_runtime c_runtime/orinflow_cli.cpp -o $@ -ldl -lpthread -lm -fsanitize=address,undefined
	@echo "Sanitized C++20 CLI build successful: $(ORINFLOW_CLI_ASAN)"

sanitize-cpp: $(SANITIZER_TARGET) $(ORINFLOW_CLI_ASAN)
	./$(ORINFLOW_CLI_ASAN) version --backend ./$(SANITIZER_TARGET) --json

sanitize: $(SANITIZER_TARGET) $(ORINFLOW_CLI_ASAN)
	./$(ORINFLOW_CLI_ASAN) version --backend ./$(SANITIZER_TARGET) --json
	$(PYTHON) tools/run_sanitized_tests.py

release-check: all abi-check
	$(PYTHON) tools/release_check.py

verify:
	$(PYTHON) tools/verify_all.py

verify-cpu:
	$(PYTHON) tools/verify_all.py --skip-cuda

verify-cuda-smoke:
	$(PYTHON) tools/verify_all.py --iterations 3 --keep-artifacts $(CUDA_SMOKE_ARGS)

verify-cuda-full:
	$(PYTHON) tools/verify_all.py --iterations 3 --keep-artifacts

cuda-runtime:
	bash "$(CURDIR)/tools/commands/build_cuda_runtime.sh" --output "$(CURDIR)/$(CUDA_RUNTIME_TARGET)"

standalone-runner: all
	bash "$(CURDIR)/tools/commands/build_standalone_runner.sh" --output "$(CURDIR)/$(STANDALONE_RUNNER)"

chat-runner: all
	bash --norc "$(CURDIR)/tools/commands/build_chat_runner.sh" --output "$(CURDIR)/$(CHAT_RUNNER)"

serve-runner: all
	bash --norc "$(CURDIR)/tools/commands/build_serve_runner.sh" --output "$(CURDIR)/$(SERVE_RUNNER)"

orinflow-cli: all
	CXX="$(CXX)" CXX_STD="$(CXX_STD)" bash --norc "$(CURDIR)/tools/commands/build_orinflow_cli.sh" --output "$(CURDIR)/$(ORINFLOW_CLI)"

install-sdk: all
	CXX="$(CXX)" CXX_STD="$(CXX_STD)" bash --norc "$(CURDIR)/tools/commands/install_orinflow_sdk.sh" "$(SDK_PREFIX)"

jetpack6-sdk:
	bash --norc "$(CURDIR)/tools/commands/build_jetpack6_orin.sh" --prefix "$(SDK_PREFIX)"

orin-profile-verify: all
	$(PYTHON) "$(CURDIR)/tools/orin_multimodal_profile.py" --require-pass
