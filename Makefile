# Build undeafen3 for Linux x86-64 or macOS arm64.
#
#   make            build build/undeafen3
#   make test       run the smoke test (needs UNDEAFEN3_WEIGHTS or weights/undeafen3_fp32.bin)
#   make wasm       WebAssembly builds + static demo tree in wasm/dist/ (needs emsdk)
#   make wasm-test  WASM parity tests in Node.js (needs make, make wasm and weights)
#   make clean      remove build outputs
#
# Override WEIGHTS to point at an exported weight file elsewhere.

UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(origin CXX),default)
    CXX := clang++
  endif
  ARCH_FLAGS ?= -mcpu=native
  PLATFORM_FLAGS := -DUSE_ACCELERATE -DUSE_ACC_GEMV
  LDLIBS := -framework Accelerate
else
  ifeq ($(origin CXX),default)
    CXX := g++
  endif
  ARCH_FLAGS ?= -march=native
  PLATFORM_FLAGS :=
  LDLIBS := -lpthread
endif

CXXFLAGS ?= -O3 $(ARCH_FLAGS) -std=c++17 -fno-math-errno -fno-trapping-math -ffp-contract=fast
CPPFLAGS := -Isrc -Ithird_party/pocketfft $(PLATFORM_FLAGS)
BUILD_DIR := build
TARGET := $(BUILD_DIR)/undeafen3
WEIGHTS ?= weights/undeafen3_fp32.bin

.PHONY: all clean test wasm wasm-test

all: $(TARGET)

$(TARGET): src/undeafen3.cpp third_party/pocketfft/pocketfft_hdronly.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/undeafen3.cpp -o $@ $(LDLIBS)

test: $(TARGET)
	UNDEAFEN3_BIN="$(CURDIR)/$(TARGET)" UNDEAFEN3_WEIGHTS="$(WEIGHTS)" bash tests/smoke.sh

# WebAssembly (needs Emscripten's em++ on PATH, or EMSDK=/path/to/emsdk):
# single-threaded + pthreads builds and the static release tree in wasm/dist/.
wasm:
	bash wasm/build.sh dist

wasm-test:
	UNDEAFEN3_BIN="$(CURDIR)/$(TARGET)" UNDEAFEN3_WEIGHTS="$(WEIGHTS)" bash tests/wasm.sh

clean:
	rm -rf $(BUILD_DIR) wasm/dist
