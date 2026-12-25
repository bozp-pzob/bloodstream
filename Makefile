# Prefer a workspace-local toolchain when available.
ifneq ($(wildcard .deps/blood),)
export PATH := $(CURDIR)/.deps:$(CURDIR)/.deps/usr/bin:$(PATH)
export LD_LIBRARY_PATH := $(CURDIR)/.deps/lib$(if $(LD_LIBRARY_PATH),:$(LD_LIBRARY_PATH))
endif

.PHONY: build clean test rtsp bench multi latency cuda reconnect soak rtspsink onnx
build:
	blood build --release -o bloodstream

clean:
	rm -f bloodstream veins

test: build
	blood lint
	blood test --release
	python3 tests/pipeline.py file

rtsp: build
	python3 tests/pipeline.py rtsp

bench: build
	python3 tests/pipeline.py bench

multi: export GST_PLUGIN_PATH := $(CURDIR)/.deps/lib/gstreamer-1.0$(if $(GST_PLUGIN_PATH),:$(GST_PLUGIN_PATH))
multi: export GI_TYPELIB_PATH := $(CURDIR)/.deps/lib/girepository-1.0$(if $(GI_TYPELIB_PATH),:$(GI_TYPELIB_PATH))
multi: build
	python3 tests/pipeline.py multi

latency: build
	@test -x "$(BASELINE)" || { echo "Use make latency BASELINE=/path/to/previous-bloodstream"; exit 1; }
	python3 tests/pipeline.py latency

cuda reconnect soak rtspsink onnx: build
	python3 tests/pipeline.py $@
