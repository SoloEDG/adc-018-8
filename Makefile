UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB := build/libmass.dylib
SANITIZE_ENV := ASAN_OPTIONS=detect_leaks=0 DYLD_INSERT_LIBRARIES=$(shell xcrun --find clang 2>/dev/null | xargs dirname 2>/dev/null)/../lib/clang/*/lib/darwin/libclang_rt.asan_osx_dynamic.dylib
else
LIB := build/libmass.so
SANITIZE_ENV := ASAN_OPTIONS=detect_leaks=0 LD_PRELOAD=$(shell c++ -print-file-name=libasan.so)
endif
CXX = c++
CXXFLAGS = -O3 -std=c++20 -Wall -Wextra -Werror -fPIC
all: $(LIB)
$(LIB): native.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared $< -o $@
check: all
	python3 -m unittest discover -s tests -v
bench: all
	python3 benchmark.py
sanitize:
	mkdir -p build
	$(CXX) -O1 -g -std=c++20 -fsanitize=address,undefined -fPIC -shared native.cpp -o build/libmass-sanitize.so
	$(SANITIZE_ENV) MASSLAB_LIB=build/libmass-sanitize.so python3 -m unittest discover -s tests -v
