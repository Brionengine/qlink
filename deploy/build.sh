#!/bin/sh
# Builds the node program from ./node and NVIDIA's CUDA-Q Realtime sources. Usage: build.sh gpu|cpu REALTIME_DIR CUDA_INCLUDE_DIR
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); rt=$(cd "$2" && pwd); inc="-I$rt/include -I$3 -I$here/node"; out=$here/out; mkdir -p "$out"; cd "$out"
case $(uname -m) in x86_64) cpu=-march=x86-64-v3;; *) cpu=-mcpu=native;; esac
g++ -O3 -std=c++20 $cpu -Wno-psabi $inc -c "$here/node/node.cpp" "$rt/lib/daemon/dispatcher/host_dispatcher.cpp"
if [ "$1" = gpu ]; then
  nvcc -O3 -std=c++17 -I"$here/node" -c "$here/node/gpu.cu" -o back.o
  nvcc node.o host_dispatcher.o back.o -o qlink-node
else
  g++ -O3 -ffast-math -std=c++20 $cpu -Wno-psabi -I"$here/node" -c "$here/node/cpu.cpp" -o back.o
  g++ -ffast-math -static node.o host_dispatcher.o back.o -o qlink-node -Wl,--whole-archive -lpthread -Wl,--no-whole-archive
fi
ls -l qlink-node
