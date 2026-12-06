#!/bin/sh
# Build libecpw.so against vendored PipeWire 1.0.2 headers + the system libpipewire-0.3.so.0
set -e
cd "$(dirname "$0")"
INC=../third_party/pw-include
gcc -O2 -Wall -Wextra -fPIC -shared -std=gnu11 -D_REENTRANT -I"$INC" -I"$INC/spa/.." ecpw.c \
    -o libecpw.so /usr/lib/x86_64-linux-gnu/libpipewire-0.3.so.0 -lpthread
echo built libecpw.so
