#!/bin/sh
# width-specialized C kernels loaded by eng2.py
set -e
F="-O3 -march=native -ffast-math -fopenmp-simd -shared -static-libgcc -fPIC"
for w in 8 16 32; do
  sed -e "s/int W=p->W/const int W=$w/g" eng2.c > tmp_$w.c
  gcc $F tmp_$w.c -o libeng2_$w.so -lm && rm tmp_$w.c
done
