#!/bin/sh
mkdir -p sv
set -e
F="-O3 -march=native -ffast-math -fopenmp-simd -shared -static-libgcc -fPIC"
gcc $F eng.c -o libeng.so -lm
for w in 8 16 32 700; do
  m=40; [ $w = 700 ] && m=704
  sed -e "s/int W=p->W/const int W=$w/g" -e "s/#define MW 40/#define MW $m/" eng2.c > tmp_$w.c
  gcc $F tmp_$w.c -o libeng2_$w.so -lm && rm tmp_$w.c
done
