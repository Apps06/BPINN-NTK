# optimized width-specialized kernels for eng2.py, and the generic kernel for eng.py (used by expo.py)
F="-O3 -march=native -ffast-math -fopenmp-simd -shared -static-libgcc -fPIC"
for w in 16 32 64 128; do
 m=$((w > 40 ? w : 40))
 sed -e "s/int W=p->W/const int W=$w/g" -e "s/#define MW 40/#define MW $m/" eng2.c > tmp$w.c
 gcc $F tmp$w.c -o libeng2_$w.so -lm && rm tmp$w.c
done
gcc $F eng.c -o libeng.so -lm
