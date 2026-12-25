// The one hot loop of the browser engine, in C compiled to WebAssembly with
// 128-bit SIMD: out[r] = scale[r] * sum_c q[r][c] * x[c], with q in int8.
// Build: clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry -Wl,--export-dynamic -o kernel.wasm kernel.c
// (tools/build_wasm.sh). engine.js falls back to plain JavaScript without it.
#include <wasm_simd128.h>

extern unsigned char __heap_base;
static unsigned long next = 0;

// Bump allocator: everything is allocated once, when the model loads.
__attribute__((export_name("alloc"))) void *alloc(unsigned long n) {
  if (!next) next = (unsigned long)&__heap_base;
  next = (next + 15) & ~15ul;
  unsigned long p = next;
  next += n;
  unsigned long need = (next + 65535) / 65536, have = __builtin_wasm_memory_size(0);
  if (need > have && __builtin_wasm_memory_grow(0, need - have) == (unsigned long)-1) return 0;
  return (void *)p;
}

__attribute__((export_name("matvec")))
void matvec(const signed char *q, const float *scale, const float *x, float *out, int rows, int cols) {
  for (int r = 0; r < rows; r++) {
    const signed char *row = q + (long)r * cols;
    v128_t a0 = wasm_f32x4_splat(0), a1 = a0, a2 = a0, a3 = a0;
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
      v128_t b = wasm_v128_load(row + c);                 // 16 x int8
      v128_t lo = wasm_i16x8_extend_low_i8x16(b), hi = wasm_i16x8_extend_high_i8x16(b);
      v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(lo));
      v128_t f1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(lo));
      v128_t f2 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(hi));
      v128_t f3 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(hi));
      a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(f0, wasm_v128_load(x + c)));
      a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(f1, wasm_v128_load(x + c + 4)));
      a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(f2, wasm_v128_load(x + c + 8)));
      a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(f3, wasm_v128_load(x + c + 12)));
    }
    v128_t s = wasm_f32x4_add(wasm_f32x4_add(a0, a1), wasm_f32x4_add(a2, a3));
    float acc = wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) +
                wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3);
    for (; c < cols; c++) acc += row[c] * x[c];
    out[r] = acc * scale[r];
  }
}
