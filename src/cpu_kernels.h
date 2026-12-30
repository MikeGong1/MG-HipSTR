#ifndef HIPSTR_CPU_KERNELS_H
#define HIPSTR_CPU_KERNELS_H

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "SeqAlignment/AlignmentModel.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HIPSTR_X86
#endif

namespace hipcpu {
enum Tier { SCALAR, AVX2, AVX512 };

inline Tier select_tier() {
  const char* env = std::getenv("HIPSTR_CPU_ISA");
  const bool automatic = !env || !std::strcmp(env, "auto");
#ifdef HIPSTR_X86
  if ((automatic || !std::strcmp(env,"avx512")) && __builtin_cpu_supports("avx512f") &&
      __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
      __builtin_cpu_supports("avx2")) return AVX512;
  if ((automatic || !std::strcmp(env, "avx2")) && __builtin_cpu_supports("avx2")) return AVX2;
#endif
  if (automatic || !std::strcmp(env,"scalar")) return SCALAR;
  throw std::runtime_error("Unsupported HIPSTR_CPU_ISA");
}

inline Tier tier() {
  static const Tier value = select_tier();
  return value;
}

inline const char* name() {
  return tier() == AVX512 ? "avx512" : (tier() == AVX2 ? "avx2" : "scalar");
}

// A row starts at offset zero, already initialized by HapAligner.
// Insertion depends on its left neighbour. Keep that chain strictly scalar.
// Match and deletion then have no dependencies within the row.
struct Row {
  int n, hp;
  char base;
  const char* seq;
  const double *correct, *wrong;
  double *match, *ins, *del;

  void scalar(int j) const {
    for (; j < n; ++j) {
      int prev = j - n;
      double via_ins = ins[j-1] + LOG_MATCH_TO_INS[hp];
      double via_mat = match[prev-1] + LOG_MATCH_TO_MATCH[hp];
      double via_del = del[prev-1] + LOG_MATCH_TO_DEL[hp];
      double emit = seq[j] == base ? correct[j] : wrong[j];
      match[j] = emit + std::max(via_ins, std::max(via_mat, via_del));
      ins[j] = correct[j] + std::max(match[prev-1] + LOG_INS_TO_MATCH, ins[j-1] + LOG_INS_TO_INS);
      del[j] = std::max(match[prev] + LOG_DEL_TO_MATCH, del[prev] + LOG_DEL_TO_DEL);
    }
  }
};

#ifdef HIPSTR_X86
__attribute__((target("avx2")))
inline __m256d emit4(const char* s, char base, const double* good, const double* bad) {
  int raw;
  std::memcpy(&raw, s, 4);
  auto eq = _mm_cmpeq_epi8(_mm_cvtsi32_si128(raw), _mm_set1_epi8(base));
  auto mask = _mm256_castsi256_pd(_mm256_cvtepi8_epi64(eq));
  return _mm256_blendv_pd(_mm256_loadu_pd(bad), _mm256_loadu_pd(good), mask);
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline __m512d emit8(const char* s, char base, const double* good, const double* bad) {
  auto raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s));
  __mmask8 eq = _mm_cmpeq_epi8_mask(raw, _mm_set1_epi8(base));
  return _mm512_mask_blend_pd(eq, _mm512_loadu_pd(bad), _mm512_loadu_pd(good));
}

// MAXPD selects its second operand on ties, while std::max keeps its first.
__attribute__((target("avx2")))
inline void row4(const Row& r) {
  const auto mi = _mm256_set1_pd(LOG_MATCH_TO_INS[r.hp]);
  const auto mm = _mm256_set1_pd(LOG_MATCH_TO_MATCH[r.hp]);
  const auto md = _mm256_set1_pd(LOG_MATCH_TO_DEL[r.hp]);
  const auto dm = _mm256_set1_pd(LOG_DEL_TO_MATCH), dd = _mm256_set1_pd(LOG_DEL_TO_DEL);
  int j = 1;
  for (; j <= r.n-4; j+=4) {
    int prev = j - r.n;
    const auto a = _mm256_add_pd(_mm256_loadu_pd(r.ins+j-1), mi);
    const auto b = _mm256_add_pd(_mm256_loadu_pd(r.match+prev-1), mm);
    const auto c = _mm256_add_pd(_mm256_loadu_pd(r.del+prev-1), md);
    const auto emit = emit4(r.seq+j, r.base, r.correct+j, r.wrong+j);
    _mm256_storeu_pd(r.match+j, _mm256_add_pd(emit, _mm256_max_pd(_mm256_max_pd(c,b),a)));
    _mm256_storeu_pd(r.del+j, _mm256_max_pd(_mm256_add_pd(_mm256_loadu_pd(r.del+prev), dd),
                                             _mm256_add_pd(_mm256_loadu_pd(r.match+prev), dm)));
  }
  r.scalar(j);
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void row8(const Row& r) {
  const auto mi = _mm512_set1_pd(LOG_MATCH_TO_INS[r.hp]);
  const auto mm = _mm512_set1_pd(LOG_MATCH_TO_MATCH[r.hp]);
  const auto md = _mm512_set1_pd(LOG_MATCH_TO_DEL[r.hp]);
  const auto dm = _mm512_set1_pd(LOG_DEL_TO_MATCH), dd = _mm512_set1_pd(LOG_DEL_TO_DEL);
  int j = 1;
  for (; j <= r.n-8; j+=8) {
    int prev = j - r.n;
    const auto a = _mm512_add_pd(_mm512_loadu_pd(r.ins+j-1), mi);
    const auto b = _mm512_add_pd(_mm512_loadu_pd(r.match+prev-1), mm);
    const auto c = _mm512_add_pd(_mm512_loadu_pd(r.del+prev-1), md);
    const auto emit = emit8(r.seq+j, r.base, r.correct+j, r.wrong+j);
    _mm512_storeu_pd(r.match+j, _mm512_add_pd(emit, _mm512_max_pd(_mm512_max_pd(c,b),a)));
    _mm512_storeu_pd(r.del+j, _mm512_max_pd(_mm512_add_pd(_mm512_loadu_pd(r.del+prev), dd),
                                             _mm512_add_pd(_mm512_loadu_pd(r.match+prev), dm)));
  }
  r.scalar(j);
}

// Advance eight consecutive non-repeat rows along anti-diagonals. Lane 7
// visits the first row and lane 0 visits the last. Only the final column
// of M (seed scores) and the final rows of M and D (next block) are needed
// outside traceback. Traceback also saves the interior of all three planes.
template<bool Trace = false>
__attribute__((target("avx512f,avx512bw,avx512vl")))
inline void stripe8(int n, const char* seq, const double* correct, const double* wrong,
                    const char* bases, const int* hp, double* match, double* del,
                    double* insert = nullptr) {
  const int step = n-1;
  const auto indices = _mm256_setr_epi32(7*step,6*step,5*step,4*step,3*step,2*step,step,0);
  const auto b = _mm512_cvtepu8_epi64(_mm_shuffle_epi8(
      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bases)),
      _mm_setr_epi8(7,6,5,4,3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1)));
  const auto h = _mm256_permutevar8x32_epi32(
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp)), _mm256_setr_epi32(7,6,5,4,3,2,1,0));
  const auto mi = _mm512_i32gather_pd(h, LOG_MATCH_TO_INS, 8);
  const auto mm = _mm512_i32gather_pd(h, LOG_MATCH_TO_MATCH, 8);
  const auto md = _mm512_i32gather_pd(h, LOG_MATCH_TO_DEL, 8);
  const auto im = _mm512_set1_pd(LOG_INS_TO_MATCH), ii = _mm512_set1_pd(LOG_INS_TO_INS);
  const auto dm = _mm512_set1_pd(LOG_DEL_TO_MATCH), dd = _mm512_set1_pd(LOG_DEL_TO_DEL);
  __m512d m = _mm512_setzero_pd(), d = m, ins = m, diag_m = m, diag_d = m;
  __m512d good = m, bad = m, last = m;
  __m512i read = _mm512_setzero_si512();
  for (int t = 0; t < n+7; ++t) {
    // New symbols enter at lane 7. Values outside the rectangle never
    // enter a valid cell: column zero reinitializes both horizontal states.
    const int c = t < n ? t : n-1;
    read = _mm512_alignr_epi64(_mm512_set1_epi64(static_cast<unsigned char>(seq[c])), read, 1);
    good = _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(_mm512_set1_pd(correct[c])),
                                                  _mm512_castpd_si512(good), 1));
    bad = _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(_mm512_set1_pd(wrong[c])),
                                                 _mm512_castpd_si512(bad), 1));
    auto above_m = _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(_mm512_set1_pd(match[c-n])),
                                                          _mm512_castpd_si512(m), 1));
    auto above_d = _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(_mm512_set1_pd(del[c-n])),
                                                          _mm512_castpd_si512(d), 1));
    const auto emission = _mm512_mask_blend_pd(_mm512_cmpeq_epi64_mask(read,b), bad,good);
    const auto via_d = _mm512_add_pd(above_d, dd), via_m = _mm512_add_pd(above_m, dm);
    d = _mm512_max_pd(via_d, via_m);
    m = _mm512_add_pd(emission, _mm512_max_pd(_mm512_max_pd(_mm512_add_pd(diag_d,md),
                                      _mm512_add_pd(diag_m,mm)), _mm512_add_pd(ins,mi)));
    ins = _mm512_add_pd(good, _mm512_max_pd(_mm512_add_pd(ins,ii), _mm512_add_pd(diag_m,im)));
    if (t < 8) {
      __mmask8 start = 128 >> t;
      m = _mm512_mask_mov_pd(m, start, emission);
      ins = _mm512_mask_mov_pd(ins, start, good);
      d = _mm512_mask_max_pd(d, start, via_m, via_d);
    }
    diag_m = above_m;
    diag_d = above_d;
    if (Trace) {
      // Row r of the stripe writes column t-r. Mask lanes outside either
      // boundary, including stripes where the read is shorter than eight.
      const unsigned left = t < 7 ? 0xffu << (7-t) : 0xffu;
      const unsigned right = t < n ? 0xffu : 0xffu >> (t-n+1);
      __mmask8 active = left & right;
      _mm512_mask_i32scatter_pd(match+t,active,indices,m,8);
      _mm512_mask_i32scatter_pd(insert+t,active,indices,ins,8);
      _mm512_mask_i32scatter_pd(del+t,active,indices,d,8);
      continue;
    }
    if (t >= 7) {
      match[7*n+t-7] = _mm512_cvtsd_f64(m);
      del[7*n+t-7] = _mm512_cvtsd_f64(d);
    }
    if (t >= n-1)
      last = _mm512_mask_mov_pd(last, 128 >> (t-n+1), m);
  }
  if (Trace) return;
  double edge[8];
  _mm512_storeu_pd(edge, last);
  for (int k=0; k<7; ++k) match[(k+1)*n-1] = edge[7-k];
}

__attribute__((target("avx2")))
inline int prefix4(int n, double* dst, const char* s, char base, const double* good, const double* bad) {
  int k = 0;
  for (; k <= n-4; k+=4)
    _mm256_storeu_pd(dst+k, _mm256_add_pd(_mm256_loadu_pd(dst+k), emit4(s+k, base, good+k, bad+k)));
  return k;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
inline int prefix8(int n, double* dst, const char* s, char base, const double* good, const double* bad) {
  int k = 0;
  for (; k <= n-8; k+=8)
    _mm512_storeu_pd(dst+k, _mm512_add_pd(_mm512_loadu_pd(dst+k), emit8(s+k, base, good+k, bad+k)));
  return k;
}
#endif

inline void fill_row(const Row& r) {
#ifdef HIPSTR_X86
  if (tier() != SCALAR) {
    for (int j=1; j<r.n; ++j)
      r.ins[j] = r.correct[j] + std::max(r.match[j-r.n-1]+LOG_INS_TO_MATCH, r.ins[j-1]+LOG_INS_TO_INS);
    if (tier() == AVX512) row8(r);
    else row4(r);
    return;
  }
#endif
  r.scalar(1);
}

inline void add_prefix(int n, double* dst, const char* seq, char base, const double* good, const double* bad) {
  int k = 0;
#ifdef HIPSTR_X86
  if (tier() == AVX512) k = prefix8(n, dst, seq, base, good, bad);
  else if (tier() == AVX2) k = prefix4(n, dst, seq, base, good, bad);
#endif
  for (; k<n; ++k) dst[k] += seq[k] == base ? good[k] : bad[k];
}

}  // namespace hipcpu
#endif
