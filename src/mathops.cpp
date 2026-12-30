#include <algorithm>
#include <assert.h>
#include <math.h>

#include "mathops.h"
#include "cpu_kernels.h"

#include "fastonebigheader.h"

const double LOG_ONE_HALF  = log(0.5);
const double TOLERANCE     = 1e-10;
const double LOG_E_BASE_10 = 0.4342944819;

double INT_LOGS[10000];

void precompute_integer_logs(){
  INT_LOGS[0] = -1000;
  for (unsigned int i = 1; i < 10000; i++)
    INT_LOGS[i] = log(i);
}

double sum(const double* begin, const double* end){
  double total = 0.0;
  for (const double* iter = begin; iter != end; iter++)
    total += *iter;
  return total;
}

double sum(const std::vector<double>& vals){
  double total = 0.0;
  for (auto iter = vals.begin(); iter != vals.end(); iter++)
    total += *iter;
  return total;
}

int sum(const std::vector<bool>& vals){
  int total = 0;
  for (auto iter = vals.begin(); iter != vals.end(); iter++)
    total += *iter;
  return total;
}

double log_sum_exp(const double* begin, const double* end){
  double max_val = *std::max_element(begin, end);
  double total   = 0.0;
  for (const double* iter = begin; iter != end; iter++)
    total += exp(*iter - max_val);
  return max_val + log(total);
}

double log_sum_exp(double log_v1, double log_v2){
  if (log_v1 > log_v2)
    return log_v1 + log(1 + exp(log_v2-log_v1));
  else
    return log_v2 + log(1 + exp(log_v1-log_v2));
}

double log_sum_exp(double log_v1, double log_v2, double log_v3){
  double max_val = std::max(std::max(log_v1, log_v2), log_v3);
  return max_val + log(exp(log_v1-max_val) + exp(log_v2-max_val) + exp(log_v3-max_val));
}

double log_sum_exp(const std::vector<double>& log_vals){
  double max_val = *std::max_element(log_vals.begin(), log_vals.end());
  double total   = 0;
  for (auto iter = log_vals.begin(); iter != log_vals.end(); iter++)
    total += exp(*iter - max_val);
  return max_val + log(total);
}

void update_streaming_log_sum_exp(double log_val, double& max_val, double& total){
  if (log_val <= max_val)
    total += exp(log_val - max_val);
  else {
    total  *= exp(max_val-log_val);
    total  += 1.0;
    max_val = log_val;
  }
}

double finish_streaming_log_sum_exp(double max_val, double total){
  return max_val + log(total);
}

double fast_log_sum_exp(double log_v1, double log_v2){
  if (log_v1 > log_v2){
    double diff = log_v2-log_v1;
    return diff < LOG_THRESH ? log_v1 : log_v1 + fastlog(1 + fastexp(diff));
  }
  else {
    double diff = log_v1-log_v2;
    return diff < LOG_THRESH ? log_v2 : log_v2 + fastlog(1 + fastexp(diff));
  }
}

#ifdef HIPSTR_X86
// Keep the original fasterexp approximation, strict double threshold and
// scalar order of double accumulation. A horizontal sum can change a tie.
__attribute__((target("avx2")))
static size_t exp4(const double* x, size_t n, double top, double& sum) {
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    auto d = _mm256_sub_pd(_mm256_loadu_pd(x+i), _mm256_set1_pd(top));
    int use = _mm256_movemask_pd(_mm256_cmp_pd(d, _mm256_set1_pd(LOG_THRESH), _CMP_GT_OQ));
    float values[4];
    _mm_storeu_ps(values, vfasterexp(_mm256_cvtpd_ps(d)));
    for (int k=0; k<4; ++k) if (use & (1 << k)) sum += values[k];
  }
  return i;
}

__attribute__((target("avx512f,avx2")))
static size_t exp8(const double* x, size_t n, double top, double& sum) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    auto d = _mm512_sub_pd(_mm512_loadu_pd(x+i), _mm512_set1_pd(top));
    auto use = _mm512_cmp_pd_mask(d, _mm512_set1_pd(LOG_THRESH), _CMP_GT_OQ);
    auto p = _mm256_mul_ps(_mm512_cvtpd_ps(d), _mm256_set1_ps(1.442695040f));
    auto y = _mm256_add_ps(_mm256_max_ps(p, _mm256_set1_ps(-126.0f)), _mm256_set1_ps(126.94269504f));
    auto bits = _mm256_cvttps_epi32(_mm256_mul_ps(y, _mm256_set1_ps(1 << 23)));
    float values[8];
    _mm256_storeu_ps(values, _mm256_castsi256_ps(bits));
    for (int k=0; k<8; ++k) if (use & (1 << k)) sum += values[k];
  }
  return i;
}
#endif

double fast_log_sum_exp(const std::vector<double>& log_vals){
  double max_val = *std::max_element(log_vals.begin(), log_vals.end());
  double total = 0;
  size_t i = 0;
#ifdef HIPSTR_X86
  if (log_vals.size() >= 8 && hipcpu::tier() == hipcpu::AVX512)
    i = exp8(log_vals.data(), log_vals.size(), max_val, total);
  else if (log_vals.size() >= 4 && hipcpu::tier() != hipcpu::SCALAR)
    i = exp4(log_vals.data(), log_vals.size(), max_val, total);
#endif
  for (; i < log_vals.size(); ++i) {
    double diff = log_vals[i] - max_val;
    if (diff > LOG_THRESH) total += fasterexp(diff);
  }
  return max_val + fasterlog(total);
}

#ifdef HIPSTR_X86
// Eight independent genotype columns. These are the original fastpow2 and
// fastlog2 operations from fastonebigheader.h, including the float roundings.
// The comparison with LOG_THRESH and the accumulation remain in double.
__attribute__((target("avx512f,avx2")))
static inline __m512d pair_log_sum8(__m512d a, __m512d b) {
  const auto high = _mm512_max_pd(a, b);
  const auto diff = _mm512_sub_pd(_mm512_min_pd(a, b), high);
  const auto use = _mm512_cmp_pd_mask(diff, _mm512_set1_pd(LOG_THRESH), _CMP_GE_OQ);
  if (!use) return high;
  const auto p = _mm512_maskz_cvtpd_ps(use, diff) * _mm256_set1_ps(1.442695040f);
  // Active arguments are in [LOG_THRESH,0], so the -126 clamp is inactive.
  const auto offset = _mm256_and_ps(_mm256_cmp_ps(p, _mm256_setzero_ps(), _CMP_LT_OQ),
                                    _mm256_set1_ps(1.0f));
  const auto z = p - _mm256_cvtepi32_ps(_mm256_cvttps_epi32(p)) + offset;
  const auto power = p + _mm256_set1_ps(121.2740575f)
      + _mm256_set1_ps(27.7280233f) / (_mm256_set1_ps(4.84252568f) - z)
      - _mm256_set1_ps(1.49012907f) * z;
  const auto exp_bits = _mm256_cvttps_epi32(_mm256_set1_ps(1 << 23) * power);
  const auto bits = _mm256_castps_si256(_mm256_set1_ps(1.0f) + _mm256_castsi256_ps(exp_bits));
  const auto mx = _mm256_castsi256_ps(_mm256_or_si256(
      _mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x3f000000)));
  const auto y = _mm256_cvtepi32_ps(bits) * _mm256_set1_ps(1.1920928955078125e-7f);
  const auto correction = _mm256_set1_ps(0.69314718f) *
      (y - _mm256_set1_ps(124.22551499f) - _mm256_set1_ps(1.498030302f) * mx
         - _mm256_set1_ps(1.72587999f) / (_mm256_set1_ps(0.3520887068f) + mx));
  return _mm512_mask_add_pd(high, use, high, _mm512_cvtps_pd(correction));
}

__attribute__((target("avx512f,avx2")))
static void update_matrix8(double* matrix, size_t n, const double* ll,
                           double first, double second, int weight, bool symmetric) {
  for (size_t i = 0; i < n; ++i) {
    const auto a = _mm512_set1_pd(first + ll[i]);
    double* row = matrix + i*n;
    for (size_t j = symmetric ? i : 0; j < n; j += 8) {
      const __mmask8 mask = n-j >= 8 ? 0xff : (1u << (n-j)) - 1;
      const auto b = _mm512_add_pd(_mm512_set1_pd(second), _mm512_maskz_loadu_pd(mask, ll+j));
      const auto inc = _mm512_mul_pd(_mm512_set1_pd(weight), pair_log_sum8(a, b));
      const auto total = _mm512_add_pd(_mm512_maskz_loadu_pd(mask, row+j), inc);
      _mm512_mask_storeu_pd(row+j, mask, total);
      assert(!(_mm512_cmp_pd_mask(total, _mm512_set1_pd(TOLERANCE), _CMP_NLE_UQ) & mask));
    }
  }
}
#endif

void add_haplotype_reads(double* matrix, size_t n, size_t reads, const double* likelihood,
                         const double* p1, const double* p2, const int* weights) {
  // Only an entirely unphased sample has identical (i,j) and (j,i)
  // increments for every read. Restore row-major order before normalizing.
  const bool symmetric = std::equal(p1, p1+reads, p2);
  for (size_t r = 0; r < reads; ++r) {
    const double* ll = likelihood + r*n;
    const double first = LOG_ONE_HALF + p1[r], second = LOG_ONE_HALF + p2[r];
#ifdef HIPSTR_X86
    if (n >= 8 && hipcpu::tier() == hipcpu::AVX512) {
      update_matrix8(matrix, n, ll, first, second, weights[r], symmetric);
      continue;
    }
#endif
    for (size_t i = 0; i < n; ++i)
      for (size_t j = symmetric ? i : 0; j < n; ++j) {
        matrix[i*n+j] += weights[r] * fast_log_sum_exp(first + ll[i], second + ll[j]);
        assert(matrix[i*n+j] <= TOLERANCE);
      }
  }
  if (symmetric)
    for (size_t i = 1; i < n; ++i)
      for (size_t j = 0; j < i; ++j)
        matrix[i*n+j] = matrix[j*n+i];
}
