#include <assert.h>
#include <math.h>

#include <algorithm>
#include <iostream>
#include <vector>

#include "../error.h"
#include "../mathops.h"
#include "StutterAlignerClass.h"
#include "../cpu_kernels.h"

void StutterAlignerClass::load_read(const int base_seq_len,       const char* base_seq,
				    const double* base_log_wrong, const double* base_log_correct){
  ins_probs_.resize(size_t(base_seq_len) * num_insertions_);
  del_probs_.resize(size_t(base_seq_len) * num_deletions_);
  match_probs_.resize(base_seq_len);

  // Store columns by length, with read positions increasing in memory.
  // For each offset the additions still visit j = 0, 1, ... in that order.
  const int n = loaded_len_ = base_seq_len;
  const char* seq = base_seq - (n - 1);
  const double* good = base_log_correct - (n - 1);
  const double* bad = base_log_wrong - (n - 1);
  std::fill(match_probs_.begin(), match_probs_.end(), 0.0);
  for (int j = 0; j < std::min(n, block_len_); ++j) {
    hipcpu::add_prefix(n-j, match_probs_.data()+j, seq, block_seq_[-j], good, bad);
    if (j < -max_deletion_ && (j+1) % period_ == 0)
      std::copy(match_probs_.begin(), match_probs_.end(), del_probs_.begin() + (j/period_)*n);
  }
  partial_ins_.assign(n, 0.0);
  for (int j = 0; j < max_insertion_; ++j) {
    int phase = j % period_;
    if (j < n) {
      if (phase < block_len_)
        hipcpu::add_prefix(n-j, partial_ins_.data()+j, seq, block_seq_[-phase], good, bad);
      else
        for (int k = j; k < n; ++k) partial_ins_[k] += good[k-j];
    }
    if (phase + 1 == period_)
      std::copy(partial_ins_.begin(), partial_ins_.end(), ins_probs_.begin() + (j/period_)*n);
  }
}

double StutterAlignerClass::align_no_artifact_reverse(const int offset){
  return match_probs_[loaded_len_ - 1 - offset];
}

double StutterAlignerClass::align_pcr_insertion_reverse(const int base_seq_len,       const char*   base_seq, const int offset,
							const double* base_log_wrong, const double* base_log_correct, const int D,
							int& best_ins_pos){
  assert(D > 0 && base_seq_len <= block_len_+D && D%period_ == 0);
  log_probs_.clear();
  double log_prior      = -int_log(block_len_+1);
  int* upstream_matches = upstream_match_lengths_[0] + block_len_ - 1;

  // Compute probability for i = 0
  const int pos = loaded_len_ - 1 - offset;
  double log_prob = log_prior + ins_probs_[(D/period_ - 1)*loaded_len_ + pos]
                  + (base_seq_len > D ? match_probs_[pos-D] : 0);
  best_ins_pos    = 0;
  double best_LL  = log_prob;
  log_probs_.push_back(log_prob);

  // Compute for all other i's, reusing previous result to accelerate computation
  int i = 0;
  for (; i > -std::min(std::max(0, base_seq_len-D), block_len_); i--){
    if (-i+period_ < block_len_) {
      if (upstream_matches[i] == 0){
        for (int index = i-period_; index >= i-D; index -= period_){
          log_prob -= (base_seq[index] == block_seq_[i]         ? base_log_correct[index] : base_log_wrong[index]);
          log_prob += (base_seq[index] == block_seq_[i-period_] ? base_log_correct[index] : base_log_wrong[index]);
        }
	log_probs_.push_back(log_prob);
      }
      else {
	log_probs_.push_back(int_log(upstream_matches[i])+log_prob);
	i -= (upstream_matches[i]-1);
      }
    }
    else
      log_probs_.push_back(log_prob);
    
    if (log_prob > best_LL || (left_align_ && (log_prob == best_LL))){
      best_ins_pos = 1-i;
      best_LL      = log_prob;
    }
  }  

  // Remaining configurations all have same likelihood so count all of them
  if (i > -block_len_)
    log_probs_.push_back(int_log(block_len_+i)+log_prob);

  // Convert to raw probabilities, add, take the log while avoiding underflow
  return fast_log_sum_exp(log_probs_);
}

double StutterAlignerClass::align_pcr_deletion_reverse(const int base_seq_len,       const char*   base_seq, const int offset,
						       const double* base_log_wrong, const double* base_log_correct, const int D,
						       int& best_del_pos){
  assert(D < 0 && block_len_+D >= 0 && base_seq_len <= block_len_+D);
  log_probs_.clear();
  int* upstream_matches = upstream_match_lengths_[-D/period_ - 1] + block_len_ - 1;
  double log_prior = -int_log(block_len_+D+1);
  double log_prob  = log_prior;

  // Compute probability for i = 0
  if (offset+D >= 0) {
    const int pos = loaded_len_ - 1 - offset - D;
    log_prob += match_probs_[pos] - del_probs_[(-D/period_ - 1)*loaded_len_ + pos];
  }
  else
    for (int j = 0; j > -base_seq_len; j--)
      log_prob += (block_seq_[j+D] == base_seq[j] ? base_log_correct[j] : base_log_wrong[j]);
  best_del_pos   = 0;
  double best_LL = log_prob;
  log_probs_.push_back(log_prob);

  // Compute for all other i's, reusing previous result to accelerate computation
  int i;
  for (i = 0; i > -base_seq_len; i--){
    if (upstream_matches[i] == 0){
      log_prob    -= (block_seq_[i+D] == base_seq[i] ? base_log_correct[i] : base_log_wrong[i]);
      log_prob    += (block_seq_[i]   == base_seq[i] ? base_log_correct[i] : base_log_wrong[i]);
      log_probs_.push_back(log_prob);
    }
    else {
      log_probs_.push_back(int_log(upstream_matches[i])+log_prob);
      i -= (upstream_matches[i]-1);
    }
    
    if (log_prob > best_LL || (left_align_ && (log_prob == best_LL))){
      best_del_pos = 1-i;
      best_LL      = log_prob;
    }
  }

  // Remaining configurations all have same likelihood so count all of them
  if(-i < block_len_+D)
    log_probs_.push_back(int_log(block_len_+D+i)+log_prob);

  // Convert to raw probabilities, add, take the log while avoiding underflow
  return fast_log_sum_exp(log_probs_);
}

double StutterAlignerClass::align_stutter_region_reverse(const int base_seq_len,       const char*   base_seq, const int offset,
							 const double* base_log_wrong, const double* base_log_correct, const int D,
							 int& best_pos){
  best_pos = -1;
  if (D == 0)
    return align_no_artifact_reverse(offset);
  else if (D > 0)
    return align_pcr_insertion_reverse(base_seq_len, base_seq, offset, base_log_wrong, base_log_correct, D, best_pos);
  else
    return align_pcr_deletion_reverse(base_seq_len, base_seq,  offset, base_log_wrong, base_log_correct, D, best_pos);
}

#ifdef HIPSTR_X86
#define STUTTER_VEC __attribute__((target("avx512f,avx512bw,avx512vl,avx2")))
namespace {
// Each lane is one independent read offset. No horizontal reduction or
// change of precision: these are HipSTR's fasterexp/fasterlog coefficients.
STUTTER_VEC inline __m512d ordered_sum8(const double* p, int count) {
  auto top = _mm512_loadu_pd(p);
  for (int k=1; k<count; ++k)
    top = _mm512_max_pd(_mm512_loadu_pd(p+8*k), top);
  auto total = _mm512_setzero_pd();
  for (int k=0; k<count; ++k) {
    auto d = _mm512_sub_pd(_mm512_loadu_pd(p+8*k), top);
    auto use = _mm512_cmp_pd_mask(d, _mm512_set1_pd(LOG_THRESH), _CMP_GT_OQ);
    if (!use) continue;
    auto a = _mm256_mul_ps(_mm512_cvtpd_ps(d), _mm256_set1_ps(1.442695040f));
    auto b = _mm256_add_ps(_mm256_max_ps(a, _mm256_set1_ps(-126.0f)), _mm256_set1_ps(126.94269504f));
    auto bits = _mm256_cvttps_epi32(_mm256_mul_ps(b, _mm256_set1_ps(1 << 23)));
    total = _mm512_mask_add_pd(total, use, total, _mm512_cvtps_pd(_mm256_castsi256_ps(bits)));
  }
  auto as_float = _mm512_cvtpd_ps(total);
  auto y = _mm256_cvtepi32_ps(_mm256_castps_si256(as_float));
  auto z = _mm256_sub_ps(_mm256_mul_ps(y, _mm256_set1_ps(8.2629582881927490e-8f)),
                         _mm256_set1_ps(87.989971088f));
  return _mm512_add_pd(top, _mm512_cvtps_pd(z));
}

// A group can straddle the left boundary. Only nonnegative positions are
// live. Permute from within the read instead of dereferencing before it.
STUTTER_VEC inline __m512d emit_at(int start, const char* seq, char base,
                                    const double* correct, const double* wrong) {
  if (start >= 0) return hipcpu::emit8(seq+start, base, correct+start, wrong+start);
  auto ix = _mm512_add_epi64(_mm512_set1_epi64(start), _mm512_setr_epi64(0,1,2,3,4,5,6,7));
  return _mm512_permutexvar_pd(ix, hipcpu::emit8(seq, base, correct, wrong));
}

STUTTER_VEC inline __m512d available8(const double* data, int start) {
  if (start >= 0) return _mm512_loadu_pd(data+start);
  if (start <= -8) return _mm512_setzero_pd();
  return _mm512_maskz_expandloadu_pd(0xffu << -start, data);
}
}  // namespace

STUTTER_VEC
int StutterAlignerClass::score_offsets8(const char* seq, const double* wrong, const double* correct,
                                       const double* previous, const double* priors, int first_change,
                                       double impossible, double* match, int* sizes, int* positions) {
  const int n = loaded_len_, L = block_len_;
  const int count = (max_insertion_ - first_change) / period_ + 1;
  // A zero-length repeat writes the preceding row in place. The scalar
  // loop in HapAligner observes those writes in ascending offset order.
  if (!L || n < 8) return 0;
  values8_.resize(8 * (L+1));
  scores8_.resize(8 * count);
  const auto never = _mm512_set1_pd(-INFINITY);
  // A short tail can reuse lanes from the preceding group. With L > 0
  // the previous row is disjoint, so repeated lanes have identical inputs.
  for (int j=0; ; j=std::min(j+8,n-8)) {
    auto winner = _mm512_set1_pd(impossible);
    auto best_size = _mm512_set1_epi64(-10000), best_pos = _mm512_set1_epi64(-1);
    for (int a=0; a<count; ++a) {
      const int D = first_change + a*period_;
      if (L+D < 0) {
        _mm512_storeu_pd(scores8_.data()+a*8, _mm512_set1_pd(impossible));
        continue;
      }
      auto art_pos = _mm512_set1_epi64(-1);
      __m512d prob;
      if (D == 0) {
        prob = _mm512_loadu_pd(match_probs_.data()+j);
      } else {
        const int limit = L + std::min(0,D);
        const int* runs = upstream_match_lengths_[D>0 ? 0 : -D/period_-1] + L-1;
        const double prior = -int_log(limit+1);
        auto lp = _mm512_set1_pd(prior);
        if (D>0) {
          lp = _mm512_add_pd(lp, _mm512_loadu_pd(ins_probs_.data()+(D/period_-1)*n+j));
          lp = _mm512_add_pd(lp, available8(match_probs_.data(), j-D));
        } else {
          const double* removed = del_probs_.data()+(-D/period_-1)*n;
          if (j-D+8 <= n) {
            lp = _mm512_add_pd(lp, _mm512_sub_pd(_mm512_loadu_pd(match_probs_.data()+j-D),
                                                 _mm512_loadu_pd(removed+j-D)));
          } else {
            // The scalar tail adds each base in reverse order. Vectorize
            // independent positions, keeping that order within each lane.
            const int cached = std::max(0,n-j+D);
            const __mmask8 have = (1u << cached) - 1;
            if (have) {
              const auto full = _mm512_maskz_loadu_pd(have,match_probs_.data()+j-D);
              const auto part = _mm512_maskz_loadu_pd(have,removed+j-D);
              lp = _mm512_mask_add_pd(lp,have,lp,_mm512_sub_pd(full,part));
            }
            for (int r=0; r<std::min(limit,j+8); ++r) {
              const __mmask8 need = (0xffu << std::max(0,r-j)) & ~have;
              lp = _mm512_mask_add_pd(lp,need,lp,emit_at(j-r,seq,block_seq_[D-r],correct,wrong));
            }
          }
        }
        _mm512_storeu_pd(values8_.data(),lp);
        int terms=1;
        auto best = lp;
        art_pos = _mm512_setzero_si512();
        __mmask8 live = 0xff;
        for (int i=0; i<limit && live;) {
          const int skip = i+std::max(D,0)-j;
          const __mmask8 active = skip<=0 ? 0xff : (skip>=8 ? 0 : (0xffu<<skip));
          const int run = runs[-i];
          const int step = run ? run : 1;
          // When a lane stops before the block end, the scalar method
          // appends one residual group, then no more terms in that lane.
          auto item = never;
          if (live != active)
            item = _mm512_mask_add_pd(never, live & ~active, _mm512_set1_pd(int_log(limit-i)), lp);
          if (active) {
            if (!run && D<0) {
              lp = _mm512_sub_pd(lp, emit_at(j-i,seq,block_seq_[D-i],correct,wrong));
              lp = _mm512_add_pd(lp, emit_at(j-i,seq,block_seq_[-i],correct,wrong));
            } else if (!run && i+period_<L) {
              for (int r=period_; r<=D; r+=period_) {
                lp = _mm512_sub_pd(lp, emit_at(j-i-r,seq,block_seq_[-i],correct,wrong));
                lp = _mm512_add_pd(lp, emit_at(j-i-r,seq,block_seq_[-i-period_],correct,wrong));
              }
            }
            auto grouped = run ? _mm512_add_pd(_mm512_set1_pd(int_log(run)),lp) : lp;
            item = _mm512_mask_mov_pd(item, active, grouped);
            __mmask8 take = _mm512_cmp_pd_mask(lp,best,_CMP_GT_OQ);
            if (left_align_) take |= _mm512_cmp_pd_mask(lp,best,_CMP_EQ_OQ);
            best = _mm512_mask_mov_pd(best, take & active, lp);
            art_pos = _mm512_mask_set1_epi64(art_pos, take & active, i+step);
          }
          _mm512_storeu_pd(values8_.data()+8*terms++,item);
          i+=step;
          live=active;
        }
        prob=ordered_sum8(values8_.data(),terms);
      }
      const auto scored = _mm512_add_pd(_mm512_add_pd(_mm512_set1_pd(priors[a]),prob),
                                         available8(previous, j-L-D));
      _mm512_storeu_pd(scores8_.data()+8*a,scored);
      auto take = _mm512_cmp_pd_mask(scored,winner,_CMP_GT_OQ);
      best_size = _mm512_mask_set1_epi64(best_size, take, D);
      best_pos = _mm512_mask_mov_epi64(best_pos, take, art_pos);
      winner = _mm512_mask_mov_pd(winner, take, scored);
    }
    _mm512_storeu_pd(match+j,ordered_sum8(scores8_.data(),count));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sizes+j),_mm512_cvtepi64_epi32(best_size));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(positions+j),_mm512_cvtepi64_epi32(best_pos));
    if (j == n-8) break;
  }
  return n;
}
#undef STUTTER_VEC
#endif
