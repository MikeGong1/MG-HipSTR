#include <assert.h>
#include <time.h>
#include <iomanip>
#include <sstream>

#include "adapter_trimmer.h"
#include "error.h"
#include "cpu_kernels.h"

void AdapterTrimmer::init(){
  assert(MIN_OVERLAP > 0);
  for (auto iter = r1_fw_adapters_.begin(); iter != r1_fw_adapters_.end(); ++iter)
    r1_rc_adapters_.push_back(reverse_complement(*iter));
  for (auto iter = r2_fw_adapters_.begin(); iter != r2_fw_adapters_.end(); ++iter)
    r2_rc_adapters_.push_back(reverse_complement(*iter));

  locus_r1_trimmed_bases_ = locus_r2_trimmed_bases_ = 0;
  locus_r1_trimmed_reads_ = locus_r2_trimmed_reads_ = 0;
  locus_r1_total_reads_   = locus_r2_total_reads_   = 0;

  total_r1_trimmed_bases_ = total_r2_trimmed_bases_ = 0;
  total_r1_trimmed_reads_ = total_r2_trimmed_reads_ = 0;
  total_r1_total_reads_   = total_r2_total_reads_   = 0;

  locus_trimming_time_    = 0;
  total_trimming_time_    = 0;
}

std::string AdapterTrimmer::reverse_complement(const std::string& pattern){
  std::stringstream res;
  for (auto iter = pattern.rbegin(); iter != pattern.rend(); ++iter){
    switch(*iter){
    case 'A': case 'a':
      res << 'T';
      break;
    case 'C': case 'c':
      res << 'G';
      break;
    case 'G': case 'g':
      res << 'C';
      break;
    case 'T': case 't':
      res << 'A';
      break;
    default:
      printErrorAndDie("Invalid character in pattern argument to reverse_complement(): " + std::string(1, *iter));
      break;
    }
  }
  return res.str();
}

namespace {
// Offsets are measured inward from the end being kept. Both directions
// therefore search for the smallest offset (the largest trim). An overhang
// contributes neither bases nor mismatches to the original error test.
bool adapter_match(const std::string& read, const std::string& adapter, int anchor, bool five) {
  int length = std::min<int>(adapter.size(), five ? anchor+1 : read.size()-anchor);
  int mismatches = 0;
  for (int k=0; k<length; ++k) {
    const char a = adapter[five ? adapter.size()-1-k : k];
    const char b = read[five ? anchor-k : anchor+k];
    // AdapterTrimmer::init validates both adapter strings as ASCII DNA.
    if ((a | 32) != (b | 32) && ++mismatches > 1) return false;
  }
  return !mismatches || 1.0/length < AdapterTrimmer::MAX_ERROR_RATE;
}

#ifdef HIPSTR_X86
// One lane per candidate anchor. More than one mismatch in the common
// overlap cannot be rescued by a longer match, even with a free overhang.
__attribute__((target("avx512f,avx512bw")))
uint64_t possible_anchors(const std::string& read, const std::string& adapter,
                          int low, int count, bool five) {
  uint64_t exact = UINT64_MAX >> (64-count), one = 0;
  const int common = std::min<int>(adapter.size(),AdapterTrimmer::MIN_OVERLAP);
  for (int k=0; k<common; ++k) {
    const char a = adapter[five ? adapter.size()-1-k : k];
    const int start = five ? low-k : low+k;
    const auto b = _mm512_maskz_loadu_epi8(exact | one,read.data()+start);
    const auto eq = _mm512_cmpeq_epi8_mask(_mm512_or_si512(b,_mm512_set1_epi8(32)),
                                            _mm512_set1_epi8(a | 32));
    one = (one & eq) | (exact & ~eq);
    exact &= eq;
  }
  return exact | one;
}
#endif

int adapter_trim(const std::string& read, const std::vector<std::string>& adapters, bool five) {
  const int n = read.size(), limit = n-AdapterTrimmer::MIN_OVERLAP+1;
  int best = 0;
  for (const auto& adapter : adapters) {
    for (int offset=0; offset<limit && n-offset>best; ) {
#ifdef HIPSTR_X86
      if (hipcpu::tier() == hipcpu::AVX512) {
        int count = std::min(64,limit-offset);
        int low = five ? n-offset-count : offset;
        uint64_t possible = possible_anchors(read,adapter,low,count,five);
        while (possible) {
          int lane = five ? 63-__builtin_clzll(possible) : __builtin_ctzll(possible);
          if (adapter_match(read,adapter,low+lane,five)) {
            best = std::max(best,five ? low+lane+1 : n-low-lane);
            break;
          }
          possible &= ~(uint64_t(1) << lane);
        }
        if (possible) break;
        offset += count;
        continue;
      }
#endif
      if (adapter_match(read,adapter,five ? n-1-offset : offset,five)) {
        best = n-offset;
        break;
      }
      ++offset;
    }
  }
  return best;
}
} // namespace

int64_t AdapterTrimmer::trim_five_prime(BamAlignment& aln, const std::vector<std::string>& adapters){
  int count = adapter_trim(aln.QueryBases(),adapters,true);
  if (count) aln.TrimNumBases(count,0);
  return count;
}

int64_t AdapterTrimmer::trim_three_prime(BamAlignment& aln, const std::vector<std::string>& adapters){
  int count = adapter_trim(aln.QueryBases(),adapters,false);
  if (count) aln.TrimNumBases(0,count);
  return count;
}

void AdapterTrimmer::trim_adapters(BamAlignment& aln){
  // In case trimming isn't actually desired, do nothing
  if (!trim_) return;

  if (aln.Length() == 0) return;

  double start_time = clock(); // Start the clock
  int64_t num_trim;
  if (aln.IsFirstMate() || (!aln.IsPaired())){
    if (aln.IsReverseStrand())
      num_trim = trim_five_prime(aln, r1_rc_adapters_);
    else
      num_trim = trim_three_prime(aln, r1_fw_adapters_);

    locus_r1_trimmed_bases_ += num_trim;
    locus_r1_trimmed_reads_ += (num_trim > 0 ? 1 : 0);
    locus_r1_total_reads_++;
  }
  else if (aln.IsSecondMate()){
    if (aln.IsReverseStrand())
      num_trim = trim_five_prime(aln, r2_rc_adapters_);
    else
      num_trim = trim_three_prime(aln, r2_fw_adapters_);

    locus_r2_trimmed_bases_ += num_trim;
    locus_r2_trimmed_reads_ += (num_trim > 0 ? 1 : 0);
    locus_r2_total_reads_++;
  }
  else {
    printErrorAndDie(aln.Name());
    assert(false);
  }
    
  locus_trimming_time_ += (clock() - start_time)/CLOCKS_PER_SEC; // Turn off the clock
}

std::string AdapterTrimmer::get_trimming_stats_msg(){
  std::stringstream msg;
  msg << std::setprecision(2) << "Adapter trimming removed" << "\n"
      << "\t" << locus_r1_trimmed_bases_ << " likely adapter bases from "
      << locus_r1_trimmed_reads_ << "/" << locus_r1_total_reads_ << " R1 reads (" << (locus_r1_total_reads_ == 0 ? 0 : 100.0*locus_r1_trimmed_reads_/locus_r1_total_reads_) << "%)" << "\n"
      << "\t" << locus_r2_trimmed_bases_ << " likely adapter bases from "
      << locus_r2_trimmed_reads_ << "/" << locus_r2_total_reads_ << " R2 reads (" << (locus_r2_total_reads_ == 0 ? 0 : 100.0*locus_r2_trimmed_reads_/locus_r2_total_reads_) << "%)";
  return msg.str();
}


const int AdapterTrimmer::MIN_OVERLAP = 5;          // Minimum overlap between the alignment sequence and adapter sequence
const double AdapterTrimmer::MAX_ERROR_RATE = 0.15; // Only trim if # mismatches/# overlapping bases is below this fraction

// Initialize various commonly used adapter sequences.
// Don't use the full sequences as we only allow for 1 mismatch
// Checking for longer matches might decrease sensitivity but should have little effect on specificity
const std::string AdapterTrimmer::TRUSEQ_R1_ADAPTER  = "AGATCGGAAGAGCAC";
const std::string AdapterTrimmer::TRUSEQ_R2_ADAPTER  = "AGATCGGAAGAGCGT";
const std::string AdapterTrimmer::NEXTERA_R1_ADAPTER = "CTGTCTCTTATACAC";
const std::string AdapterTrimmer::NEXTERA_R2_ADAPTER = "CTGTCTCTTATACAC";
