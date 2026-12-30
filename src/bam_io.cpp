#include <sstream>

#include "bam_io.h"
#include "cpu_kernels.h"
#include "error.h"
#include "stringops.h"

std::string BuildCigarString(const std::vector<CigarOp>& cigar_data){
  std::stringstream cigar_string;
  for (auto cigar_iter = cigar_data.begin(); cigar_iter != cigar_data.end(); cigar_iter++)
    cigar_string << cigar_iter->Length << cigar_iter->Type;
  return cigar_string.str();
}

namespace {
void decode_scalar(int n, const uint8_t* seq, const uint8_t* qual, char* bases, char* scores) {
  for (int i = 0; i < n; ++i) {
    bases[i] = HTSLIB_INT_TO_BASE[bam_seqi(seq, i)];
    scores[i] = static_cast<char>(qual[i] + 33);
  }
}

#ifdef HIPSTR_X86
// Expand each BAM byte to a little-endian word [high nibble, low nibble].
// Each 128-bit shuffle lane has its own copy of HipSTR's 16-symbol table.
__attribute__((target("avx2")))
void decode_avx2(int n, const uint8_t* seq, const uint8_t* qual, char* bases, char* scores) {
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(
      reinterpret_cast<const __m128i*>(HTSLIB_INT_TO_BASE)));
  int i = 0;
  for (; i <= n - 32; i += 32) {
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(seq + i / 2));
    const auto p = _mm256_cvtepu8_epi16(bytes);
    const auto idx = _mm256_or_si256(_mm256_srli_epi16(p, 4),
        _mm256_slli_epi16(_mm256_and_si256(p, _mm256_set1_epi16(15)), 8));
    const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qual + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bases + i), _mm256_shuffle_epi8(lut, idx));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(scores + i), _mm256_add_epi8(q, _mm256_set1_epi8(33)));
  }
  decode_scalar(n - i, seq + i / 2, qual + i, bases + i, scores + i);
}

__attribute__((target("avx512f,avx512bw")))
void decode_avx512(int n, const uint8_t* seq, const uint8_t* qual, char* bases, char* scores) {
  const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128(
      reinterpret_cast<const __m128i*>(HTSLIB_INT_TO_BASE)));
  for (int i = 0; i < n; i += 64) {
    const int count = std::min(64, n - i);
    const __mmask64 lanes = UINT64_MAX >> (64 - count);
    const __mmask64 pairs = (uint64_t(1) << ((count + 1) / 2)) - 1;
    const auto bytes = _mm512_maskz_loadu_epi8(pairs, seq + i / 2);
    const auto p = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(bytes));
    const auto idx = _mm512_or_si512(_mm512_srli_epi16(p, 4),
        _mm512_slli_epi16(_mm512_and_si512(p, _mm512_set1_epi16(15)), 8));
    const auto q = _mm512_maskz_loadu_epi8(lanes, qual + i);
    _mm512_mask_storeu_epi8(bases + i, lanes, _mm512_shuffle_epi8(lut, idx));
    _mm512_mask_storeu_epi8(scores + i, lanes, _mm512_add_epi8(q, _mm512_set1_epi8(33)));
  }
}
#endif
}  // namespace

void BamAlignment::ExtractSequenceFields(){
  int32_t length = b_->core.l_qseq;
  bases_.resize(length);
  qualities_.resize(length);
  if (length == 0)
    return;

  auto decode = decode_scalar;
#ifdef HIPSTR_X86
  if (hipcpu::tier() == hipcpu::AVX512) decode = decode_avx512;
  else if (hipcpu::tier() == hipcpu::AVX2) decode = decode_avx2;
#endif
  decode(length, bam_get_seq(b_), bam_get_qual(b_), &bases_[0], &qualities_[0]);

  // Rebuild the CIGAR operations
  int32_t num_cigar_ops = b_->core.n_cigar;
  uint32_t* cigars      = bam_get_cigar(b_);
  cigar_ops_.clear();
  for (int32_t i = 0; i < num_cigar_ops; ++i)
    cigar_ops_.push_back(CigarOp(bam_cigar_opchr(cigars[i]), bam_cigar_oplen(cigars[i])));
  
  built_ = true;
}


void BamHeader::parse_read_groups(const char *text){
  assert(read_groups_.empty());
  std::stringstream ss; ss << text;
  std::string line;
  std::vector<std::string> tokens;
  while (std::getline(ss, line)){
    if (string_starts_with(line, "@RG")){
      split_by_delim(line, '\t', tokens);
      ReadGroup rg;
      for (int i = 1; i < tokens.size(); i++){
	size_t colon_index = tokens[i].find_first_of(':');
	if (colon_index != std::string::npos){
	  std::string tag   = tokens[i].substr(0, colon_index);
	  std::string value = tokens[i].substr(colon_index+1);
	  rg.SetTag(tag, value);
	}
      }
      tokens.clear();
      read_groups_.push_back(rg);
    }
  }
}

void BamCramReader::clear_cram_data_structures(){
  if (iter_ != NULL && in_->is_cram){
    // Change the region for the CRAM file to be a single position and iterate through all of the records
    // We use this to deallocate the memory created during CRAM IO, as deallocation only
    // appears to happen once the iterator reads all of the associated records for the region
    bam1_t *b = bam_init1();
    cram_range cur_range = in_->fp.cram->range;
    cram_range new_range = {cur_range.refid, cur_range.start, cur_range.start+1};
    in_->fp.cram->range  = new_range;
    while (sam_itr_next(in_, iter_, b) >= 0){}
    bam_destroy1(b);

    hts_itr_destroy(iter_);
    iter_ = NULL;
  }
}

BamCramReader::BamCramReader(const std::string& path, std::string fasta_path)
  : path_(path), chrom_(""){

  // Open the file itself
  if (!file_exists(path))
    printErrorAndDie("File " + path + " doest not exist");
  in_ = sam_open(path.c_str(), "r");
  if (in_ == NULL)
    printErrorAndDie("Failed to open file " + path);

  if (in_->is_cram){
    if (fasta_path.empty())
      printErrorAndDie("Must specify a FASTA reference file path for CRAM file " + path);

    // Open the FASTA reference file for the CRAM
    char* fasta = new char[fasta_path.size()+1];
    for (size_t i = 0; i < fasta_path.size(); ++i)
      fasta[i] = fasta_path[i];
    fasta[fasta_path.size()] = '\0';

    if (cram_load_reference(in_->fp.cram, fasta) < 0)
      printErrorAndDie("Failed to open FASTA reference file for CRAM file");
    delete [] fasta;
  }

  // Read the header
  if ((hdr_ = sam_hdr_read(in_)) == 0)
    printErrorAndDie("Failed to read the header for file " + path);
  header_        = new BamHeader(hdr_);
  shared_header_ = false;

  // Open the index
  idx_ = sam_index_load(in_, path.c_str());
  if (idx_ == NULL)
    printErrorAndDie("Failed to load the index for file " + path);

  iter_            = NULL;
  start_           = -1;
  end_             = -1;
  min_offset_      = 0;
  reuse_first_aln_ = false;
  cram_done_       = false;
}

// This reader is used only for the supplied locus windows. Ask the bundled
// HTSlib for each exact seek result before releasing the full CRAI (including
// nested slices). cram_seek_to_refpos consumes only the container offset.
// Consecutive starts mapping to one container share a closed search interval.
void BamCramReader::PlanCram(const CramStarts& starts, refs_t*& references){
  if (!in_->is_cram) return;
  auto fd = in_->fp.cram;
  int roots = 1;
  for (const auto& chr : starts)
    roots = std::max(roots, header_->ref_id(chr.first) + 2);
  auto compact = static_cast<cram_index*>(calloc(roots, sizeof(cram_index)));
  if (!compact) printErrorAndDie("Cannot allocate CRAM index");
  cram_ranges_.resize(roots-1);
  for (const auto& chr : starts){
    int tid = header_->ref_id(chr.first);
    if (tid < 0) continue; // verify_chromosomes reports missing references.
    auto& ranges = cram_ranges_[tid];
    const cram_index* entry = nullptr;
    for (int32_t pos : chr.second){
      // Starts are ordered. The first overlapping HTSlib entry remains
      // the first until its inclusive end, even with nested slices.
      if (!entry || pos > entry->end)
        entry = cram_index_query(fd, tid, pos, nullptr);
      if (!entry) continue;
      if (ranges.ends.empty() || ranges.offsets.back() != entry->offset){
        ranges.ends.push_back(pos);
        ranges.offsets.push_back(entry->offset);
      } else ranges.ends.back() = pos;
    }
    if (ranges.ends.empty()) continue;
    ranges.ends.shrink_to_fit();
    ranges.offsets.shrink_to_fit();
    auto& root = compact[tid + 1];
    root.refid = tid;
    root.nslice = root.nalloc = 1;
    root.e = static_cast<cram_index*>(calloc(1, sizeof(cram_index)));
    if (!root.e) printErrorAndDie("Cannot allocate CRAM entry");
    root.e->refid = tid;
  }
  cram_index_free(fd);
  fd->index = compact;
  fd->index_sz = roots;

  // All files have the same validated sequence dictionary and FASTA. Keep
  // the original header for HTSlib's M5/UR lookup if any entry lacks an FAI
  // length. Otherwise decoding needs only sort order, SQ lengths and RG IDs.
  for (int i = 0; i < fd->header->nref; ++i)
    if (i >= fd->refs->nref || !fd->refs->ref_id[i] || !fd->refs->ref_id[i]->length) return;
  if (!references) references = fd->refs;
  else {
    // Share FAI metadata while preserving the single-threaded, slice-sized
    // reference requests. CRAM_OPT_SHARED_REF alone loads entire chromosomes.
    int whole = fd->shared_ref;
    cram_set_option(fd, CRAM_OPT_SHARED_REF, references);
    fd->shared_ref = whole;
  }
  auto old = fd->header;
  auto header = sam_hdr_new();
  if (!header) printErrorAndDie("Cannot allocate CRAM decoder header");
  header->sort_order = old->sort_order;
  std::swap(header->ref, old->ref);
  std::swap(header->nref, old->nref);
  std::swap(header->ref_hash, old->ref_hash);
  std::swap(header->rg, old->rg);
  std::swap(header->nrg, old->nrg);
  std::swap(header->rg_hash, old->rg_hash);
  for (int i = 0; i < header->nref; ++i){
    header->ref[i].ty = nullptr;
    header->ref[i].tag = nullptr;
  }
  for (int i = 0; i < header->nrg; ++i){
    header->rg[i].ty = nullptr;
    header->rg[i].tag = nullptr;
  }
  fd->header = header;
  sam_hdr_free(old);
}

// The single-region HTSlib 1.9 iterator reads the container offset in
// cram_seek_to_refpos, before it returns. No iterator retains this entry.
void BamCramReader::select_cram_offset(int tid, int32_t pos){
  const auto& ranges = cram_ranges_[tid];
  if (ranges.ends.empty()) return;  // This reference has no aligned slices.
  auto it = std::lower_bound(ranges.ends.begin(), ranges.ends.end(), pos);
  assert(it != ranges.ends.end());
  auto& entry = *in_->fp.cram->index[tid + 1].e;
  entry.start = pos;
  entry.end = *it;
  entry.offset = ranges.offsets[it-ranges.ends.begin()];
}

// SetRegion can reuse a slice only if its end is beyond the next start.
// With sorted windows even a skipped checkpoint cannot move that start back.
void BamCramReader::FinishRegion(int32_t next_start){
  if (!in_->is_cram || !iter_) return;
  auto ctr = in_->fp.cram->ctr;
  if (ctr && ctr->slice && ctr->slice->ref_end <= next_start)
    clear_cram_data_structures();
}

BamCramReader::~BamCramReader(){
  if (!shared_header_){
    bam_hdr_destroy(hdr_);
    delete header_;
  }

  clear_cram_data_structures();
  hts_idx_destroy(idx_);
  sam_close(in_);

  if (iter_ != NULL)
    hts_itr_destroy(iter_);
}

bool BamCramReader::SetChromosome(const std::string& chrom){
  consumed_end_ = 0;
  iter_            = sam_itr_querys(idx_, hdr_, chrom.c_str());
  chrom_           = chrom;
  min_offset_      = 0;
  reuse_first_aln_ = false;

  if (iter_ != NULL){
    start_     = 0;
    end_       = INT32_MAX;
    cram_done_ = false;
    return true;
  }
  else {
    start_     = -1;
    end_       = -1;
    cram_done_ = true;
    return false;
  }
}

bool BamCramReader::SetRegion(const std::string& chrom, int32_t start, int32_t end){
  if (in_->is_cram && iter_ != NULL && chrom.compare(chrom_) == 0 && start >= start_){
    // Determine if we can reuse the CRAM iterator from the previous region
    // and if so, modify the iterator accordingly
    bool can_reuse = false;
    if (min_offset_ != 0 && in_->fp.cram != NULL && in_->fp.cram->ctr != NULL){
      cram_container *ctr = in_->fp.cram->ctr;
      if (ctr->slice != NULL){
	cram_slice *slice = ctr->slice;
        // HTSlib tests cr.aend < range.start. Once even the lookahead
        // record ends before the new range, no consumed record can reappear.
        if (consumed_end_ <= start && slice->ref_end > start && !iter_->finished){
          in_->fp.cram->range.start = start+1;
          can_reuse = true;
        } else if (slice->ref_start+1 < first_aln_.Position() && slice->ref_end > start){
	  can_reuse     = true;
	  // When the min_offset_ is 0, we set it to 1 as 0 is the unset value. We therefore undo that change here
	  // If the offset really was 1, we'll simply consider 1 more alignment that won't overlap the region
	  slice->curr_rec = (min_offset_ == 1 ? 0 : min_offset_);

	  // Modify the iterator's start coordinate to reflect the current region
	  cram_range cur_range = in_->fp.cram->range;
	  cram_range new_range = {cur_range.refid, start+1, cur_range.end};
	  in_->fp.cram->range  = new_range;
	}
      }
    }

    if (can_reuse){
      chrom_           = chrom;
      start_           = start;
      end_             = end;
      cram_done_       = false;
      min_offset_      = 0;
      reuse_first_aln_ = false;
      return true;
    }

    // If we can't reuse the CRAM iterator, we'll set the region as in all other cases by proceeding to the rest of the function
  }

  if (iter_ != NULL){
    clear_cram_data_structures();
    hts_itr_destroy(iter_);
    iter_ = NULL;
  }

  consumed_end_ = 0;
  // Preserve the open-ended CRAM range so the next window can reuse
  // the decoded slice. Use the same reference lookup as sam_itr_querys.
  if (in_->is_cram) {
    const int tid = sam_hdr_name2ref(in_->fp.cram->header, chrom.c_str());
    if (tid >= 0 && !cram_ranges_.empty()) select_cram_offset(tid, start+1);
    iter_ = tid < 0 ? nullptr : sam_itr_queryi(idx_, tid, start, INT32_MAX);
  } else {
    std::stringstream region;
    region << chrom << ":" << start+1 << "-" << end;
    iter_ = sam_itr_querys(idx_, hdr_, region.str().c_str());
  }
  if (iter_ != NULL){
    chrom_     = chrom;
    start_     = start;
    end_       = end;
    cram_done_ = false;

    bool reuse_offset = (!in_->is_cram && min_offset_ != 0 && chrom.compare(chrom_) == 0 && start >= start_);
    if (reuse_offset)
      if (iter_->n_off == 1 && min_offset_ >= iter_->off[0].u && min_offset_ <= iter_->off[0].v)
	iter_->off[0].u = min_offset_;

    if (reuse_offset && first_aln_.GetEndPosition() > start && first_aln_.Position() < end){
      // NOTE: min_offset_ remains unchanged, as the first valid alignment is the current first alignment
      reuse_first_aln_ = true;
    }
    else {
      min_offset_      = 0;
      reuse_first_aln_ = false;
    }
    return true;
  }
  else {
    chrom_           = "";
    start_           = -1;
    end_             = -1;
    min_offset_      = 0;
    reuse_first_aln_ = false;
    cram_done_       = true;
    return false;
  }
}

// Only inspect already decoded records in this slice. The first record
// and the one past end_ still go through the original HTSlib iterator so
// the cursor used by the next SetRegion call is preserved.
void BamCramReader::SkipDiscarded(const CandidateWindow& window){
  if (!in_->is_cram || !min_offset_) return;
  auto fd = in_->fp.cram;
  if (!fd->ctr || !fd->ctr->slice) return;
  auto s = fd->ctr->slice;
  while (s->curr_rec < s->max_rec){
    const auto& r = s->crecs[s->curr_rec];
    const int32_t pos = r.apos-1;
    if (r.ref_id != fd->range.refid || r.apos > fd->range.end || pos > end_+1) break;
    // On one mapped M operation, bam_endpos is exactly pos + op length.
    // Leave every other CIGAR (including CG expansion) to sam_itr_next.
    if (r.ncigar != 1 || (r.flags & BAM_FUNMAP)) break;
    const uint32_t op = s->cigar[r.cigar];
    if (bam_cigar_op(op) != BAM_CMATCH) break;
    if (!window.discard(r.flags, pos, pos+bam_cigar_oplen(op), r.mate_pos-1, r.len)) break;
    consumed_end_ = std::max(consumed_end_, r.aend);
    ++s->curr_rec;
  }
}

bool BamCramReader::GetNextAlignment(BamAlignment& aln){
  if (iter_ == NULL) return false;
  if (cram_done_)    return false;

  if (reuse_first_aln_){
    reuse_first_aln_ = false;
    aln = first_aln_;
    return true;
  }

  int ret = sam_itr_next(in_, iter_, aln.b_);
  if (ret >= 0 && in_->is_cram){
    auto slice = in_->fp.cram->ctr->slice;
    consumed_end_ = std::max(consumed_end_, slice->crecs[slice->curr_rec-1].aend);
  }
  if ((ret < 0) || aln.b_->core.pos > end_+1){
    if (ret < -1)
      printErrorAndDie("Invalid record encountered in " + path_ + ". Please ensure the BAM/CRAM is not truncated and is properly formatted");

    if (in_->is_cram){
      // Don't destroy the iterator, as we may want to reuse it later
      cram_done_ = true;
      return false;
    }
    else {
      hts_itr_destroy(iter_);
      iter_ = NULL;
      return false;
    }
  }

  // Set up alignment instance variables
  aln.built_    = false;
  aln.file_     = path_;
  aln.ref_      = header_->ref_name(aln.b_->core.tid);
  aln.mate_ref_ = header_->ref_name(aln.b_->core.mtid);
  aln.length_   = aln.b_->core.l_qseq;
  aln.pos_      = aln.b_->core.pos;
  aln.end_pos_  = bam_endpos(aln.b_);

  if (min_offset_ == 0){
    if (in_->is_cram){
      assert(in_->fp.cram != NULL && in_->fp.cram->ctr != NULL);
      cram_container *ctr = in_->fp.cram->ctr;
      assert(ctr->slice != NULL and ctr->slice->curr_rec > 0);
      first_aln_  = aln;
      min_offset_ = ctr->slice->curr_rec - 1;
      if (min_offset_ == 0)
	min_offset_++;
    }
    else {
      first_aln_  = aln;
      min_offset_ = iter_->curr_off;
    }
  }

  return true;
}



bool BamCramMultiReader::SetRegion(const std::string& chrom, int32_t start, int32_t end, int32_t next_start){
  next_start_ = next_start;
  aln_heap_.clear();
  chrom_ = chrom;
  start_ = start;
  end_   = end;
  if (merge_type_ == ORDER_ALNS_BY_POSITION){
    for (int32_t reader_index = 0; reader_index < bam_readers_.size(); reader_index++){
      if (!bam_readers_[reader_index]->SetRegion(chrom, start, end))
	return false;
      if (bam_readers_[reader_index]->GetNextAlignment(cached_alns_[reader_index]))
	aln_heap_.push_back(std::pair<int32_t, int32_t>(-cached_alns_[reader_index].Position(), reader_index));
    }
  }
  else if (merge_type_ == ORDER_ALNS_BY_FILE){
    // File order is already a total order. Open regions lazily and retain
    // the existing one-record lookahead, including on early termination.
    next_file_ = 0;
    buffered_ = false;
    return true;
  }
  else
    printErrorAndDie("Invalid merge order in SetRegion()");
  std::make_heap(aln_heap_.begin(), aln_heap_.end());
  return true;
}

bool BamCramMultiReader::GetNextAlignment(BamAlignment& aln, const CandidateWindow* window){
  if (merge_type_ == ORDER_ALNS_BY_FILE){
    while (next_file_ < bam_readers_.size()){
      auto reader = bam_readers_[next_file_];
      auto& record = cached_alns_[next_file_];
      if (!buffered_){
        if (!reader->SetRegion(chrom_, start_, end_)){
          ++next_file_;
          return false;
        }
        if (!reader->GetNextAlignment(record)){
          reader->FinishRegion(next_start_);
          ++next_file_;
          continue;
        }
      }
      const bool reject = window && window->discard(record);
      if (reject) reader->SkipDiscarded(*window);
      else aln.take_record(record);
      buffered_ = reader->GetNextAlignment(record);
      if (!buffered_){
        reader->FinishRegion(next_start_);
        ++next_file_;
      }
      if (!reject) return true;
    }
    return false;
  }

  if (aln_heap_.empty())
    return false;
  std::pop_heap(aln_heap_.begin(), aln_heap_.end());
  int32_t reader_index = aln_heap_.back().second;
  aln_heap_.pop_back();

  // Assign optimal alignment to provided reference
  aln = cached_alns_[reader_index];

  // Add reader's next alignment to the cache
  if (bam_readers_[reader_index]->GetNextAlignment(cached_alns_[reader_index])){
    aln_heap_.push_back(std::pair<int32_t, int32_t>(-cached_alns_[reader_index].Position(), reader_index));
    std::push_heap(aln_heap_.begin(), aln_heap_.end());
  }
  return true;
}


void compare_bam_headers(const BamHeader* hdr_a, const BamHeader* hdr_b, const std::string& file_a, const std::string& file_b){
  std::stringstream error_msg;
  if (hdr_a->num_seqs() != hdr_b->num_seqs()){
    error_msg << "BAM header mismatch issue. BAM headers for files " << file_a << " and " << file_b << " must have the same number of reference sequences";
    printErrorAndDie(error_msg.str());
  }

  for (int32_t i = 0; i < hdr_a->num_seqs(); ++i){
    if (hdr_a->ref_name(i).compare(hdr_b->ref_name(i)) != 0){
      error_msg << "BAM header mismatch issue. Order of reference sequences in BAM headers for files " << file_a << " and " << file_b << " must match";
      printErrorAndDie(error_msg.str());
    }
    if (hdr_a->ref_length(i) != hdr_b->ref_length(i)){
      error_msg << "BAM header mismatch issue. Length of reference sequences in BAM headers for files " << file_a << " and " << file_b << " must match";
      printErrorAndDie(error_msg.str());
    }
  }
}


void BamAlignment::TrimAlignment(int32_t min_read_start, int32_t max_read_stop, char min_base_qual){
  if (!built_)
    ExtractSequenceFields();
  assert(bases_.size() == qualities_.size());

  int ltrim = 0;
  int32_t start_pos = pos_;
  while ((start_pos < min_read_start) && cigar_ops_.size() > 0){
    // Check if we should stop trimming b/c the quality score is above the threshold
    bool qual_above_thresh = false;
    switch (cigar_ops_.front().Type){
    case 'M': case '=': case 'X': case 'I': case 'S':
      qual_above_thresh = (qualities_[ltrim] > min_base_qual);
      break;
    case 'D': case 'H':
      break;
    default:
      printErrorAndDie("Invalid CIGAR option encountered in trimAlignment");
      break;
    }
    if (qual_above_thresh)
      break;

    switch(cigar_ops_.front().Type){
    case 'M': case '=': case 'X':
      ltrim++;
      start_pos++;
      break;
    case 'D':
      start_pos++;
      break;
    case 'I': case 'S':
      ltrim++;
      break;
    case 'H':
      break;
    default:
      printErrorAndDie("Invalid CIGAR option encountered in TrimAlignment");
      break;
    }
    if (cigar_ops_.front().Length == 1)
      cigar_ops_.erase(cigar_ops_.begin(), cigar_ops_.begin()+1);
    else
      cigar_ops_.front().Length--;
  }

  int rtrim = 0, qual_string_len = qualities_.size()-1;
  int32_t end_pos = end_pos_;
  while ((end_pos > max_read_stop) && cigar_ops_.size() > 0){
    // Check if we should stop trimming b/c the quality score is above the threshold
    bool qual_above_thresh = false;
    switch(cigar_ops_.back().Type){
    case 'M': case '=': case 'X': case 'I': case 'S':
      qual_above_thresh = (qualities_[qual_string_len-rtrim] > min_base_qual);
      break;
    case 'D': case 'H':
      break;
    default:
      printErrorAndDie("Invalid CIGAR option encountered in TrimAlignment");
      break;
    }
    if (qual_above_thresh)
      break;

    switch(cigar_ops_.back().Type){
    case 'M': case '=': case 'X':
      rtrim++;
      end_pos--;
      break;
    case 'D':
      end_pos--;
      break;
    case 'I': case 'S':
      rtrim++;
      break;
    case 'H':
      break;
    default:
      printErrorAndDie("Invalid CIGAR option encountered in trimAlignment");
      break;
    }
    if (cigar_ops_.back().Length == 1)
      cigar_ops_.pop_back();
    else
      cigar_ops_.back().Length--;
  }

  assert(ltrim+rtrim <= bases_.size());
  bases_     = bases_.substr(ltrim, bases_.size()-ltrim-rtrim);
  qualities_ = qualities_.substr(ltrim, qualities_.size()-ltrim-rtrim);
  length_   -= (ltrim + rtrim);
  pos_       = start_pos;
  end_pos_   = end_pos;
}

void BamAlignment::TrimLowQualityEnds(char min_base_qual){
  return TrimAlignment(end_pos_+1, pos_-1, min_base_qual);
}

void BamAlignment::TrimNumBases(int left_trim, int right_trim){
  if (!built_)
    ExtractSequenceFields();
  assert(bases_.size() == qualities_.size());
  assert(left_trim+right_trim <= bases_.size());

  int rem_ltrim     = left_trim;
  int32_t start_pos = pos_;
  while (cigar_ops_.size() > 0 && (rem_ltrim > 0 || (cigar_ops_.front().Type == 'D'))){
    switch(cigar_ops_.front().Type){
    case 'M': case '=': case 'X':
      rem_ltrim--;
      start_pos++;
      break;
    case 'D':
      start_pos++;
      break;
    case 'I': case 'S':
      rem_ltrim--;
      break;
    case 'H':
      break;
    default:
      printErrorAndDie("Invalid CIGAR option encountered in TrimAlignment");
      break;
    }
    if (cigar_ops_.front().Length == 1)
      cigar_ops_.erase(cigar_ops_.begin(), cigar_ops_.begin()+1);
    else
      cigar_ops_.front().Length--;
  }

  int rem_rtrim   = right_trim;
  int32_t end_pos = end_pos_;
  while (cigar_ops_.size() > 0 && (rem_rtrim > 0 || (cigar_ops_.back().Type == 'D'))){
    switch(cigar_ops_.back().Type){
    case 'M': case '=': case 'X':
      rem_rtrim--;
      end_pos--;
      break;
    case 'D':
      end_pos--;
      break;
    case 'I': case 'S':
      rem_rtrim--;
      break;
    case 'H':
      break;
    default:
      printErrorAndDie("Invalid CIGAR option encountered in trimAlignment");
      break;
    }
    if (cigar_ops_.back().Length == 1)
      cigar_ops_.pop_back();
    else
      cigar_ops_.back().Length--;
  }

  assert(rem_ltrim == 0 && rem_rtrim == 0);
  bases_     = bases_.substr(left_trim, bases_.size()-left_trim-right_trim);
  qualities_ = qualities_.substr(left_trim, qualities_.size()-left_trim-right_trim);
  length_   -= (left_trim + right_trim);
  pos_       = start_pos;
  end_pos_   = end_pos;
}
