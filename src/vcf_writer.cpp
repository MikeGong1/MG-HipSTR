#include "vcf_writer.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <fcntl.h>
#include <unistd.h>

bool VCFWriter::begin_locus(size_t index, const Region& region){
  if (!checkpoint_enabled()) return false;
  std::ostringstream key;
  key << index << "\t" << region.chrom() << "\t" << region.start()+1 << "\t"
      << region.stop() << "\t" << region.period() << "\t" << region.name();
  checkpoint_key_ = key.str();
  checkpoint_path_ = checkpoint_dir_ + "/" + std::to_string(index) + ".locus";
  locus_records_.clear();
  std::ifstream saved(checkpoint_path_.c_str());
  if (!saved.is_open()) return false;
  std::string key_line, status, record;
  if (!std::getline(saved, key_line) || key_line != checkpoint_key_ || !std::getline(saved, status))
    printErrorAndDie("Checkpoint does not match input locus: " + checkpoint_path_);
  while (std::getline(saved, record)){
    std::istringstream fields(record);
    std::string chrom;
    int32_t pos;
    if (!(fields >> chrom >> pos)) printErrorAndDie("Invalid checkpoint VCF record: " + checkpoint_path_);
    add_vcf_record(chrom, pos, record);
  }
  locus_records_.clear();
  return true;
}

void VCFWriter::commit_locus(const std::string& status){
  if (!checkpoint_enabled()) return;
  // Results and completion state share one atomic commit, independent of the VCF sorting/compression buffers.
  const std::string temporary = checkpoint_path_ + ".tmp";
  std::ofstream out(temporary.c_str(), std::ios::binary | std::ios::trunc);
  out << checkpoint_key_ << "\n" << (locus_records_.empty() ? status : "genotyped") << "\n" << locus_records_;
  out.close();
  if (!out) printErrorAndDie("Failed to write checkpoint: " + temporary);
  int fd = ::open(temporary.c_str(), O_RDONLY);
  if (fd < 0 || fsync(fd) != 0) printErrorAndDie("Failed to sync checkpoint: " + temporary);
  ::close(fd);
  if (std::rename(temporary.c_str(), checkpoint_path_.c_str()) != 0)
    printErrorAndDie("Failed to commit checkpoint: " + checkpoint_path_);
  fd = ::open(checkpoint_dir_.c_str(), O_RDONLY | O_DIRECTORY);
  if (fd < 0 || fsync(fd) != 0) printErrorAndDie("Failed to sync checkpoint directory: " + checkpoint_dir_);
  ::close(fd);
  locus_records_.clear();
}


bool tuple_comparator(RecordTuple* r1, RecordTuple* r2){
  return r1->pos() > r2->pos();
}

void VCFWriter::add_vcf_record(const std::string& chrom, int32_t record_pos, const std::string& record_text){
  if (!open_)
    printErrorAndDie("Cannot invoke add_vcf_record() on a non-open VCFWriter");

  if (checkpoint_enabled()) locus_records_ += record_text + "\n";

  // If we're changing chromosomes, output all the current records
  if (chrom.compare(chrom_) != 0){
    write_all_records();
    chrom_ = chrom;
  }
  else {
    // Output any existing records that definitely precede all future records
    while (!record_heap_.empty()){
      std::pop_heap(record_heap_.begin(), record_heap_.end(), tuple_comparator);
      RecordTuple* best = record_heap_.back(); record_heap_.pop_back();
      if (best->pos() < record_pos - MAX_RECORD_PAD){
	str_vcf_ << best->text() << std::endl;
	delete best;
      }
      else {
	record_heap_.push_back(best);
	std::push_heap(record_heap_.begin(), record_heap_.end(), tuple_comparator);
	break;
      }
    }
  }

  // Add the newest record to the heap
  record_heap_.push_back(new RecordTuple(record_pos, record_text));
  std::push_heap(record_heap_.begin(), record_heap_.end(), tuple_comparator);
}
