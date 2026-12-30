#include "pcr_duplicates.h"

#include <algorithm>
#include <assert.h>
#include <iostream>
#include <string>

std::string get_library(const BamAlignment& aln, const std::map<std::string, std::string>& rg_to_library){
  std::string rg;
  if (!aln.GetStringTag("RG", rg))
    printErrorAndDie("Failed to retrieve BAM alignment's RG tag");
  auto iter = rg_to_library.find(aln.Filename() + rg);
  if (iter == rg_to_library.end())
    printErrorAndDie("No library found for read group " + rg + " in BAM file headers");
  return iter->second;
}

void remove_pcr_duplicates(const BaseQuality& base_quality, bool use_bam_rgs,
			   const std::map<std::string, std::string>& rg_to_library,
			   std::vector< std::vector<BamAlignment> >& paired_strs_by_rg,
			   std::vector< std::vector<BamAlignment> >& mate_pairs_by_rg,
			   std::vector< std::vector<BamAlignment> >& unpaired_strs_by_rg, std::ostream& logger){
  int32_t dup_count = 0;
  assert(paired_strs_by_rg.size() == mate_pairs_by_rg.size() && paired_strs_by_rg.size() == unpaired_strs_by_rg.size());
  for (size_t i = 0; i < paired_strs_by_rg.size(); i++){
    assert(paired_strs_by_rg[i].size() == mate_pairs_by_rg[i].size());

    std::vector<ReadPair> read_pairs;
    for (size_t j = 0; j < paired_strs_by_rg[i].size(); j++){
      std::string library = use_bam_rgs ? get_library(paired_strs_by_rg[i][j], rg_to_library): rg_to_library.find(paired_strs_by_rg[i][j].Filename())->second;
      read_pairs.push_back(ReadPair(paired_strs_by_rg[i][j], mate_pairs_by_rg[i][j], library));
    }
    for (size_t j = 0; j < unpaired_strs_by_rg[i].size(); j++){
      std::string library = use_bam_rgs ? get_library(unpaired_strs_by_rg[i][j], rg_to_library): rg_to_library.find(unpaired_strs_by_rg[i][j].Filename())->second;
      read_pairs.push_back(ReadPair(unpaired_strs_by_rg[i][j], library));
    }
    std::sort(read_pairs.begin(), read_pairs.end());

    paired_strs_by_rg[i].clear();
    mate_pairs_by_rg[i].clear();
    unpaired_strs_by_rg[i].clear();
    if (read_pairs.size() == 0)
      continue;

    // A shared name alone does not identify reciprocal reads: primary and
    // supplementary alignments may share both the name and start positions.
    auto save_best_pair = [&](size_t begin, size_t end, size_t best){
      if (read_pairs[best].single_ended()){
        unpaired_strs_by_rg[i].push_back(read_pairs[best].aln_one());
        return;
      }
      paired_strs_by_rg[i].push_back(read_pairs[best].aln_one());
      mate_pairs_by_rg[i].push_back(read_pairs[best].aln_two());
      for (size_t k = begin; k < end; ++k){
        if (k != best && read_pairs[k].reverse_of(read_pairs[best])){
          // Restore the STR alignment that passed filtering, with its own PF tag.
          paired_strs_by_rg[i].push_back(read_pairs[k].aln_one());
          mate_pairs_by_rg[i].push_back(read_pairs[best].aln_one());
          dup_count--;
          break;
        }
      }
    };
    size_t group_begin = 0, best_index = 0;
    for (size_t j = 1; j < read_pairs.size(); j++){
      if (read_pairs[j].duplicate(read_pairs[best_index])){
        dup_count++;
        if (base_quality.sum_log_prob_correct(read_pairs[j].aln_one().Qualities()) >
            base_quality.sum_log_prob_correct(read_pairs[best_index].aln_one().Qualities()))
          best_index = j;
      }
      else {
        save_best_pair(group_begin, j, best_index);
        group_begin = best_index = j;
      }
    }
    save_best_pair(group_begin, read_pairs.size(), best_index);
  }

  logger << "Removed " << dup_count << " sets of PCR duplicate reads" << std::endl;
}
