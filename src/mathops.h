#ifndef MATH_OPS_H_
#define MATH_OPS_H_

#include <math.h>
#include <cstdint>
#include <algorithm>
#include <vector>

extern const double LOG_ONE_HALF;
extern const double TOLERANCE;
extern const double LOG_E_BASE_10;

void precompute_integer_logs();

// Keep the independent offset vectors live across integer log lookups.
extern double INT_LOGS[];
inline double int_log(int val){ return INT_LOGS[val]; }

double sum(const double* begin, const double* end);

double sum(const std::vector<double>& vals);

int sum (const std::vector<bool>& vals);

double log_sum_exp(const double* begin, const double* end);

double log_sum_exp(double log_v1, double log_v2);

double log_sum_exp(double log_v1, double log_v2, double log_v3);

double log_sum_exp(const std::vector<double>& log_vals);

void update_streaming_log_sum_exp(double log_val, double& max_val, double& total);

double finish_streaming_log_sum_exp(double max_val, double total);

// To accelerate logsumexp, ignore values if they're 1/1000th or less than the maximum value
const double LOG_THRESH = log(0.001);

double fast_log_sum_exp(double log_v1, double log_v2);

// Update one sample in read order. The caller supplies symmetric priors.
void add_haplotype_reads(double* matrix, size_t n, size_t reads, const double* likelihood,
                         const double* p1, const double* p2, const int* weights);
double fast_log_sum_exp(const std::vector<double>& log_vals);

#endif
