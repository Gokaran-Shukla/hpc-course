/* ---------------- HPC Mastery test harness ---------------- */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int cm_pass_, cm_fail_, cm_rank_ = -1;
/* in MPI tests, call CM_RANK(rank) after MPI_Init so that results are labelled per process */
#define CM_RANK(r) (cm_rank_ = (r))
#define CM_REPORT_(ok, expr, fmt, ...) do { char cm_p_[32] = ""; \
    if (cm_rank_ >= 0) snprintf(cm_p_, sizeof cm_p_, "[rank %d] ", cm_rank_); \
    if (ok) { cm_pass_++; printf("\n@@CM:PASS@@%s%s\n", cm_p_, expr); } \
    else { cm_fail_++; printf("\n@@CM:FAIL@@%s%s@@" fmt "\n", cm_p_, expr, __VA_ARGS__); } fflush(stdout); } while (0)
#define CHECK(c) CM_REPORT_((c), #c, "%s", "condition is false")
#define CHECK_INT(a, b) do { long long a_ = (long long)(a), b_ = (long long)(b); \
    CM_REPORT_(a_ == b_, #a " == " #b, "got %lld, expected %lld", a_, b_); } while (0)
#define CHECK_DBL(a, b, tol) do { double a_ = (double)(a), b_ = (double)(b); \
    CM_REPORT_(fabs(a_ - b_) <= (tol), #a " == " #b, "got %.10g, expected %.10g", a_, b_); } while (0)
/* prints this process's summary; the page adds up the summaries of all processes */
#define CM_DONE() (printf("\n@@CM:END@@%d/%d\n", cm_pass_, cm_pass_ + cm_fail_), fflush(stdout), 0)
/* ---------------- end of harness ---------------- */
