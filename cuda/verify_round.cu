#define VERIFY_OP_NAME round
#define VERIFY_EXPR(x) nearbyintf(x)
#include "verify_unary_math.cuh"
