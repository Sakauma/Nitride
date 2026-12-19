#include "tensor_ops_internal.h"

ARG_OP_IMPL(argmax_forward, -INFINITY, >, TENSOR_COMPARE_GT)

ARG_OP_IMPL(argmin_forward, INFINITY, <, TENSOR_COMPARE_LT)

REDUCE_OP_IMPL(reduce_log_sum_forward, 0.0, acc += val, acc = log(acc))

void mean_forward(const Tensor** inputs, int num_inputs, Tensor* output) {
    if (!inputs || !output || num_inputs < 1) return;
    size_t size = output->size;

    _Pragma("omp parallel for")
    for (size_t i = 0; i < size; i++) {
        double sum = 0.0;
        for (int k = 0; k < num_inputs; k++) {
            sum += get_value_as_double(inputs[k], i);
        }
        set_tensor_value_from_float(output, i, sum / num_inputs);
    }
}
