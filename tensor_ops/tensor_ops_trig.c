#include "internal/trig.h"

void init_cos_lut(void) {
    pthread_mutex_lock(&cos_lut_mutex);
    if (!cos_lut_initialized) {

        for (int i = 0; i <= COS_LUT_SIZE; i++) {

            double x = (double)i * TWO_PI / COS_LUT_SIZE;
            double sign = 1.0;

            if (x > PI) {
                x = TWO_PI - x;
            }

            if (x > HALF_PI) {
                x = PI - x;
                sign = -1.0;
            }

            double x2 = x * x;
            double result;

            if (x < 0.785398163397448) {

                result = 1.0 + x2 * (-0.5 + x2 * (0.04166666666666666 +
                         x2 * (-0.001388888888888889 + x2 * 0.000024801587301587302)));
            } else {

                double t = HALF_PI - x;
                double t2 = t * t;
                result = t * (1.0 + t2 * (-0.16666666666666666 +
                         t2 * (0.008333333333333333 + t2 * (-0.0001984126984126984 +
                         t2 * 0.0000027557319223985893))));
            }

            cos_lut[i] = sign * result;
        }
        __sync_synchronize();

        cos_lut_initialized = 1;
    }

    pthread_mutex_unlock(&cos_lut_mutex);
}

void cos_forward(const Tensor* input, Tensor* output) {

    if (!input || !output || !input->data || !output->data || input->size != output->size) {
        return;
    }

    size_t n = input->size;
    if (n == 0) return;
    if (input->dtype == DTYPE_FLOAT32 && output->dtype == DTYPE_FLOAT32) {
        const float* __restrict in_p = (const float*)input->data;
        float* __restrict out_p = (float*)output->data;
        #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
        for (size_t i = 0; i < n; i++) {
            out_p[i] = cosf(in_p[i]);
        }
        return;
    }
    #pragma omp parallel for if(n >= TENSOR_OMP_THRESHOLD)
    for (size_t i = 0; i < n; i++) {
        double val = get_value_as_double(input, i);
        set_tensor_value_from_float(output, i, cos(val));
    }
}
