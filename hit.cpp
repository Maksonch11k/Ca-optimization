#include "hit.h"

static const float range[6] = {0.0f, 2.0f, -1.0f, 1.0f, -1.0f, 1.0f};

bool hit_test(float x, float y, float z) {
    float a = 2.0f;
    if (x < 0.0f || x > a) return false;
    float lhs = a * a * (y * y + z * z);
    float rhs = x * x * x * (a - x);
    return lhs <= rhs;
}

const float* get_axis_range() {
    return range;
}