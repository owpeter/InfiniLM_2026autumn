#include "ix5_pactive_160128_4/ix5_pactive_160128_4.h"
#include "ix5_pactive_320256_8/ix5_pactive_320256_8.h"
#include "ix5_pactive_640256_8/ix5_pactive_640256_8.h"
#include "ix5_pdown_640256_8/ix5_pdown_640256_8.h"
#include "ix5_pgate_160032_4/ix5_pgate_160032_4.h"
#include "ix5_pgate_320032_4/ix5_pgate_320032_4.h"
#include "ix4_down_m16t64w2/ix4_down_m16t64w2.h"
#include "ix4_down_m16t128w4/ix4_down_m16t128w4.h"
#include "ix4_down_m32t64w2/ix4_down_m32t64w2.h"
#include "ix4_down_m32t128w4/ix4_down_m32t128w4.h"
#include "ix4_down_m64t64w4/ix4_down_m64t64w4.h"
#include "ix4_down_m64t128w4/ix4_down_m64t128w4.h"
#include "ix4_gate_m16t32w2/ix4_gate_m16t32w2.h"
#include "ix4_gate_m16t64w4/ix4_gate_m16t64w4.h"
#include "ix4_gate_m32t32w2/ix4_gate_m32t32w2.h"
#include "ix4_gate_m32t64w4/ix4_gate_m32t64w4.h"
#include "ix4_gate_m64t32w4/ix4_gate_m64t32w4.h"
#include "ix4_gate_m64t64w4/ix4_gate_m64t64w4.h"
#include "ix4_sum_m1t256w1/ix4_sum_m1t256w1.h"
#include "ix4_sum_m1t512w2/ix4_sum_m1t512w2.h"
static const Plan choices[] = {
    {"m16k64n64s256", 16, launch_ix4_gate_m16t64w4, launch_ix4_down_m16t64w2, launch_ix4_sum_m1t256w1},
    {"m16k64n64s512", 16, launch_ix4_gate_m16t64w4, launch_ix4_down_m16t64w2, launch_ix4_sum_m1t512w2},
    {"m16k64n128s256", 16, launch_ix4_gate_m16t64w4, launch_ix4_down_m16t128w4, launch_ix4_sum_m1t256w1},
    {"m16k64n128s512", 16, launch_ix4_gate_m16t64w4, launch_ix4_down_m16t128w4, launch_ix4_sum_m1t512w2},
    {"m16k32n64s256", 16, launch_ix4_gate_m16t32w2, launch_ix4_down_m16t64w2, launch_ix4_sum_m1t256w1},
    {"m16k32n64s512", 16, launch_ix4_gate_m16t32w2, launch_ix4_down_m16t64w2, launch_ix4_sum_m1t512w2},
    {"m16k32n128s256", 16, launch_ix4_gate_m16t32w2, launch_ix4_down_m16t128w4, launch_ix4_sum_m1t256w1},
    {"m16k32n128s512", 16, launch_ix4_gate_m16t32w2, launch_ix4_down_m16t128w4, launch_ix4_sum_m1t512w2},
    {"m32k64n64s256", 32, launch_ix4_gate_m32t64w4, launch_ix4_down_m32t64w2, launch_ix4_sum_m1t256w1},
    {"m32k64n64s512", 32, launch_ix4_gate_m32t64w4, launch_ix4_down_m32t64w2, launch_ix4_sum_m1t512w2},
    {"m32k64n128s256", 32, launch_ix4_gate_m32t64w4, launch_ix4_down_m32t128w4, launch_ix4_sum_m1t256w1},
    {"m32k64n128s512", 32, launch_ix4_gate_m32t64w4, launch_ix4_down_m32t128w4, launch_ix4_sum_m1t512w2},
    {"m32k32n64s256", 32, launch_ix4_gate_m32t32w2, launch_ix4_down_m32t64w2, launch_ix4_sum_m1t256w1},
    {"m32k32n64s512", 32, launch_ix4_gate_m32t32w2, launch_ix4_down_m32t64w2, launch_ix4_sum_m1t512w2},
    {"m32k32n128s256", 32, launch_ix4_gate_m32t32w2, launch_ix4_down_m32t128w4, launch_ix4_sum_m1t256w1},
    {"m32k32n128s512", 32, launch_ix4_gate_m32t32w2, launch_ix4_down_m32t128w4, launch_ix4_sum_m1t512w2},
    {"m64k64n64s256", 64, launch_ix4_gate_m64t64w4, launch_ix4_down_m64t64w4, launch_ix4_sum_m1t256w1},
    {"m64k64n64s512", 64, launch_ix4_gate_m64t64w4, launch_ix4_down_m64t64w4, launch_ix4_sum_m1t512w2},
    {"m64k64n128s256", 64, launch_ix4_gate_m64t64w4, launch_ix4_down_m64t128w4, launch_ix4_sum_m1t256w1},
    {"m64k64n128s512", 64, launch_ix4_gate_m64t64w4, launch_ix4_down_m64t128w4, launch_ix4_sum_m1t512w2},
    {"m64k32n64s256", 64, launch_ix4_gate_m64t32w4, launch_ix4_down_m64t64w4, launch_ix4_sum_m1t256w1},
    {"m64k32n64s512", 64, launch_ix4_gate_m64t32w4, launch_ix4_down_m64t64w4, launch_ix4_sum_m1t512w2},
    {"m64k32n128s256", 64, launch_ix4_gate_m64t32w4, launch_ix4_down_m64t128w4, launch_ix4_sum_m1t256w1},
    {"m64k32n128s512", 64, launch_ix4_gate_m64t32w4, launch_ix4_down_m64t128w4, launch_ix4_sum_m1t512w2},

    {"m16ki0a0", 16, launch_ix5_pgate_160032_4, launch_ix4_down_m16t128w4, launch_ix4_sum_m1t256w1},
    {"m16ki1a128", 16, launch_ix5_pgate_160032_4, nullptr, launch_ix4_sum_m1t256w1, launch_ix5_pactive_160128_4, 128},
    {"m32ki2a0", 32, launch_ix5_pgate_320032_4, launch_ix4_down_m32t128w4, launch_ix4_sum_m1t256w1},
    {"m32ki3a256", 32, launch_ix5_pgate_320032_4, nullptr, launch_ix4_sum_m1t256w1, launch_ix5_pactive_320256_8, 256},
    {"m64ki4a0", 64, launch_ix4_gate_m64t32w4, launch_ix5_pdown_640256_8, launch_ix4_sum_m1t512w2},
    {"m64ki5a256", 64, launch_ix4_gate_m64t32w4, nullptr, launch_ix4_sum_m1t512w2, launch_ix5_pactive_640256_8, 256},
};
