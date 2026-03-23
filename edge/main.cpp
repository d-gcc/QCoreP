#include <cstdint>
#include <time.h>
#include "tinyengine_function.h"
#include "genModel.h"
#include "depthwise_kernel3x3_stride1_inplace_CHW_fpreq.c"
#include "depthwise_kernel3x3_stride2_inplace_CHW_fpreq.c"
#include "depthwise_kernel5x5_stride1_inplace_CHW_fpreq.c"
#include "depthwise_kernel7x7_stride1_inplace_CHW_fpreq.c"
#include "depthwise_kernel7x7_stride2_inplace_CHW_fpreq.c"
#include "common.c"
#include "mat_mul_kernels_fpreq.c"
#include "convolve_1x1_s8_fpreq.c"
#include "add_fpreq.c"
#include "convolve_s8_kernel3_inputch3_stride2_pad1_fpreq.c"
#include "avgpooling.c"
#include "bitFlip.c"
#include "genModel.c"

float labels[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
void train(int cls) {
  char buf[10000];
  char showbuf[10000];

  for (int i = 0; i < 10; i++) {
    if (i == cls) {
      labels[i] = 1.0f;
    } else
      labels[i] = 0.0f;
  }
  invoke(labels);
//  std::cout << labels << std::endl;
//  invoke_inf();
//  signed char *out_int8;
//  signed char *output = (signed char *)getOutput();
//  for (int i = 0; i < 10; i++)
//    out_int8[i] = output[i];
}

int main(void) {
  int label = 3;
  clock_t start = clock();
  train(label);
  clock_t end = clock();
  double cpuTimeUsed = ((double)(end - start));
  printf("Training: %.6f\n", cpuTimeUsed);

  clock_t startA = clock();
  invoke_inf();
  clock_t endA = clock();
  double cpuTimeUsedA = ((double)(endA - startA));
  printf("Inference: %.6f\n", cpuTimeUsedA);

  clock_t start2 = clock();
  invoke_bit_flip();
  clock_t end2 = clock();
  double cpuTimeUsed2 = ((double)(end2 - start2));
  printf("Bit-flipping: %.6f\n", cpuTimeUsed2);
}

