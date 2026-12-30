#ifndef TESTS_STUBS_NPU_CIX_NOE_STANDARD_API_H
#define TESTS_STUBS_NPU_CIX_NOE_STANDARD_API_H

#include <cstdint>

// Minimal test-only CIX NOE API types for offline x86_64 unit testing of yolov5.cpp.
typedef struct context_handler context_handler_t;

typedef enum {
  NOE_STATUS_SUCCESS = 0,
  NOE_STATUS_ERROR = 1,
} noe_status_t;

typedef enum {
  NOE_TENSOR_TYPE_INPUT = 0,
  NOE_TENSOR_TYPE_OUTPUT = 1,
} noe_tensor_type_t;

typedef enum {
  NOE_DATA_TYPE_BOOL = 0,
  NOE_DATA_TYPE_S8 = 1,
  NOE_DATA_TYPE_U8 = 2,
  NOE_DATA_TYPE_S16 = 3,
  NOE_DATA_TYPE_U16 = 4,
  NOE_DATA_TYPE_S32 = 5,
  NOE_DATA_TYPE_U32 = 6,
  NOE_DATA_TYPE_F16 = 7,
  NOE_DATA_TYPE_BF16 = 8,
  NOE_DATA_TYPE_F32 = 9,
} noe_data_type_t;

typedef struct {
  uint32_t id;
  uint32_t size;
  float scale;
  int32_t zero_point;
  noe_data_type_t data_type;
} tensor_desc_t;

#endif  // TESTS_STUBS_NPU_CIX_NOE_STANDARD_API_H
