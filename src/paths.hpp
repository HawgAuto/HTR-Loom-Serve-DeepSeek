#pragma once
// Runtime path configuration (no machine-specific defaults).
//   DSV41_MODEL_DIR  (or HTR_MODEL_DIR)  : DeepSeek-V4.1 HTR-W1.1 model directory
//   DSV41_KERNEL_DIR (or HTR_KERNEL_DIR) : directory containing built *.hsaco files (default: "build")
#include <cstdlib>
#include <string>

namespace dsv41 {

inline std::string default_model_dir() {
  if (const char* e = std::getenv("DSV41_MODEL_DIR"); e && *e) return e;
  if (const char* e = std::getenv("HTR_MODEL_DIR"); e && *e) return e;
  return "";
}

inline std::string default_kernel_dir() {
  if (const char* e = std::getenv("DSV41_KERNEL_DIR"); e && *e) return e;
  if (const char* e = std::getenv("HTR_KERNEL_DIR"); e && *e) return e;
  return "build";
}

}  // namespace dsv41
