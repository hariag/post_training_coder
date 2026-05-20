#!/bin/bash
# Q4_K_M single-turn test
/data16t/llama.cpp/build/bin/llama-cli \
  -m /data16t/Qwen3.6-27B-Q4_K_M.gguf \
  -p '你好，请用中文介绍你自己，并写一个Python函数来反转一个字符串。' \
  -n 512 --temp 0.7 --n-gpu-layers all -st 2>&1
