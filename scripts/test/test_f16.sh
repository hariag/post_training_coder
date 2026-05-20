#!/bin/bash
/data16t/llama.cpp/build/bin/llama-cli \
  -m /data16t/Qwen3.6-27B-F16.gguf \
  -p '你好，请用中文介绍一下你自己，并写一个Python函数计算斐波那契数列。' \
  -n 512 --temp 0.7 --n-gpu-layers all -st 2>&1
