#!/bin/bash
# Multi-turn conversation test on F16
/data16t/llama.cpp/build/bin/llama-cli \
  -m /data16t/Qwen3.6-27B-F16.gguf \
  -p '<|im_start|>system
You are a helpful coding assistant.<|im_end|>
<|im_start|>user
写一个Python函数判断一个数是否是质数。<|im_end|>
<|im_start|>assistant
' \
  -n 512 --temp 0.7 --n-gpu-layers all -st 2>&1
