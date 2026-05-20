#!/bin/bash
# Multi-turn conversation test on llama.cpp F16
# Uses Qwen3.6 chat template format
MODEL="/data16t/Qwen3.6-27B-F16.gguf"
CLI="/data16t/llama.cpp/build/bin/llama-cli"

echo "=========================================="
echo "  llama.cpp F16 多轮对话测试"
echo "=========================================="

# Turn 1: code task
echo ""
echo "=== Turn 1: 质数判断函数 ==="
$CLI -m $MODEL \
  -p '<|im_start|>user
写一个Python函数判断一个数是否是质数，包含注释。<|im_end|>
<|im_start|>assistant
' \
  -n 400 --temp 0.7 --n-gpu-layers all -st --no-display-prompt 2>&1

# Turn 2: follow-up optimization
echo ""
echo "=== Turn 2: 优化建议 ==="
$CLI -m $MODEL \
  -p '<|im_start|>user
写一个Python函数判断一个数是否是质数，包含注释。<|im_end|>
<|im_start|>assistant
def is_prime(n):
    """判断一个数是否是质数"""
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True<|im_end|>
<|im_start|>user
请优化上面的质数函数，使用6k±1优化方法，并添加单元测试。<|im_end|>
<|im_start|>assistant
' \
  -n 600 --temp 0.7 --n-gpu-layers all -st --no-display-prompt 2>&1

# Turn 3: summary
echo ""
echo "=== Turn 3: 总结 ==="
$CLI -m $MODEL \
  -p '<|im_start|>user
写一个Python函数判断一个数是否是质数，包含注释。<|im_end|>
<|im_start|>assistant
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True<|im_end|>
<|im_start|>user
请优化上面的质数函数，使用6k±1优化方法，并添加单元测试。<|im_end|>
<|im_start|>assistant
def is_prime_optimized(n):
    if n < 2: return False
    if n in (2, 3): return True
    if n % 2 == 0 or n % 3 == 0: return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True

import unittest
class TestIsPrime(unittest.TestCase):
    def test_primes(self):
        for p in [2,3,5,7,11,13,17,19,23,29,97]:
            self.assertTrue(is_prime_optimized(p))
    def test_non_primes(self):
        for np in [0,1,4,6,8,9,10,15,21,100]:
            self.assertFalse(is_prime_optimized(np))

if __name__ == "__main__":
    unittest.main()<|im_end|>
<|im_start|>user
总结一下我们刚才讨论的内容。<|im_end|>
<|im_start|>assistant
' \
  -n 300 --temp 0.7 --n-gpu-layers all -st --no-display-prompt 2>&1

echo ""
echo "=========================================="
echo "  F16 多轮对话测试完成"
echo "=========================================="
