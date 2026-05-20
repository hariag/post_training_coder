#!/bin/bash
MODEL="/data16t/Qwen3.6-27B-Q4_K_M.gguf"
CLI="/data16t/llama.cpp/build/bin/llama-cli"

echo "=== llama.cpp Q4_K_M 多轮对话测试 ==="

echo "=== Turn 1: 二分查找 ==="
$CLI -m $MODEL \
  -p '<|im_start|>user
用Python写一个二分查找函数，包含注释。<|im_end|>
<|im_start|>assistant
' \
  -n 400 --temp 0.7 --n-gpu-layers all -st --no-display-prompt 2>&1

echo "=== Turn 2: 添加测试 ==="
$CLI -m $MODEL \
  -p '<|im_start|>user
用Python写一个二分查找函数，包含注释。<|im_end|>
<|im_start|>assistant
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1<|im_end|>
<|im_start|>user
给上面的二分查找函数添加单元测试。<|im_end|>
<|im_start|>assistant
' \
  -n 500 --temp 0.7 --n-gpu-layers all -st --no-display-prompt 2>&1

echo "=== Turn 3: 算法对比 ==="
$CLI -m $MODEL \
  -p '<|im_start|>user
用Python写一个二分查找函数，包含注释。<|im_end|>
<|im_start|>assistant
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1<|im_end|>
<|im_start|>user
给上面的二分查找函数添加单元测试。<|im_end|>
<|im_start|>assistant
import unittest
class TestBS(unittest.TestCase):
    def test_found(self):
        self.assertEqual(binary_search([1,3,5,7], 5), 2)
    def test_not_found(self):
        self.assertEqual(binary_search([1,3,5], 4), -1)
    def test_empty(self):
        self.assertEqual(binary_search([], 1), -1)
if __name__ == "__main__":
    unittest.main()<|im_end|>
<|im_start|>user
对比二分查找和线性查找的时间复杂度。<|im_end|>
<|im_start|>assistant
' \
  -n 400 --temp 0.7 --n-gpu-layers all -st --no-display-prompt 2>&1

echo "=== Q4 多轮测试完成 ==="
