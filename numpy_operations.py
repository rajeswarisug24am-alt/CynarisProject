import numpy as np

print("===== 1. BROADCASTING =====")

# Broadcasting example
arr = np.array([10, 20, 30, 40])
result = arr + 5

print("Original Array:", arr)
print("After Adding 5:", result)


print("\n===== 2. VECTORIZED OPERATIONS =====")

# Vectorized operations
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])

addition = a + b
multiplication = a * b
square = a ** 2

print("Array A:", a)
print("Array B:", b)
print("Addition:", addition)
print("Multiplication:", multiplication)
print("Square of A:", square)


print("\n===== 3. MATRIX MULTIPLICATION =====")

# Matrix multiplication
matrix_A = np.array([
    [1, 2],
    [3, 4]
])

matrix_B = np.array([
    [5, 6],
    [7, 8]
])

result_matrix = np.matmul(matrix_A, matrix_B)

print("Matrix A:")
print(matrix_A)

print("Matrix B:")
print(matrix_B)

print("Matrix Multiplication Result:")
print(result_matrix)


print("\n===== TASK COMPLETED =====")