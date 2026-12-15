import numpy as np

# 1. One-dimensional array
arr1 = np.array([10, 20, 30, 40, 50])
print("1D Array:", arr1)
print("1D Shape:", arr1.shape)

# 2. Two-dimensional array
arr2 = np.array([[1, 2, 3], [4, 5, 6]])
print("\n2D Array:\n", arr2)
print("2D Shape:", arr2.shape)

# 3. Three-dimensional array
arr3 = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

print("\n3D Array:\n", arr3)
print("3D Shape:", arr3.shape)

# 4. Vectorised operations
numbers = np.array([10, 20, 30, 40])

print("\nAddition:", numbers + 5)
print("Multiplication:", numbers * 2)
print("Square:", numbers ** 2)

# 5. Broadcasting
a = np.array([1, 2, 3])
print("\nBroadcasting:", a + 10)

# 6. Matrix multiplication
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print("\nMatrix Multiplication:\n", A @ B)

# 7. Statistics
data = np.array([10, 20, 30, 40, 50])

print("\nMean:", np.mean(data))
print("Standard Deviation:", np.std(data))