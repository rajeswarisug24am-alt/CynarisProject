import numpy as np

# 1D Array
arr1 = np.array([10, 20, 30, 40, 50])

# 2D Array
arr2 = np.array([[1, 2, 3],
                 [4, 5, 6]])

# 3D Array
arr3 = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

# Print shapes
print("1D Array Shape:", arr1.shape)
print("2D Array Shape:", arr2.shape)
print("3D Array Shape:", arr3.shape)
print("\n1D Array:")
print(arr1)

print("\n2D Array:")
print(arr2)

print("\n3D Array:")
print(arr3)