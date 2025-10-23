class Matrix:
    def __init__(self, number_of_rows: int, number_of_columns: int, value_list=None):
        self.number_of_rows = number_of_rows
        self.number_of_columns = number_of_columns
        
        # Initialize empty matrix
        self.mtx = [[0 for _ in range(number_of_columns)] for _ in range(number_of_rows)]

        # If value_list is provided, load it
        if value_list:
            if len(value_list) == number_of_rows and all(len(row) == number_of_columns for row in value_list):
                self.mtx = [row[:] for row in value_list]
            else:
                raise ValueError("Value list dimensions do not match matrix size.")

    def __repr__(self):
        s = ""
        for row in self.mtx:
            s += " ".join([f"{x:6.2f}" for x in row]) + "\n"
        return s.strip()

    def __len__(self):
        return self.number_of_rows * self.number_of_columns
    
    def shape(self):
        return (self.number_of_rows, self.number_of_columns)

    def print_matrix(self):
        for row in self.mtx:
            for val in row:
                print(f"| {val} |", end=" ")
            print()

    # ─── Basic Matrix Operations ──────────────────────────────
    def __add__(self, other):
        if self.shape() != other.shape():
            raise ValueError("Matrices must have the same dimensions for addition.")
        result = [
            [self.mtx[i][j] + other.mtx[i][j] for j in range(self.number_of_columns)]
            for i in range(self.number_of_rows)
        ]
        return Matrix(self.number_of_rows, self.number_of_columns, result)

    def __sub__(self, other):
        if self.shape() != other.shape():
            raise ValueError("Matrices must have the same dimensions for subtraction.")
        result = [
            [self.mtx[i][j] - other.mtx[i][j] for j in range(self.number_of_columns)]
            for i in range(self.number_of_rows)
        ]
        return Matrix(self.number_of_rows, self.number_of_columns, result)

    def __mul__(self, other):
        # Scalar multiplication
        if isinstance(other, (int, float)):
            result = [
                [self.mtx[i][j] * other for j in range(self.number_of_columns)]
                for i in range(self.number_of_rows)
            ]
            return Matrix(self.number_of_rows, self.number_of_columns, result)

        # Matrix multiplication
        if isinstance(other, Matrix):
            if self.number_of_columns != other.number_of_rows:
                raise ValueError("Matrix multiplication dimension mismatch.")
            result = [
                [sum(self.mtx[i][k] * other.mtx[k][j] for k in range(self.number_of_columns))
                 for j in range(other.number_of_columns)]
                for i in range(self.number_of_rows)
            ]
            return Matrix(self.number_of_rows, other.number_of_columns, result)
        raise TypeError("Unsupported operand for *: must be int, float, or Matrix.")

    def transpose(self):
        transposed = [[self.mtx[j][i] for j in range(self.number_of_rows)] for i in range(self.number_of_columns)]
        return Matrix(self.number_of_columns, self.number_of_rows, transposed)

    def __eq__(self, other):
        if self.shape() != other.shape():
            return False
        return all(self.mtx[i][j] == other.mtx[i][j] for i in range(self.number_of_rows) for j in range(self.number_of_columns))

    # Optional: Determinant (for square matrices)
    def determinant(self):
        if self.number_of_rows != self.number_of_columns:
            raise ValueError("Determinant is only defined for square matrices.")
        return self._determinant_recursive(self.mtx)

    def _determinant_recursive(self, matrix):
        # Base case for 2x2 matrix
        if len(matrix) == 2:
            return matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]
        det = 0
        for c in range(len(matrix)):
            minor = [row[:c] + row[c+1:] for row in matrix[1:]]
            det += ((-1)**c) * matrix[0][c] * self._determinant_recursive(minor)
        return det
