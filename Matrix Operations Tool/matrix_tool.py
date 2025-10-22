from __future__ import annotations
import sys
import argparse
import numpy as np
from typing import Optional

def parse_matrix(text: str) -> np.ndarray:
    if text is None:
        raise ValueError("No text provided for matrix parsing")
    try:
        rows = [r.strip() for r in text.strip().split(";") if r.strip()]
        if not rows:
            raise ValueError("Empty matrix string")
        parsed = []
        for r in rows:
            parts = [p for p in r.replace(",", " ").split() if p]
            parsed.append([float(x) for x in parts])
        lengths = {len(r) for r in parsed}
        if len(lengths) != 1:
            raise ValueError("Rows have different lengths")
        return np.array(parsed, dtype=float)
    except Exception as e:
        raise ValueError(f"Could not parse matrix: {e}") from e

def safe_input(prompt: str = "") -> str:
    try:
        return input(prompt)
    except (OSError, EOFError) as e:
        raise RuntimeError("interactive_input_unavailable") from e

def pretty_print(mat: np.ndarray, label: Optional[str] = None) -> None:
    if label:
        print(f"\n--- {label} ({mat.shape[0]}x{mat.shape[1]}) ---")
    else:
        print(f"\n--- Matrix ({mat.shape[0]}x{mat.shape[1]}) ---")
    print(np.array2string(mat, precision=6, floatmode="fixed"))

def add_matrices(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if A.shape != B.shape:
        raise ValueError("Matrices must have same shape to add")
    return A + B

def sub_matrices(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if A.shape != B.shape:
        raise ValueError("Matrices must have same shape to subtract")
    return A - B

def mul_matrices(A: np.ndarray, B) -> np.ndarray:
    if np.isscalar(B):
        return A * B
    if not isinstance(B, np.ndarray):
        raise ValueError("Second operand must be a NumPy array or scalar")
    if A.shape[1] != B.shape[0]:
        raise ValueError("Inner dimensions must match for matrix multiplication")
    return A.dot(B)

def transpose_matrix(A: np.ndarray) -> np.ndarray:
    return A.T

def determinant(A: np.ndarray) -> float:
    if A.shape[0] != A.shape[1]:
        raise ValueError("Determinant is defined only for square matrices")
    return float(np.linalg.det(A))

def input_matrix_interactive(name: str = "A") -> np.ndarray:
    print(f"\nProvide matrix {name} in one of the following ways:")
    print("  1) Manual entry (e.g. 1 2 3; 4 5 6)")
    print("  2) Random matrix (give rows and cols and optional seed)")
    print("  3) Identity matrix (square)")
    print("  4) Cancel")
    choice = safe_input("Choose 1/2/3/4: ").strip()
    if choice == "1":
        txt = safe_input("Enter matrix rows separated by ';' (e.g. 1 2;3 4):\n")
        return parse_matrix(txt)
    elif choice == "2":
        r = int(safe_input("Rows: "))
        c = int(safe_input("Cols: "))
        seed = safe_input("Optional integer seed (press enter to skip): ").strip()
        if seed:
            seed = int(seed)
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()
        return rng.integers(low=0, high=10, size=(r, c)).astype(float)
    elif choice == "3":
        n = int(safe_input("Size n (n x n): "))
        return np.eye(n, dtype=float)
    else:
        raise KeyboardInterrupt

def main_menu() -> None:
    print("\n=== Matrix Operations Tool ===")
    print("Options:")
    print("  1) Create / input matrix A")
    print("  2) Create / input matrix B")
    print("  3) Show matrices")
    print("  4) Add A + B")
    print("  5) Subtract A - B")
    print("  6) Multiply A * B (matrix multiplication)")
    print("  7) Multiply A by scalar")
    print("  8) Transpose A or B")
    print("  9) Determinant of A or B")
    print("  0) Exit")

def interactive_loop() -> None:
    A: Optional[np.ndarray] = None
    B: Optional[np.ndarray] = None
    while True:
        main_menu()
        try:
            choice = safe_input("Select option: ").strip()
        except RuntimeError:
            raise
        try:
            if choice == "1":
                A = input_matrix_interactive("A")
                pretty_print(A, "Matrix A")
            elif choice == "2":
                B = input_matrix_interactive("B")
                pretty_print(B, "Matrix B")
            elif choice == "3":
                if A is not None:
                    pretty_print(A, "Matrix A")
                else:
                    print("Matrix A not defined")
                if B is not None:
                    pretty_print(B, "Matrix B")
                else:
                    print("Matrix B not defined")
            elif choice == "4":
                if A is None or B is None:
                    print("Both A and B must be defined")
                else:
                    C = add_matrices(A, B)
                    pretty_print(C, "A + B")
            elif choice == "5":
                if A is None or B is None:
                    print("Both A and B must be defined")
                else:
                    C = sub_matrices(A, B)
                    pretty_print(C, "A - B")
            elif choice == "6":
                if A is None or B is None:
                    print("Both A and B must be defined")
                else:
                    C = mul_matrices(A, B)
                    pretty_print(C, "A * B")
            elif choice == "7":
                if A is None:
                    print("Matrix A must be defined")
                else:
                    scalar = float(safe_input("Enter scalar value: "))
                    C = A * scalar
                    pretty_print(C, f"A * {scalar}")
            elif choice == "8":
                which = safe_input("Transpose which (A/B)? ").strip().upper()
                if which == "A" and A is not None:
                    pretty_print(transpose_matrix(A), "A^T")
                elif which == "B" and B is not None:
                    pretty_print(transpose_matrix(B), "B^T")
                else:
                    print(f"Matrix {which} not defined or invalid selection")
            elif choice == "9":
                which = safe_input("Determinant of which (A/B)? ").strip().upper()
                if which == "A" and A is not None:
                    det = determinant(A)
                    print(f"det(A) = {det:.6f}")
                elif which == "B" and B is not None:
                    det = determinant(B)
                    print(f"det(B) = {det:.6f}")
                else:
                    print(f"Matrix {which} not defined or invalid selection")
            elif choice == "0":
                print("Goodbye!")
                break
            else:
                print("Invalid choice")
        except KeyboardInterrupt:
            print("\nOperation cancelled by user")
        except Exception as e:
            print(f"Error: {e}")

def demo_mode(A_text: Optional[str] = None, B_text: Optional[str] = None) -> None:
    print("Running non-interactive demo mode...")
    if A_text:
        A = parse_matrix(A_text)
    else:
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
    if B_text:
        B = parse_matrix(B_text)
    else:
        B = np.eye(2)
    pretty_print(A, "Matrix A (demo)")
    pretty_print(B, "Matrix B (demo)")
    print("\nA + B:")
    pretty_print(add_matrices(A, B), "A + B")
    print("\nA - B:")
    pretty_print(sub_matrices(A, B), "A - B")
    print("\nA * B (matrix multiplication):")
    pretty_print(mul_matrices(A, B), "A * B")
    print("\nTranspose A:")
    pretty_print(transpose_matrix(A), "A^T")
    if A.shape[0] == A.shape[1]:
        print(f"\nDeterminant of A: {determinant(A):.6f}")
    else:
        print("\nA is not square; skipping determinant.")

def run_tests() -> None:
    print("Running tests...")
    a = parse_matrix("1 2;3 4")
    assert a.shape == (2, 2) and a[0, 0] == 1.0 and a[1, 1] == 4.0
    b = parse_matrix("1,0;0,1")
    assert np.allclose(b, np.eye(2))
    s = add_matrices(a, b)
    assert s.shape == a.shape and np.allclose(s, a + b)
    d = sub_matrices(a, b)
    assert np.allclose(d, a - b)
    m = mul_matrices(a, b)
    assert np.allclose(m, a.dot(b))
    sm = mul_matrices(a, 2)
    assert np.allclose(sm, a * 2)
    assert np.allclose(transpose_matrix(a), a.T)
    det_a = determinant(a)
    assert abs(det_a - (-2.0)) < 1e-6
    try:
        parse_matrix("")
        raise AssertionError("parse_matrix should have raised for empty string")
    except ValueError:
        pass
    try:
        add_matrices(np.eye(2), np.zeros((3, 3)))
        raise AssertionError("add_matrices should have raised for shape mismatch")
    except ValueError:
        pass
    print("All tests passed!")

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Matrix Operations Tool (robust)")
    p.add_argument("--no-interactive", action="store_true", help="Run demo non-interactively")
    p.add_argument("--demo", action="store_true", help="Alias for --no-interactive")
    p.add_argument("--A", type=str, help="Matrix A as a string, e.g. '1 2;3 4'")
    p.add_argument("--B", type=str, help="Matrix B as a string")
    p.add_argument("--run-tests", action="store_true", help="Run built-in tests and exit")
    return p

def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.run_tests:
        run_tests()
        return
    if args.no_interactive or args.demo:
        demo_mode(A_text=args.A, B_text=args.B)
        return
    if args.A or args.B:
        print("Matrix arguments detected; running demo mode with provided matrices.")
        demo_mode(A_text=args.A, B_text=args.B)
        return
    try:
        interactive_loop()
    except RuntimeError as e:
        if str(e) == "interactive_input_unavailable":
            print("\nInteractive input is unavailable in this environment.")
            print("Falling back to non-interactive demo mode. Use --run-tests to execute tests.")
            demo_mode()
        else:
            raise

if __name__ == "__main__":
    main()
