"""
Pure-Python Kociemba solver wrapper.
Uses the pykociemba module extracted from the kociemba package.
"""
from pykociemba.search import Search

_default_max_depth = 21
_default_timeout = 5

def solve(facelets):
    """
    Solve a Rubik's cube from a 54-character facelet string.
    
    Args:
        facelets: 54-character string with colors (U=White, R=Red, F=Green, D=Yellow, L=Orange, B=Blue)
    
    Returns:
        Solution string in Singmaster notation (e.g., "R F' U2 L") or error message
    """
    s = Search()
    # useSeparator=False to get space-separated moves in one line
    solution = s.solution(facelets, _default_max_depth, _default_timeout, False)
    return solution if solution else "Error 0"
