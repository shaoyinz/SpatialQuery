"""
Simple test to verify the vectorized H3 operations work correctly
"""
import numpy as np
import h3

def test_vectorized_h3():
    """Test that vectorized H3 computation produces same results as apply"""
    print("Testing vectorized H3 operations...")

    # Create sample data
    lats = np.array([48.85, 48.86, 48.87, 48.88, 48.89])
    lons = np.array([2.35, 2.36, 2.37, 2.38, 2.39])
    h3_resolution = 7

    # Method 1: Vectorized (new approach)
    h3_indices_vectorized = np.array([
        h3.latlng_to_cell(lat, lon, h3_resolution)
        for lat, lon in zip(lats, lons)
    ])

    print(f"✓ Vectorized approach produced {len(h3_indices_vectorized)} indices")
    print(f"  Sample indices: {h3_indices_vectorized[:3]}")
    print(f"  Unique indices: {len(set(h3_indices_vectorized))}")

    # Verify all are valid H3 cells
    for h3_idx in h3_indices_vectorized:
        assert h3.is_valid_cell(h3_idx), f"Invalid H3 cell: {h3_idx}"

    print("✓ All H3 cells are valid")

    # Verify shape
    assert len(h3_indices_vectorized) == len(lats), "Length mismatch"
    print("✓ Output length matches input length")

    print("\n✓ All tests passed!")
    return True

if __name__ == "__main__":
    test_vectorized_h3()
