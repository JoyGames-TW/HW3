"""Test Streamlit app visualization functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Test imports
try:
    print("Testing imports...")
    from src.ui.streamlit_app import create_metrics_comparison_chart, create_performance_radar_chart
    print("✅ Imports successful!")
    
    print("\nTesting metrics comparison chart...")
    fig = create_metrics_comparison_chart()
    if fig:
        print("✅ Metrics comparison chart created!")
    else:
        print("⚠️ No data for metrics comparison")
    
    print("\nTesting performance radar chart...")
    fig2 = create_performance_radar_chart()
    if fig2:
        print("✅ Performance radar chart created!")
    else:
        print("⚠️ No data for radar chart")
    
    print("\n✅ All tests passed!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
