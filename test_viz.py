import sys
sys.path.insert(0, 'e:/Projects/AIOT/HW3')

try:
    print("Testing visualization module...")
    from src.visualizations import plot_metrics_comparison
    print("Import successful!")
    
    print("Calling plot_metrics_comparison()...")
    plot_metrics_comparison()
    print("Done!")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
