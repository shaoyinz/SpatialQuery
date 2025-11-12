import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the benchmark data
with open('benchmark_summary.json', 'r') as f:
    data = json.load(f)

# Filter for 1km - 10km bbox sizes only
filtered_data = [item for item in data['comparison'] if item['bbox_name'] in ['1km_x_1km', '5km_x_5km', '10km_x_10km']]

# Prepare data for visualization
rows = []
improvement_data = []
for item in filtered_data:
    bbox_name = item['bbox_name'].replace('_x_', ' × ')
    rows.append({
        'BBox Size': bbox_name,
        'Method': 'Direct DuckDB',
        'Runtime (s)': item['direct_duckdb']['runtime_seconds'],
        'Memory (MB)': item['direct_duckdb']['memory_used_mb']
    })
    rows.append({
        'BBox Size': bbox_name,
        'Method': 'Partitioned H3',
        'Runtime (s)': item['partitioned_h3']['runtime_seconds'],
        'Memory (MB)': item['partitioned_h3']['memory_used_mb']
    })
    improvement_data.append({
        'BBox Size': bbox_name,
        'Speedup': item['improvement']['speedup'],
        'Memory Saved (MB)': item['improvement']['memory_saved_mb']
    })

df = pd.DataFrame(rows)
improvement_df = pd.DataFrame(improvement_data)

# Create figure with 2 subplots sharing x-axis
fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
fig.suptitle('Spatial Query Performance Comparison (1km - 10km)', fontsize=14, fontweight='bold')

# Plot 1: Runtime comparison
sns.barplot(data=df, x='BBox Size', y='Runtime (s)', hue='Method', ax=axes[0], palette='Set2')
axes[0].set_title('Query Runtime', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Runtime (seconds)', fontsize=11)
axes[0].set_xlabel('')
axes[0].legend(title='Method', loc='upper left')
axes[0].grid(axis='y', alpha=0.3, linestyle='--')

# Plot 2: Memory comparison
sns.barplot(data=df, x='BBox Size', y='Memory (MB)', hue='Method', ax=axes[1], palette='Set2')
axes[1].set_title('Memory Usage', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Memory (MB)', fontsize=11)
axes[1].set_xlabel('BBox Size', fontsize=11)
axes[1].legend(title='Method', loc='upper left')
axes[1].grid(axis='y', alpha=0.3, linestyle='--')

# Add arrows and speedup annotations on the plots
for i, (idx, row) in enumerate(improvement_df.iterrows()):
    speedup = row['Speedup']
    memory_saved = row['Memory Saved (MB)']

    # Get the y-axis limits for each plot
    runtime_ylim = axes[0].get_ylim()
    memory_ylim = axes[1].get_ylim()

    # Add arrow and speedup annotation on runtime plot
    # Position arrow above the bars
    arrow_y_runtime = runtime_ylim[1] * 0.85
    axes[0].annotate('', xy=(i, arrow_y_runtime * 0.5), xytext=(i, arrow_y_runtime),
                    arrowprops=dict(arrowstyle='<->', color='#e74c3c', lw=2))
    axes[0].text(i, arrow_y_runtime * 0.75, f'{speedup:.2f}×\nfaster',
                ha='center', va='center', fontweight='bold', fontsize=10,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffe6e6', edgecolor='#e74c3c', linewidth=1.5))

    # Add arrow and memory saved annotation on memory plot
    arrow_y_memory = memory_ylim[1] * 0.85
    axes[1].annotate('', xy=(i, arrow_y_memory * 0.5), xytext=(i, arrow_y_memory),
                    arrowprops=dict(arrowstyle='<->', color='#27ae60', lw=2))
    axes[1].text(i, arrow_y_memory * 0.75, f'{memory_saved:.2f} MB\nsaved',
                ha='center', va='center', fontweight='bold', fontsize=10,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#e6ffe6', edgecolor='#27ae60', linewidth=1.5))

plt.tight_layout()
plt.savefig('benchmark_comparison.png', dpi=300, bbox_inches='tight')
print("Visualization saved to benchmark_comparison.png")
plt.show()
