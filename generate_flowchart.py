import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe

fig, ax = plt.subplots(figsize=(10, 14))
fig.patch.set_facecolor('#F8F9FA')  # Light background
ax.set_facecolor('#F8F9FA')
ax.axis('off')

# Definitions of boxes
steps = [
    {
        "title": "1. Data Collection",
        "desc": "Collecting historical ship\nengine log data."
    },
    {
        "title": "2. Data Preprocessing",
        "desc": "• Daily Data Aggregation\n• Missing Values Cleaning\n• Feature Parameter Extraction"
    },
    {
        "title": "3. Adaptive Data Labeling",
        "desc": "• P5-P95 Threshold Calculation\n• Normal & Anomaly Labeling"
    },
    {
        "title": "4. Model Data Preparation",
        "desc": "• Min-Max Normalization (0-1)\n• Train (80%) & Test (20%) Data Splitting"
    },
    {
        "title": "5. Model Training & Optimization",
        "desc": "• Hyperparameter Tuning\n• 10-Fold Cross Validation\n• Random Forest Algorithm"
    },
    {
        "title": "6. Model Performance Evaluation",
        "desc": "• Analysis: F1-Score, Accuracy, AUC\n• Feature Importance Analysis"
    },
    {
        "title": "7. Results & Conclusion",
        "desc": "Drawing conclusions on performance\nand operational impact."
    }
]

box_width = 0.65
box_height = 0.09
spacing = 0.125
start_y = 0.88

# Draw Title
plt.text(0.5, 0.97, "RESEARCH FLOW", ha='center', va='center', 
         fontsize=18, fontweight='bold', color='#1A5276')
plt.text(0.5, 0.945, "Ship Engine Anomaly Detection using Random Forest", 
         ha='center', va='center', fontsize=12, color='#5D6D7E')

for i, step in enumerate(steps):
    y = start_y - i * spacing
    
    # Shadow Box
    shadow = patches.FancyBboxPatch(
        (0.5 - box_width/2 + 0.005, y - box_height/2 - 0.005), 
        box_width, box_height, 
        boxstyle="round,pad=0.03,rounding_size=0.02", 
        facecolor='black', alpha=0.1, lw=0
    )
    ax.add_patch(shadow)

    # Main Box
    rect = patches.FancyBboxPatch(
        (0.5 - box_width/2, y - box_height/2), 
        box_width, box_height, 
        boxstyle="round,pad=0.03,rounding_size=0.02", 
        edgecolor='#2980B9', facecolor='#FFFFFF', lw=2.5
    )
    ax.add_patch(rect)
    
    # Add Title Background (Header of the box)
    header_rect = patches.FancyBboxPatch(
        (0.5 - box_width/2, y + 0.01), 
        box_width, box_height/2 - 0.01, 
        boxstyle="round,pad=0.03,rounding_size=0.02", 
        edgecolor='none', facecolor='#EAF2F8', lw=0
    )
    # Clip the header to the main box bounds to keep it neat (simulate by drawing inside)
    # Since matplotlib fancybbox doesn't clip easily, we just draw a standard rectangle for the top half
    header = patches.Rectangle(
        (0.5 - box_width/2, y + 0.015), 
        box_width, box_height/2 + 0.015,
        facecolor='#EBF5FB', edgecolor='none'
    )
    ax.add_patch(header)
    
    # Redraw main box outline so it's on top
    rect_outline = patches.FancyBboxPatch(
        (0.5 - box_width/2, y - box_height/2), 
        box_width, box_height, 
        boxstyle="round,pad=0.03,rounding_size=0.02", 
        edgecolor='#2980B9', facecolor='none', lw=2
    )
    ax.add_patch(rect_outline)

    # Add Title Text
    plt.text(0.5, y + 0.035, step['title'], ha='center', va='center', 
             fontsize=12, fontweight='bold', color='#154360')
    
    # Add Description Text
    plt.text(0.5, y - 0.015, step['desc'], ha='center', va='center', 
             fontsize=11, color='#2C3E50', linespacing=1.6)
    
    # Draw Arrow to next box
    if i < len(steps) - 1:
        arrow_y_start = y - box_height/2 - 0.03
        arrow_y_end = arrow_y_start - (spacing - box_height - 0.055)
        
        ax.annotate('', xy=(0.5, arrow_y_end), xytext=(0.5, arrow_y_start),
                    arrowprops=dict(facecolor='#2980B9', edgecolor='#2980B9', width=2.5, headwidth=12, headlength=12))

plt.xlim(0, 1)
plt.ylim(0, 1)

output_path = '/Users/mbar/Documents/coding/kampus/rendomForesImam/model/alur_penelitian.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"Flowchart image saved to {output_path}")
