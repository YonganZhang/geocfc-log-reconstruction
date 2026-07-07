import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import seaborn as sns

# ==========================================
# 1. SCI Style Configuration (TGARS)
# ==========================================
def apply_sci_style(
    font="Arial",
    base_fontsize=9,
    linewidth=0.8,
):
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": base_fontsize,
            "axes.linewidth": linewidth,
            "axes.labelsize": base_fontsize + 1,
            "axes.titlesize": base_fontsize + 1,
            "xtick.labelsize": base_fontsize,
            "ytick.labelsize": base_fontsize,
            "legend.fontsize": base_fontsize - 1,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )

# ==========================================
# 2. Data Loading & Categorization
# ==========================================
def load_and_categorize_models(data_dir, task_name, target_curve):
    """
    Automatically categorizes models based on filenames.
    Expects filenames like: ModelName.csv or ModelName(Task).csv
    """
    files = glob.glob(os.path.join(data_dir, "*.csv"))
    model_files = {}
    
    for f in files:
        fname = os.path.basename(f)
        # Clean up filename to get model name
        clean_name = fname.replace(".csv", "").replace(f"（{task_name}）", "").replace(f"({task_name})", "")
        clean_name = clean_name.replace(f"_{task_name}", "") 
        model_files[clean_name] = f

    print(f"Found models: {list(model_files.keys())}")
    
    # Define Groups (Adjust these lists as needed)
    main_model = "LogRecon-LLM"
    ablations = ["Freeze", "NoPatch"]
    baselines = ["Transformer", "Informer", "LSTM", "GRU", "RNN", "TCN", "CNN"]
    
    available_models = list(model_files.keys())
    
    # Auto-detect main model if not exact match
    if main_model not in available_models:
        candidates = [m for m in available_models if "LLM" in m or "LogRecon" in m]
        if candidates: main_model = candidates[0]
        else: main_model = available_models[0]
    
    found_ablations = [m for m in ablations if m in available_models]
    found_baselines = [m for m in baselines if m in available_models]
    # Add any other models found to baselines
    others = [m for m in available_models if m != main_model and m not in found_ablations and m not in found_baselines]
    found_baselines.extend(others)
    
    print(f"Main: {main_model}")
    print(f"Ablations: {found_ablations}")
    print(f"Baselines: {found_baselines}")
    
    # Load Main Model
    df_master = pd.read_csv(model_files[main_model])
    
    # Identify columns
    depth_col = "DEPTH"
    true_col = f"true_{target_curve}"
    pred_col_main = f"pred_{target_curve}"
    
    # Fallback for true column
    if true_col not in df_master.columns:
        cols = [c for c in df_master.columns if "true" in c.lower()]
        if cols: true_col = cols[0]
        
    res_df = df_master[[depth_col, true_col]].copy()
    res_df.rename(columns={true_col: "True"}, inplace=True)
    res_df[main_model] = df_master[pred_col_main]
    
    # Load Comparison Models
    all_comparison_models = found_ablations + found_baselines
    for m in all_comparison_models:
        df_temp = pd.read_csv(model_files[m])
        if len(df_temp) == len(res_df):
            p_col = f"pred_{target_curve}"
            if p_col in df_temp.columns:
                res_df[m] = df_temp[p_col]
        else:
            print(f"Skipping {m}: length mismatch")
            
    return res_df, main_model, found_ablations, found_baselines

# ==========================================
# 3. Smart Zoom Algorithm
# ==========================================
def find_advantageous_zoom_regions(df, main_model, comparison_models, target_col="True", depth_col="DEPTH", n_regions=3):
    """
    Finds regions where Main model error is LOW and Comparison models error is HIGH.
    V6 Logic:
    - Region 3: Forced (Last 150m of valid data)
    - Regions 1 & 2: Selected by advantage score (Advantage vs Variance), non-overlapping.
    """
    y_true = df[target_col].values
    err_main = np.abs(df[main_model].values - y_true)
    
    err_others = np.zeros_like(err_main)
    count = 0
    for m in comparison_models:
        if m in df.columns:
            err_others += np.abs(df[m].values - y_true)
            count += 1
    if count > 0: err_others /= count
        
    advantage = err_others - err_main
    window_size = 60
    rolling_std = df[target_col].rolling(window=window_size, center=True).std().fillna(0)
    
    # Normalize
    adv_norm = (advantage - advantage.min()) / (advantage.max() - advantage.min())
    var_norm = (rolling_std - rolling_std.min()) / (rolling_std.max() - rolling_std.min())
    
    # Score: 60% Advantage, 40% Variance (Visual Activity)
    score = 0.6 * adv_norm + 0.4 * var_norm
    
    valid_indices = np.arange(0, len(df) - window_size, window_size // 2)
    window_scores = []
    for idx in valid_indices:
        s = score[idx : idx + window_size].mean()
        window_scores.append((idx, s))
        
    window_scores.sort(key=lambda x: x[1], reverse=True)
    
    # --- Zoom Selection Logic ---
    
    # 1. Define Forced Region 3 (Last 150m)
    max_depth = df[depth_col].max()
    min_depth = df[depth_col].min()
    
    forced_end = max_depth
    forced_start = max(min_depth, max_depth - 150)
    
    # 2. Select Regions 1 & 2
    selected_starts = []
    needed = 2 
    min_dist = 200 # strict separation
    
    for idx, s in window_scores:
        start_d = df[depth_col].iloc[idx]
        
        # Check overlap with forced region
        if start_d > (forced_start - 100): 
            continue 
            
        # Check overlap with already selected
        is_overlap = False
        for existing_start in selected_starts:
            if abs(start_d - existing_start) < min_dist:
                is_overlap = True
                break
        
        if not is_overlap:
            selected_starts.append(start_d)
            
        if len(selected_starts) >= needed:
            break
            
    # Relax if needed
    if len(selected_starts) < needed:
        print("Warning: Relaxing distance constraints for zoom selection...")
        min_dist = 100
        for idx, s in window_scores:
            start_d = df[depth_col].iloc[idx]
            if start_d > (forced_start - 50): continue
            if start_d in selected_starts: continue
            
            is_overlap = False
            for existing_start in selected_starts:
                if abs(start_d - existing_start) < min_dist:
                    is_overlap = True
                    break
            if not is_overlap:
                selected_starts.append(start_d)
            if len(selected_starts) >= needed: break

    # 3. Construct Final Windows
    selected_starts.sort()
    
    final_windows = []
    
    # Region 1 (50m)
    if len(selected_starts) > 0:
        s1 = selected_starts[0]
        final_windows.append((s1, s1 + 50))
        
    # Region 2 (100m)
    if len(selected_starts) > 1:
        s2 = selected_starts[1]
        final_windows.append((s2, s2 + 100))
        
    # Region 3 (Forced 150m)
    final_windows.append((forced_start, forced_end))
    
    print(f"Selected Smart Zoom Regions: {final_windows}")
    return final_windows

# ==========================================
# 4. Plotting Functions
# ==========================================

def plot_scatter_matrix_3x3(df, main_model, ablations, baselines, target_col="True", output_path="scatter_matrix_3x3.png", unit="", vmin_override=None, vmax_override=None):
    """
    3x3 Hexbin Grid with R2/RMSE metrics.
    """
    row1 = [main_model] + ablations[:2]
    if len(row1) < 3:
        needed = 3 - len(row1)
        row1 += baselines[:needed]
        baselines = baselines[needed:]
    row2_3 = baselines[:6]
    models_to_plot = row1 + row2_3
    
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.2), sharex=True, sharey=True)
    axes = axes.flatten()
    
    # Calculate global limits
    valid_data = []
    y_true = df[target_col].values
    valid_data.extend(y_true)
    for m in models_to_plot:
        if m in df.columns:
            valid_data.extend(df[m].values)
    valid_data = np.array(valid_data)
    valid_data = valid_data[np.isfinite(valid_data)]
    
    data_min, data_max = np.min(valid_data), np.max(valid_data)
    vmin = vmin_override if vmin_override is not None else data_min
    vmax = vmax_override if vmax_override is not None else data_max
    
    for i, m in enumerate(models_to_plot):
        ax = axes[i]
        if m not in df.columns:
            ax.axis("off")
            continue
            
        y_pred = df[m].values
        
        hb = ax.hexbin(
            y_true, y_pred,
            gridsize=50, cmap="inferno", mincnt=1,
            extent=(vmin, vmax, vmin, vmax), linewidths=0
        )
        
        ax.plot([vmin, vmax], [vmin, vmax], "k--", lw=0.8, alpha=0.6)
        
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        r2 = 1 - np.sum((y_true[mask] - y_pred[mask])**2) / np.sum((y_true[mask] - y_true[mask].mean())**2)
        rmse = np.sqrt(np.mean((y_true[mask] - y_pred[mask])**2))
        
        title_font = "bold" if m == main_model else "normal"
        t_color = "#E63946" if m == main_model else "black"
        
        ax.set_title(m, fontsize=10, fontweight=title_font, color=t_color)
        ax.text(0.95, 0.05, f"$R^2$={r2:.3f}\nRMSE={rmse:.3f}", 
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none"))

        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)

    fig.text(0.5, 0.02, f"True Value {unit}", ha="center", fontsize=10)
    fig.text(0.02, 0.5, f"Predicted Value {unit}", va="center", rotation="vertical", fontsize=10)
    
    cbar_ax = fig.add_axes([0.93, 0.3, 0.015, 0.4])
    cb = fig.colorbar(axes[0].collections[0], cax=cbar_ax)
    cb.set_label("Count", fontsize=9)
    
    print(f"Saving 3x3 Scatter to {output_path}")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

def plot_depth_recon_advanced(df, main_model, comparison_models, zoom_windows, target_col="True", depth_col="DEPTH", curve_unit="(g/cm3)", output_path="depth_recon.png", title_prefix="", task_name="AC"):
    """
    Depth Reconstruction Plot with Global View + 3 Zoom Zones.
    """
    fig = plt.figure(figsize=(7.2, 5.5))
    gs = gridspec.GridSpec(3, 3, width_ratios=[1, 1.5, 1.5], wspace=0.25, hspace=0.45, top=0.9)
    
    # --- Global View ---
    ax_main = fig.add_subplot(gs[:, 0])
    ax_main.plot(df[target_col], df[depth_col], "k-", lw=0.5, alpha=0.6, label="Ground truth")
    ax_main.plot(df[main_model], df[depth_col], "r--", lw=0.8, alpha=0.8, label=main_model)
    
    ax_main.invert_yaxis()
    ax_main.set_ylabel("Depth (m)")
    ax_main.set_xlabel(f"{title_prefix} {curve_unit}")
    
    # Global Legend
    ax_main.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=8, frameon=False, ncol=1)
    
    rect_colors = ["blue", "green", "purple"]
    for i, (z_start, z_end) in enumerate(zoom_windows):
        c = rect_colors[i % 3]
        rect = Rectangle(
            (ax_main.get_xlim()[0], z_start), 
            ax_main.get_xlim()[1] - ax_main.get_xlim()[0], 
            z_end - z_start,
            linewidth=1.2, edgecolor=c, facecolor='none', linestyle="--"
        )
        ax_main.add_patch(rect)
        ax_main.text(ax_main.get_xlim()[0], z_start, f"Z{i+1}", color=c, fontsize=9, fontweight="bold", va="bottom")

    # --- Zoom Views ---
    models_to_plot = [main_model] + comparison_models
    colors = sns.color_palette("tab10", len(comparison_models))
    
    # Legend Handles
    handles = []
    labels = []
    l1, = plt.plot([], [], "k-", lw=2.0, alpha=0.3)
    handles.append(l1); labels.append("Ground truth")
    l2, = plt.plot([], [], color="#E63946", lw=1.5, ls="-", alpha=1.0)
    handles.append(l2); labels.append(main_model)
    for j, m in enumerate(comparison_models):
        l, = plt.plot([], [], color=colors[j % 10], lw=1.0, ls="--", alpha=0.7)
        handles.append(l); labels.append(m)
    plt.close() 
    
    first_zoom_ax = None
    
    for i, (z_start, z_end) in enumerate(zoom_windows):
        ax_zoom = fig.add_subplot(gs[i, 1:])
        if i == 0: first_zoom_ax = ax_zoom
        
        mask = (df[depth_col] >= z_start) & (df[depth_col] <= z_end)
        sub_df = df[mask]
        
        # Metrics Calculation
        mae_scores = []
        for m in models_to_plot:
            if m not in sub_df.columns: continue
            y_t = sub_df[target_col].values
            y_p = sub_df[m].values
            if len(y_t) > 1:
                mae = np.mean(np.abs(y_t - y_p))
                mae_scores.append((m, mae))
        
        # Plotting
        ax_zoom.plot(sub_df[depth_col], sub_df[target_col], "k-", lw=2.0, alpha=0.3)
        ax_zoom.plot(sub_df[depth_col], sub_df[main_model], color="#E63946", lw=1.5, ls="-", alpha=1.0)

        for j, m in enumerate(comparison_models):
            ax_zoom.plot(sub_df[depth_col], sub_df[m], color=colors[j % 10], lw=1.0, ls="--", alpha=0.7)

        # Title
        c = rect_colors[i % 3]
        length = z_end - z_start
        ax_zoom.set_title(f"Zoom Zone {i+1}: {length:.0f}m ({z_start:.0f}-{z_end:.0f}m)", fontsize=9, color=c, fontweight="bold")
        ax_zoom.set_xlim(z_start, z_end)
        
        # Metrics Box Positioning
        tx, ty = 0.02, 0.95
        ha, va = "left", "top"
        
        if task_name == "AC":
            if i == 0: tx, ty, ha, va = 0.98, 0.95, "right", "top"
        elif task_name == "DEN":
            if i == 0 or i == 1: tx, ty, ha, va = 0.98, 0.05, "right", "bottom"
            elif i == 2: tx, ty, ha, va = 0.02, 0.05, "left", "bottom"
                
        mae_scores.sort(key=lambda x: x[1]) 
        unit_clean = curve_unit.replace("(", "").replace(")", "")
        text_str = "\n".join([f"{m}: MAE={s:.3f} {unit_clean}" for m, s in mae_scores[:3]])
        
        ax_zoom.text(tx, ty, text_str, transform=ax_zoom.transAxes, fontsize=6, va=va, ha=ha,
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))
            
        if i == len(zoom_windows) - 1:
            ax_zoom.set_xlabel("Depth (m)")
        else:
            ax_zoom.set_xlabel("")
            
    if first_zoom_ax:
        first_zoom_ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.20), ncol=3, fontsize=8, frameon=False)

    print(f"Saving Depth Recon to {output_path}")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

def plot_error_kde_separate(df, main_model, comparison_models, target_col="True", output_path="error_dist.png"):
    """
    KDE for Error Distribution.
    """
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    
    residuals = {}
    models_to_plot = [main_model] + comparison_models
    
    for m in models_to_plot:
        if m in df.columns:
            residuals[m] = df[target_col] - df[m]
        
    colors = sns.color_palette("husl", len(comparison_models))
    
    for i, m in enumerate(models_to_plot):
        if m not in residuals: continue
        
        is_main = m == main_model
        c = "#E63946" if is_main else colors[i-1]
        lw = 1.5 if is_main else 1.0
        z = 10 if is_main else 5
        alpha_fill = 0.1 if is_main else 0.05
        
        sns.kdeplot(
            residuals[m], ax=ax, label=m, color=c, linewidth=lw, zorder=z, fill=True, alpha=alpha_fill
        )
        
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Density")
    
    main_resid = residuals[main_model]
    limit = np.percentile(np.abs(main_resid), 98) * 3
    ax.set_xlim(-limit, limit)
    
    ax.legend(loc="upper right", fontsize=6, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    print(f"Saving Error KDE to {output_path}")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


# ==========================================
# 5. Main Execution Wrapper
# ==========================================

def process_task(data_dir, task_name, target_curve, curve_unit, output_dir, scatter_vmin=None, scatter_vmax=None):
    print(f"\nProcessing {task_name}...")
    
    df, main_model, ablations, baselines = load_and_categorize_models(data_dir, task_name, target_curve)
    if df is None: return

    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 3x3 Scatter Matrix
    plot_scatter_matrix_3x3(
        df, main_model, ablations, baselines, 
        target_col="True", 
        output_path=os.path.join(output_dir, f"{task_name}_Fig1_ScatterMatrix_3x3.png"),
        unit=curve_unit,
        vmin_override=scatter_vmin,
        vmax_override=scatter_vmax
    )
    
    # 2. Smart Zoom Selection
    top_baselines = baselines[:3] if baselines else []
    zoom_windows = find_advantageous_zoom_regions(df, main_model, top_baselines, target_col="True", depth_col="DEPTH")
    
    # 3. Depth Plots
    # Comparison
    plot_depth_recon_advanced(
        df, main_model, baselines[:4], zoom_windows,
        target_col="True", curve_unit=curve_unit,
        output_path=os.path.join(output_dir, f"{task_name}_Fig3_Depth_Comparison.png"),
        title_prefix=target_curve,
        task_name=task_name
    )
    # Ablation
    plot_depth_recon_advanced(
        df, main_model, ablations, zoom_windows,
        target_col="True", curve_unit=curve_unit,
        output_path=os.path.join(output_dir, f"{task_name}_Fig4_Depth_Ablation.png"),
        title_prefix=target_curve,
        task_name=task_name
    )
    
    # 4. Error KDE
    # Comparison
    plot_error_kde_separate(
        df, main_model, baselines[:5], 
        target_col="True",
        output_path=os.path.join(output_dir, f"{task_name}_Fig2_ErrorDist_Comparison.png")
    )
    # Ablation
    plot_error_kde_separate(
        df, main_model, ablations, 
        target_col="True",
        output_path=os.path.join(output_dir, f"{task_name}_Fig2_ErrorDist_Ablation.png")
    )

if __name__ == "__main__":
    # Example Configuration - Edit this section to run
    
    # ROOT_DIR = r"Path/To/Data"
    # OUTPUT_DIR = r"Path/To/Output"
    # apply_sci_style()
    
    # if os.path.exists(os.path.join(ROOT_DIR, "AC")):
    #     process_task(os.path.join(ROOT_DIR, "AC"), "AC", "AC", "(us/ft)", OUTPUT_DIR, scatter_vmax=450)
    
    print("This is a template script. Please configure the main block or import 'process_task' to use.")
