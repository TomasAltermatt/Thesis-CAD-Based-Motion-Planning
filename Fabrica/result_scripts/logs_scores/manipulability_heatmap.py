import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.spatial.transform import Rotation as R
import os
import sys

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
sys.path.insert(0, project_base_dir)

from planning.robot.util_arm import get_arm_chain
from planning.robot.workcell import get_assembly_center

def compute_jacobian(arm_chain, q, eps=1e-4):
    """Computes a 6xN numerical Jacobian using forward kinematics."""
    q = np.array(q, dtype=float)
    N = len(q)
    J = np.zeros((6, N))
    
    T0 = arm_chain.forward_kinematics(q)
    p0 = T0[:3, 3] 
    R0 = T0[:3, :3] 
    
    for i in range(N):
        q_plus = q.copy() 
        q_plus[i] += eps 
        
        T_plus = arm_chain.forward_kinematics(q_plus)
        p_plus = T_plus[:3, 3] 
        R_plus = T_plus[:3, :3] 
        
        # Convert linear position derivative from cm/rad to m/rad
        J[:3, i] = ((p_plus - p0) / eps) / 100.0
        
        skew_w_eps = (R_plus @ R0.T) - np.eye(3) 
        J[3, i] = skew_w_eps[2, 1] / eps  
        J[4, i] = skew_w_eps[0, 2] / eps  
        J[5, i] = skew_w_eps[1, 0] / eps  
        
    return J 


# fontsizes for heatmaps
fontsize_legend = 14
fontsize_axis_label = 14
fontsize_bar_label = 10
fontsize_colorbar = 11
fontsize_colorbar_label = 12

mark_size = 11

# ==========================================
# 1. X-Y PLANE FUNCTIONS (Top-Down View)
# ==========================================

def generate_manipulability_data_xy(arm_name='panda', side='right', z_height=5.0, grid_span=60.0, grid_size=40, save_path='manip_data_xy.npz'):
    arm_chain = get_arm_chain(arm_name, side=side)
    assembly_center = get_assembly_center(arm_name)
    cx, cy = assembly_center[0], assembly_center[1]
    
    x_vals = np.linspace(cx - grid_span, cx + grid_span, grid_size)
    y_vals = np.linspace(cy - grid_span, cy + grid_span, grid_size)
    X, Y = np.meshgrid(x_vals, y_vals)
    W = np.zeros_like(X)
    
    target_ori_mat = R.from_euler('xyz', [np.pi, 0, 0]).as_matrix()
    np.random.seed(42)

    for i in range(grid_size):
        for j in range(grid_size):
            target_matrix = np.eye(4)
            target_matrix[:3, :3] = target_ori_mat 
            target_matrix[:3, 3] = [X[i, j], Y[i, j], z_height]
            
            q, success = arm_chain.inverse_kinematics_frame(target_matrix, orientation_mode='all', n_restart=3)
            if success:
                J = compute_jacobian(arm_chain, q) 
                W[i, j] = np.sqrt(max(0, np.linalg.det(J @ J.T))) 
            else:
                W[i, j] = 0.0

    base_pos = arm_chain.base_pos
    np.savez(save_path, X=X, Y=Y, W=W, cx=cx, cy=cy, base_pos=base_pos)
    return save_path

def plot_manipulability_heatmap_xy(data_path='manip_data_xy.npz', arm_name='panda', side='right', z_height=5.0, output_img='manip_heatmap_xy.png'):
    data = np.load(data_path)
    X, Y, W = data['X'], data['Y'], data['W']
    cx, cy = data['cx'], data['cy']
    base_pos = data['base_pos']

    plt.figure(figsize=(14, 8))
    contour = plt.contourf(X, Y, W, levels=50, cmap='plasma')
    cbar = plt.colorbar(contour, label='Yoshikawa Manipulability Index (w)')
    cbar.ax.tick_params(labelsize=fontsize_colorbar)
    cbar.ax.yaxis.label.set_size(fontsize_colorbar_label)

    plt.plot(cx, cy, 'kX', markersize=mark_size, label='Assembly Center')
    plt.plot(base_pos[0], base_pos[1], 'wo', markeredgecolor='k', markersize=mark_size, label=f'{side.capitalize()} Arm Base')
    
    plt.title(f'(Z = {z_height}cm)', fontsize=fontsize_axis_label)
    plt.xlabel('X Position (cm)', fontsize=fontsize_axis_label)
    plt.ylabel('Y Position (cm)', fontsize=fontsize_axis_label)
    plt.legend(loc='upper left', fontsize=fontsize_legend)
    
    plt.xlim(X.min(), X.max())
    plt.ylim(Y.min(), Y.max())
    plt.gca().set_aspect('equal', adjustable='box')

    plt.xticks(fontsize=fontsize_axis_label)
    plt.yticks(fontsize=fontsize_axis_label)
    

    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"X-Y Heatmap successfully saved to {output_img}")


# ==========================================
# 2. X-Z PLANE FUNCTIONS (Side-Profile View at Y = Assembly Center)
# ==========================================

def generate_manipulability_data_xz(arm_name='panda', side='right', grid_span=50.0, z_min=0.0, z_max=40.0, grid_size=40, save_path='manip_data_xz.npz'):
    arm_chain = get_arm_chain(arm_name, side=side)
    assembly_center = get_assembly_center(arm_name)
    cx, cy = assembly_center[0], assembly_center[1]
    
    x_vals = np.linspace(cx - grid_span, cx + grid_span, grid_size)
    z_vals = np.linspace(z_min, z_max, grid_size)
    X, Z = np.meshgrid(x_vals, z_vals)
    W = np.zeros_like(X)
    
    target_ori_mat = R.from_euler('xyz', [np.pi, 0, 0]).as_matrix()
    np.random.seed(42)

    for i in range(grid_size):
        for j in range(grid_size):
            target_matrix = np.eye(4)
            target_matrix[:3, :3] = target_ori_mat 
            target_matrix[:3, 3] = [X[i, j], cy, Z[i, j]]
            
            q, success = arm_chain.inverse_kinematics_frame(target_matrix, orientation_mode='all', n_restart=3)
            if success:
                J = compute_jacobian(arm_chain, q) 
                W[i, j] = np.sqrt(max(0, np.linalg.det(J @ J.T))) 
            else:
                W[i, j] = 0.0

    np.savez(save_path, X=X, Z=Z, W=W, cx=cx, cy=cy)
    return save_path

def plot_manipulability_heatmap_xz(data_path='manip_data_xz.npz', arm_name='panda', side='right', output_img='manip_heatmap_xz.png'):
    data = np.load(data_path)
    X, Z, W = data['X'], data['Z'], data['W']
    cx = data['cx']

    plt.figure(figsize=(14, 8))
    contour = plt.contourf(X, Z, W, levels=50, cmap='plasma')
    cbar = plt.colorbar(contour, label='Yoshikawa Manipulability Index (w)')
    cbar.ax.tick_params(labelsize=fontsize_colorbar)
    cbar.ax.yaxis.label.set_size(fontsize_colorbar_label)
    
    plt.plot(cx, 5.0, 'kX', markersize=mark_size, label='Assembly Center (X, Z=5cm)')
    
    plt.title(f'(Y = Assembly Center)', fontsize=fontsize_axis_label)
    plt.xlabel('X Position (cm)', fontsize=fontsize_axis_label)
    plt.ylabel('Z Position (cm)', fontsize=fontsize_axis_label)
    plt.legend(loc='upper left', fontsize=fontsize_legend)
    
    plt.xlim(X.min(), X.max())
    plt.ylim(Z.min(), Z.max())
    plt.gca().set_aspect('equal', adjustable='box')
    
    plt.xticks(fontsize=fontsize_axis_label)
    plt.yticks(fontsize=fontsize_axis_label)

    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"X-Z Heatmap successfully saved to {output_img}")


# ==========================================
# 3. Y-Z PLANE FUNCTIONS (Front-Profile View at X = Assembly Center)
# ==========================================

def generate_manipulability_data_yz(arm_name='panda', side='right', grid_span=50.0, z_min=0.0, z_max=40.0, grid_size=40, save_path='manip_data_yz.npz'):
    """Calculates the Y-Z manipulability grid at the assembly center's X coordinate and saves it."""
    arm_chain = get_arm_chain(arm_name, side=side)
    assembly_center = get_assembly_center(arm_name)
    cx, cy = assembly_center[0], assembly_center[1]
    
    y_vals = np.linspace(cy - grid_span, cy + grid_span, grid_size)
    z_vals = np.linspace(z_min, z_max, grid_size)
    Y, Z = np.meshgrid(y_vals, z_vals)
    W = np.zeros_like(Y)
    
    target_ori_mat = R.from_euler('xyz', [np.pi, 0, 0]).as_matrix()
    np.random.seed(42)

    for i in range(grid_size):
        for j in range(grid_size):
            target_matrix = np.eye(4)
            target_matrix[:3, :3] = target_ori_mat 
            # Fix X to the assembly center's X coordinate (cx) and vary Y and Z
            target_matrix[:3, 3] = [cx, Y[i, j], Z[i, j]]
            
            q, success = arm_chain.inverse_kinematics_frame(target_matrix, orientation_mode='all', n_restart=3)
            if success:
                J = compute_jacobian(arm_chain, q) 
                W[i, j] = np.sqrt(max(0, np.linalg.det(J @ J.T))) 
            else:
                W[i, j] = 0.0

    np.savez(save_path, Y=Y, Z=Z, W=W, cy=cy)
    return save_path

def plot_manipulability_heatmap_yz(data_path='manip_data_yz.npz', arm_name='panda', side='right', output_img='manip_heatmap_yz.png'):
    """Loads the precomputed Y-Z grid and saves the plot as an image."""
    data = np.load(data_path)
    Y, Z, W = data['Y'], data['Z'], data['W']
    cy = data['cy']

    plt.figure(figsize=(14, 8))
    contour = plt.contourf(Y, Z, W, levels=50, cmap='plasma')
    cbar = plt.colorbar(contour, label='Yoshikawa Manipulability Index (w)')
    cbar.ax.tick_params(labelsize=fontsize_colorbar)
    cbar.ax.yaxis.label.set_size(fontsize_colorbar_label)

    plt.plot(cy, 5.0, 'kX', markersize=mark_size, label='Assembly Center (Y, Z=5cm)')
    
    plt.title(f'(X = Assembly Center)', fontsize=fontsize_axis_label)
    plt.xlabel('Y Position (cm)', fontsize=fontsize_axis_label)
    plt.ylabel('Z Position (cm)', fontsize=fontsize_axis_label)
    plt.legend(loc='upper left', fontsize=fontsize_legend)

    plt.xlim(Y.min(), Y.max())
    plt.ylim(Z.min(), Z.max())
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xticks(fontsize=fontsize_axis_label)
    plt.yticks(fontsize=fontsize_axis_label)
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Y-Z Heatmap successfully saved to {output_img}")


if __name__ == '__main__':
    arm_name = 'panda'
    arm_side = 'right'
    os.makedirs('results/heatmaps', exist_ok=True)
    
    # --- 1. RUN OR PLOT X-Y PLANE ---
    z_height = 5.0
    xy_data = f'results/heatmaps/{arm_name}_{arm_side}_manip_data_xy.npz'
    xy_img = f'results/heatmaps/{arm_name}_{arm_side}_manip_heatmap_xy.png'
    if not os.path.exists(xy_data):
        print("Computing X-Y kinematics...")
        generate_manipulability_data_xy(arm_name=arm_name, side=arm_side, z_height=z_height, grid_span=60.0, save_path=xy_data)
    plot_manipulability_heatmap_xy(data_path=xy_data, arm_name=arm_name, side=arm_side, z_height=z_height, output_img=xy_img)
    
    # --- 2. RUN OR PLOT X-Z PLANE ---
    xz_data = f'results/heatmaps/{arm_name}_{arm_side}_manip_data_xz.npz'
    xz_img = f'results/heatmaps/{arm_name}_{arm_side}_manip_heatmap_xz.png'
    if not os.path.exists(xz_data):
        print("Computing X-Z kinematics...")
        generate_manipulability_data_xz(arm_name=arm_name, side=arm_side, grid_span=50.0, z_min=0.0, z_max=40.0, save_path=xz_data)
    plot_manipulability_heatmap_xz(data_path=xz_data, arm_name=arm_name, side=arm_side, output_img=xz_img)

    # --- 3. RUN OR PLOT Y-Z PLANE ---
    yz_data = f'results/heatmaps/{arm_name}_{arm_side}_manip_data_yz.npz'
    yz_img = f'results/heatmaps/{arm_name}_{arm_side}_manip_heatmap_yz.png'
    if not os.path.exists(yz_data):
        print("Computing Y-Z kinematics...")
        generate_manipulability_data_yz(arm_name=arm_name, side=arm_side, grid_span=50.0, z_min=0.0, z_max=40.0, save_path=yz_data)
    plot_manipulability_heatmap_yz(data_path=yz_data, arm_name=arm_name, side=arm_side, output_img=yz_img)