import os
import sys
import numpy as np
from scipy.optimize import differential_evolution

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, project_base_dir)

from planning.robot.util_arm import get_arm_chain

def compute_jacobian(arm_chain, q_active, eps=1e-4):
    """Computes a 6xN numerical Jacobian matching your pipeline."""
    q_active = np.array(q_active, dtype=float)
    N = len(q_active)
    J = np.zeros((6, N))
    
    def get_full_q(q_act):
        if len(q_act) == len(arm_chain.links): return q_act
        q_full = np.zeros(len(arm_chain.links))
        active_idx = 0
        for i, is_active in enumerate(arm_chain.active_links_mask):
            if is_active and active_idx < len(q_act):
                q_full[i] = q_act[active_idx]
                active_idx += 1
        return q_full

    q_full_0 = get_full_q(q_active)
    T0 = arm_chain.forward_kinematics(q_full_0)
    
    for i in range(N):
        q_plus = q_active.copy()
        q_plus[i] += eps
        q_full_plus = get_full_q(q_plus)
        T_plus = arm_chain.forward_kinematics(q_full_plus)
        p_plus = T_plus[:3, 3]
        R_plus = T_plus[:3, :3]
        
        # Linear position derivative (scaled to meters if standard in your pipeline)
        J[:3, i] = ((p_plus - T0[:3, 3]) / eps) / 100.0
        
        skew_w_eps = (R_plus @ T0[:3, :3].T) - np.eye(3)
        J[3, i] = skew_w_eps[2, 1] / eps
        J[4, i] = skew_w_eps[0, 2] / eps
        J[5, i] = skew_w_eps[1, 0] / eps
    return J

def find_w_max(arm_name='panda', side='right'):
    print(f"Loading {arm_name.capitalize()} arm ({side})...")
    arm_chain = get_arm_chain(arm_name, side=side)
    
    # Objective function: We want to MAXIMIZE w, so we MINIMIZE -w
    def objective(q):
        J = compute_jacobian(arm_chain, q)
        w = np.sqrt(max(0, np.linalg.det(J @ J.T)))
        return -w

    # Define standard revolute joint bounds (-pi to pi) for the active DOF
    dof = len(arm_chain.rest_q)
    bounds = [(-np.pi, np.pi)] * dof

    print(f"Running global optimization over {dof} DOF. This may take a moment...")
    
    # differential_evolution is highly robust for non-convex kinematic spaces
    result = differential_evolution(
        objective, 
        bounds, 
        strategy='best1bin',
        maxiter=1000, 
        popsize=15, 
        tol=1e-5,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=42 # Ensures repeatable baseline
    )
    
    w_max = -result.fun
    optimal_q = result.x
    
    print("\n" + "="*40)
    print(f"[{arm_name.upper()}] MAXIMUM MANIPULABILITY")
    print("="*40)
    print(f"Max Yoshikawa Index (w_max) : {w_max:.5f}")
    print(f"Optimal Joint Angles (rad)  : {np.round(optimal_q, 3)}")
    print("="*40 + "\n")
    
    return w_max

if __name__ == '__main__':
    # You can easily swap 'panda' for 'ur10' or 'kuka' if you add them later
    w_max_panda = find_w_max(arm_name='panda', side='right')
    w_max_ur5e = find_w_max(arm_name='ur5e', side='right')
    w_max_xarm7 = find_w_max(arm_name='xarm7', side='right')