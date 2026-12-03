import os
import numpy as np
import pyvista as pv
from pathlib import Path

# =======================================================
#               IMPORTING YOUR PROJECT LIBS
# =======================================================
import IM_Generation.functions as imf

# Define PyVista global styles to match thesis/paper quality
pv.global_theme.background = 'white'
pv.global_theme.font.family = 'times'
pv.global_theme.font.color = 'black'
pv.global_theme.anti_aliasing = 'msaa'
pv.global_theme.multi_samples = 8

# =====================================================================
#             GENERATOR 1: AABB & COAABB BOUNDS Check
# =====================================================================
def visualize_aabb_coaabb_tests(part_a, part_b, bounds_a, bounds_b, extraction_axis="z"):
    print("[IMAGE 1] Generating AABB/COAABB 3D bounds visualizer...")
    
    # Wrap trimesh objects to PyVista objects
    mesh_a = pv.wrap(part_a)
    mesh_b = pv.wrap(part_b)
    
    pl = pv.Plotter(window_size=(900, 800), off_screen=True)
    
    # Solid, opaque parts for a cleaner read
    pl.add_mesh(mesh_a, color='mediumseagreen', opacity=0.8, show_edges=True, edge_color='darkgreen', line_width=0.5, label="Part A (Moving)")
    pl.add_mesh(mesh_b, color='cornflowerblue', opacity=0.8, show_edges=True, edge_color='darkblue', line_width=0.5, label="Part B (Static)")
    
    # CORRECTED: Map the NumPy bounds to PyVista's expected [xmin, xmax, ymin, ymax, zmin, zmax]
    pv_bounds_a = [bounds_a[0][0], bounds_a[1][0], bounds_a[0][1], bounds_a[1][1], bounds_a[0][2], bounds_a[1][2]]
    pv_bounds_b = [bounds_b[0][0], bounds_b[1][0], bounds_b[0][1], bounds_b[1][1], bounds_b[0][2], bounds_b[1][2]]
    
    box_a = pv.Box(pv_bounds_a)
    box_b = pv.Box(pv_bounds_b)
    pl.add_mesh(box_a, style='wireframe', color='red', line_width=2.5, label="AABB Part A")
    pl.add_mesh(box_b, style='wireframe', color='blue', line_width=2.5, label="AABB Part B")
    
    # Show the 2D drop-shadow projection plane (on the bottom boundary)
    shadow_z = min(bounds_a[0][2], bounds_b[0][2]) - 5.0  # Offset downward
    
    # Add thin projection backplates
    pl.add_mesh(pv.Box([bounds_a[0][0], bounds_a[1][0], bounds_a[0][1], bounds_a[1][1], shadow_z-0.1, shadow_z]), color='indianred', opacity=0.5)
    pl.add_mesh(pv.Box([bounds_b[0][0], bounds_b[1][0], bounds_b[0][1], bounds_b[1][1], shadow_z-0.1, shadow_z]), color='royalblue', opacity=0.5)

    # Add a dynamic 3D axes triad in the corner
    axis_labels = {'x': ['w', 'U', 'V'], 'y': ['V', 'w', 'U'], 'z': ['U', 'V', 'w']}
    lbls = axis_labels.get(extraction_axis, ['X', 'Y', 'Z'])
    pl.add_axes(xlabel=lbls[0], ylabel=lbls[1], zlabel=lbls[2], line_width=3, color='black', viewport=(0, 0, 0.35, 0.35))
    
    pl.camera_position = 'iso'
    pl.camera.zoom(1.05)
    
    output_path = OUTPUT_DIR / "visualizer_1_aabb_coaabb.png"
    pl.screenshot(output_path)
    pl.close()
    print(f"   -> Saved: {output_path}")

# =====================================================================
#             GENERATOR 1B: INDIVIDUAL BOUNDING BOX (AABB / OBB)
# =====================================================================
def visualize_individual_bounding_box(part_mesh, part_label, box_type="AABB"):
    print(f"[IMAGE 1B] Generating Individual {box_type} visualizer for {part_label}...")
    
    pl = pv.Plotter(window_size=(900, 800), off_screen=True)
    
    # Wrap trimesh object
    pv_mesh = pv.wrap(part_mesh)
    
    color = 'mediumseagreen' if "Part_A" in part_label else 'cornflowerblue'
    edge_color = 'darkgreen' if "Part_A" in part_label else 'darkblue'
    
    pl.add_mesh(pv_mesh, color=color, opacity=0.6, show_edges=True, edge_color=edge_color, line_width=0.5, label=f"{part_label} Mesh")
    
    # -----------------------------------------------------------------
    # 1. LOCK CAMERA BASED ONLY ON THE PART (Ensures identical scaling)
    # -----------------------------------------------------------------
    pl.camera_position = 'iso'
    pl.reset_camera(bounds=pv_mesh.bounds)  # Auto-fit ONLY to the component mesh
    pl.camera.zoom(0.85)                    # Gentle padding so large boxes aren't clipped
    
    # -----------------------------------------------------------------
    # 2. ADD BOUNDING BOX AFTER CAMERA IS FIXED
    # -----------------------------------------------------------------
    if box_type == "AABB":
        b = part_mesh.bounds
        pv_bounds = [b[0][0], b[1][0], b[0][1], b[1][1], b[0][2], b[1][2]]
        box_mesh = pv.Box(pv_bounds)
        clean_aabb = box_mesh.extract_feature_edges(feature_angle=45)
        pl.add_mesh(clean_aabb, color='red', line_width=3.5, label="AABB")
        
    elif box_type == "OBB":
        obb_mesh = part_mesh.bounding_box_oriented
        pv_obb = pv.wrap(obb_mesh)
        clean_obb = pv_obb.extract_feature_edges(feature_angle=45)
        pl.add_mesh(clean_obb, color='darkorange', line_width=4.0, label="OBB")

    # Hardcode standard X, Y, Z axes
    pl.add_axes(xlabel='X', ylabel='Y', zlabel='Z', line_width=3, color='black', viewport=(0, 0, 0.35, 0.35))
    
    output_path = OUTPUT_DIR / f"visualizer_1b_{box_type.lower()}_{part_label}.png"
    pl.screenshot(output_path)
    pl.close()
    print(f"   -> Saved: {output_path}")

# =====================================================================
#             GENERATOR 2: PSEUDO-FACES (PF) Segmentation
# =====================================================================
def generate_pseudofaces_image(part, pseudo_faces_list, part_label="Part_A", extraction_axis="z"):
    print(f"[IMAGE 2] Generating Pseudo-Face (PF) visualizer for {part_label}...")
    
    mesh = pv.wrap(part)
    
    pl = pv.Plotter(window_size=(1200, 800), off_screen=True)
    
    # Render the parent shape as a highly translucent context ghost
    pl.add_mesh(mesh, color='lightgray', opacity=0.15, show_edges=False)
    
    colors = ['crimson', 'forestgreen', 'royalblue', 'gold', 'darkviolet', 'darkorange', 'cyan']
    
    for i, pf in enumerate(pseudo_faces_list):
        pf_mesh = mesh.extract_cells(pf.face_indices)
        c = colors[i % len(colors)]
        pl.add_mesh(pf_mesh, color=c, opacity=1.0, show_edges=True, edge_color='black', line_width=0.5, 
                    label=f"Pseudo-Face {i+1}")
        
    #pl.add_text(f"Pseudo-Faces (PF) Segmentation - {part_label}", font_size=14, position='upper_edge', color='black', font='times')
    #pl.add_legend(bcolor=None, border=False, size=(0.2, 0.25))
    
    # Dynamic Triad
    axis_labels = {'x': ['w', 'U', 'V'], 'y': ['V', 'w', 'U'], 'z': ['U', 'V', 'w']}
    lbls = axis_labels.get(extraction_axis, ['X', 'Y', 'Z'])
    pl.add_axes(xlabel=lbls[0], ylabel=lbls[1], zlabel=lbls[2], line_width=3, color='black', viewport=(0, 0, 0.35, 0.35))
    
    pl.camera_position = 'iso'
    pl.camera.zoom(1.1)
    
    output_path = OUTPUT_DIR / f"visualizer_2_pseudofaces_{part_label}.png"
    pl.screenshot(output_path)
    pl.close()
    print(f"   -> Saved: {output_path}")

# =====================================================================
#        GENERATOR 3: SHADOW REGION (SR) & FOCUS FACETS
# =====================================================================
def generate_shadow_region_focus_facets_image(mesh_a, mesh_b, overlap_region, pseudo_faces_a, pseudo_faces_b, extraction_axis="z"):
    print("[IMAGE 3] Generating Shadow Region & Focus Facet visualizer...")
    
    # 0. WRAP TRIMESH OBJECTS TO PYVISTA (Fixes the bounds and extract_cells errors)
    pv_mesh_a = pv.wrap(mesh_a)
    pv_mesh_b = pv.wrap(mesh_b)
    
    pl = pv.Plotter(window_size=(1200, 800), off_screen=True)
    
    # 1. Base Meshes (Color coded to match Diagram 1 for consistency, translucent)
    pl.add_mesh(pv_mesh_a, color='mediumseagreen', opacity=0.25, show_edges=True, edge_color='darkgreen', line_width=0.5, label="Part A (Moving)")
    pl.add_mesh(pv_mesh_b, color='cornflowerblue', opacity=0.25, show_edges=True, edge_color='darkblue', line_width=0.5, label="Part B (Static)")
    
    # 2. Add the Overlapping Shadow Region (SR) box
    u_min, u_max = overlap_region['overlap_u']
    v_min, v_max = overlap_region['overlap_v']
    
    w_min = min(pv_mesh_a.bounds[4], pv_mesh_b.bounds[4])
    w_max = max(pv_mesh_a.bounds[5], pv_mesh_b.bounds[5])
    
    sr_bounds = [u_min, u_max, v_min, v_max, w_min, w_max]
    sr_box = pv.Box(sr_bounds)
    pl.add_mesh(sr_box, style='wireframe', color='darkorange', line_width=3.0, label="Shadow Region (SR)")
    
    # 3. Highlight the specific Focus Facets
    has_focus_a, has_focus_b = False, False
    for pf in pseudo_faces_a:
        if len(pf.focus_facets) > 0:
            focus_mesh = pv_mesh_a.extract_cells(pf.face_indices[pf.focus_facets])
            pl.add_mesh(focus_mesh, color='red', show_edges=True, edge_color='darkred', line_width=1.5, 
                        label="Part A Focus Facets" if not has_focus_a else None)
            has_focus_a = True
            
    for pf in pseudo_faces_b:
        if len(pf.focus_facets) > 0:
            focus_mesh = pv_mesh_b.extract_cells(pf.face_indices[pf.focus_facets])
            pl.add_mesh(focus_mesh, color='gold', show_edges=True, edge_color='darkgoldenrod', line_width=1.5, 
                        label="Part B Focus Facets" if not has_focus_b else None)
            has_focus_b = True

    # 4. Generate and Plot the 5 Probe Points
    cu = (u_min + u_max) / 2.0
    cv = (v_min + v_max) / 2.0
    pts_uv = [(u_min, cv), (u_max, cv), (cu, v_min), (cu, v_max), (cu, cv)]
    
    # Map UV coordinates back to XYZ based on the extraction axis
    axis_idx = {"x": 0, "y": 1, "z": 2}
    w_idx = axis_idx[extraction_axis]
    all_axes = [0, 1, 2]
    all_axes.remove(w_idx)
    u_idx, v_idx = all_axes[0], all_axes[1]
    
    probe_pts_3d = []
    for u, v in pts_uv:
        pt = [0.0, 0.0, 0.0]
        pt[u_idx] = u
        pt[v_idx] = v
        pt[w_idx] = w_max + 2.0 # Float slightly above the box so they are clearly visible
        probe_pts_3d.append(pt)
        
    pl.add_points(np.array(probe_pts_3d), color='magenta', point_size=18, render_points_as_spheres=True, label="5 Probe Points")
    
    # 5. Labels and Setup
    #pl.add_text("Shadow Region (SR) & Focus Facets (Top-Down)", font_size=14, position='upper_edge', color='black', font='times')
    #pl.add_legend(bcolor=None, border=False)
    
    # Dynamic Triad
    axis_labels = {'x': ['w', 'U', 'V'], 'y': ['V', 'w', 'U'], 'z': ['U', 'V', 'w']}
    lbls = axis_labels.get(extraction_axis, ['X', 'Y', 'Z'])
    pl.add_axes(xlabel=lbls[0], ylabel=lbls[1], zlabel=lbls[2], line_width=3, color='black', viewport=(0, 0, 0.35, 0.35))
    
    # 6. Orthographic Top-Down View
    pl.enable_parallel_projection()
    
    if extraction_axis == 'z':
        pl.camera_position = 'xy'
    elif extraction_axis == 'y':
        pl.camera_position = 'xz'
    elif extraction_axis == 'x':
        pl.camera_position = 'yz'
        
    pl.camera.zoom(1.1)
    
    output_path = OUTPUT_DIR / "visualizer_3_shadow_region.png"
    pl.screenshot(output_path)
    pl.close()
    print(f"   -> Saved: {output_path}")



# =====================================================================
#                      MAIN EXECUTION ENVIRONMENT
# =====================================================================
if __name__ == "__main__":
    print("=======================================================")
    print("      INCREMENTAL MASTER'S THESIS DIAGRAM GENERATOR    ")
    print("=======================================================")
    
    # 1. DEFINE YOUR ASSEMBLY FOLDER
    input_folder = 'STLs/duct'  # <-- CHANGE TO YOUR FOLDER
    extraction_axis = "x"                           # <-- AXIS TO TEST
    
    print(f"Loading assembly from {input_folder}...")
    assembly_manifest = imf.load_assembly_from_folder(input_folder, bounding_box_type="AABB")
    
    part_keys = list(assembly_manifest.keys())
    print("\nAvailable Parts in Assembly:")
    for key in part_keys:
        print(f"  - '{key}'")
    print("\n" + "="*55)
    
    # ============================================================
    # 2. SELECT YOUR TWO FILES HERE
    # ============================================================
    part_a_name = '0'  
    part_b_name = '1'

    assembly_name = os.path.basename(os.path.normpath(input_folder)).split('/')[-1]
    OUTPUT_DIR = Path("Thesis_Diagrams", assembly_name, f"{part_a_name}_vs_{part_b_name}", extraction_axis)
    OUTPUT_DIR.mkdir(parents = True, exist_ok=True)
    
    print(f"\nEvaluating Pair: [Moving: {part_a_name}] vs [Static: {part_b_name}]")
    
    part_a_data = assembly_manifest[part_a_name]
    part_b_data = assembly_manifest[part_b_name]
    
    to_origin_A = part_a_data["to_origin"]
    
    # We MUST copy them so we don't permanently corrupt the manifest
    mesh_a = part_a_data["part_mesh"].copy()
    mesh_b = part_b_data["part_mesh"].copy()
    mesh_a.apply_transform(to_origin_A)
    mesh_b.apply_transform(to_origin_A)
    
    # Generate the FastParts and Math bounds
    tris_a, norms_a = imf.transform_mesh_data(part_a_data["triangles"], part_a_data["face_normals"], to_origin_A)
    part_a_fast = imf.FastPart(tris_a, norms_a)
    
    tris_b, norms_b = imf.transform_mesh_data(part_b_data["triangles"], part_b_data["face_normals"], to_origin_A)
    part_b_fast = imf.FastPart(tris_b, norms_b)
    
    overlap_region, _ = imf.check_2d_aabb_overlap(part_a_fast.bounds, part_b_fast.bounds, extraction_axis)
    
    # Generate Pseudo-Faces
    pfs_a = imf.create_PFs(part_a_fast, extraction_axis, part_a_data["face_adjacency"])
    pfs_b = imf.create_PFs(part_b_fast, extraction_axis, part_b_data["face_adjacency"])
    
    for pf in pfs_a: pf.get_focus_facets(overlap_region)
    for pf in pfs_b: pf.get_focus_facets(overlap_region)

    # -----------------------------------------------------------------
    # RUN GENERATORS
    # -----------------------------------------------------------------
    visualize_aabb_coaabb_tests(mesh_a, mesh_b, part_a_fast.bounds, part_b_fast.bounds, extraction_axis)
    
    visualize_individual_bounding_box(mesh_a, part_label="Part_A", box_type="AABB")
    visualize_individual_bounding_box(mesh_b, part_label="Part_B", box_type="AABB")
    visualize_individual_bounding_box(mesh_a, part_label="Part_A", box_type="OBB")
    visualize_individual_bounding_box(mesh_b, part_label="Part_B", box_type="OBB")
    
    generate_pseudofaces_image(mesh_a, pfs_a, part_label="Part_A", extraction_axis=extraction_axis)
    generate_pseudofaces_image(mesh_b, pfs_b, part_label="Part_B", extraction_axis=extraction_axis)
    
    if overlap_region.get('overlap_u'):
        generate_shadow_region_focus_facets_image(mesh_a, mesh_b, overlap_region, pfs_a, pfs_b, extraction_axis)
    else:
        print("\n[SKIP] Diagram 3 skipped: Parts do not cast an overlapping shadow in the given axis.")
        
    print("\nDONE! Check your 'Thesis_Diagrams' folder.")