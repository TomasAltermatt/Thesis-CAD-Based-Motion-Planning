import os
import trimesh

# ---> PUT THE EXACT PATH TO YOUR PISTON FOLDER HERE <---
# Example: 'logs/big_assemblies/piston_15' or 'STLs/piston_15'
assembly = input("Enter the assembly name (e.g., piston_15): ")
target_folder = f'assets/fabrica/{assembly}'

if not os.path.exists(target_folder):
    print(f"ERROR: Cannot find directory: '{target_folder}' from your current location.")
else:
    # f.lower() makes it case-insensitive, so it natively catches .STL and .stl
    files = [f for f in os.listdir(target_folder) if f.lower().endswith('.stl')]
    
    if len(files) == 0:
        print(f"No STL files found inside '{target_folder}'.")
        print(f"Instead, I see these files/folders: {os.listdir(target_folder)}")
    else:
        print(f"Found {len(files)} STL files. Converting to Fabrica format...")

        for i, file in enumerate(sorted(files)):
            file_path = os.path.join(target_folder, file)
            
            # Load the STL
            mesh = trimesh.load(file_path, force='mesh')
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
                
            # Export as integer-named OBJ
            new_name = f"{i}.obj"
            mesh.export(os.path.join(target_folder, new_name))
            print(f"Converted {file} -> {new_name}")

        print("Done! You can now safely move or delete the original .STL files.")