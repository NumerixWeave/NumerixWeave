import yaml


def read_yaml(file_path, Directory):
    """Read the simulation parameters from a YAML file."""
    with open(file_path, encoding="utf-8") as file:
        params = yaml.safe_load(file)

    mesh_file = Directory + params["mesh"]["file"]
    element_type = params["mesh"]["type"]
    boundary_conditions = params["boundary_conditions"]
    sim_control = params["solver"]
    output_info = params["output"]
    output_info["directory"] = Directory + output_info["directory"]
    print(f"Output directory: {output_info['directory']}")
    materials = []
    for material in params["materials"]:
        mat = {}
        material_id = material["id"]
        material_type = material["type"]
        print(f"Material ID: {material_id}, Type: {material_type}")
        mat = material.copy()
        materials.append(mat)
    return (
        mesh_file,
        element_type,
        boundary_conditions,
        sim_control,
        output_info,
        materials,
    )
