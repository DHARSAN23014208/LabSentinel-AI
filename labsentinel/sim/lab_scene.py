"""Procedural MjSpec builder for the LabSentinel AI Photorealistic 3D Chemical Laboratory.

Follows MuJoCo asset standards:
- SI units (meters, kilograms, seconds, radians), +Z up.
- Visual geoms: default=d_vis (group=2, contype=0, conaffinity=0, density=0, mass=0).
- Collision geoms: default=d_col (group=3, contype=1, conaffinity=1, semi-transparent rgba).
- Affordance sites: group=4.
- Preserves all existing robot kinematics, joint definitions, actuators, and collision geometry.
"""

from __future__ import annotations

import mujoco
import numpy as np

from labsentinel.config import ARM_BASE_POS, CONTAINER_SPECS, STATIONS, WORKBENCH_Z

CAMERA_PRESETS = {
    "lab_overview": "cam_lab_overview",
    "robot_closeup": "cam_robot_closeup",
    "sample_handling": "cam_sample_handling",
    "dispensing": "cam_dispensing",
    "mixing": "cam_mixing",
    "inspection": "cam_inspection",
    "quarantine": "cam_quarantine",
    "overhead": "cam_overhead",
    "front": "cam_front",
}


def _register_pbr_materials(spec: mujoco.MjSpec) -> None:
    """Register laboratory PBR materials and procedural textures."""
    spec.add_texture(
        name="sky_lab",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.07, 0.09, 0.13],
        rgb2=[0.02, 0.03, 0.05],
        width=256,
        height=1024,
    )
    spec.add_texture(
        name="tex_floor_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.11, 0.13, 0.16],
        rgb2=[0.09, 0.11, 0.14],
        markrgb=[0.18, 0.22, 0.27],
        width=256,
        height=256,
    )

    def add_mat(
        name: str,
        rgba: list[float],
        metallic: float = 0.0,
        roughness: float = 0.5,
        specular: float = 0.3,
        reflectance: float = 0.0,
        emission: float = 0.0,
        texture: str | None = None,
        texrepeat: list[float] | None = None,
    ) -> None:
        m = spec.add_material(name=name)
        m.rgba = rgba
        m.metallic = metallic
        m.roughness = roughness
        m.specular = specular
        m.reflectance = reflectance
        m.emission = emission
        if texture is not None:
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
            m.texuniform = True
            if texrepeat:
                m.texrepeat = texrepeat

    add_mat("mat_floor_tile", [1.0, 1.0, 1.0, 1.0], metallic=0.1, roughness=0.42, specular=0.35, reflectance=0.14, texture="tex_floor_grid", texrepeat=[8, 8])
    add_mat("mat_phenolic_top", [0.13, 0.15, 0.19, 1.0], metallic=0.05, roughness=0.36, specular=0.4, reflectance=0.08)
    add_mat("mat_stainless_steel", [0.74, 0.78, 0.83, 1.0], metallic=0.92, roughness=0.25, specular=0.88, reflectance=0.32)
    add_mat("mat_anodized_dark", [0.15, 0.17, 0.22, 1.0], metallic=0.82, roughness=0.34, specular=0.65, reflectance=0.15)
    add_mat("mat_anodized_cyan", [0.18, 0.52, 0.78, 1.0], metallic=0.78, roughness=0.28, specular=0.72, reflectance=0.18)
    add_mat("mat_polymer_dark", [0.10, 0.11, 0.14, 1.0], metallic=0.0, roughness=0.65, specular=0.18)
    add_mat("mat_rubber", [0.06, 0.07, 0.08, 1.0], metallic=0.0, roughness=0.88, specular=0.08)
    add_mat("mat_ceramic", [0.86, 0.89, 0.92, 1.0], metallic=0.0, roughness=0.22, specular=0.58, reflectance=0.08)
    add_mat("mat_glass_clear", [0.90, 0.96, 1.00, 0.16], metallic=0.05, roughness=0.07, specular=0.95, reflectance=0.30)
    add_mat("mat_glass_frosted", [0.84, 0.89, 0.93, 0.45], metallic=0.0, roughness=0.38, specular=0.55)
    add_mat("mat_accent_cyan", [0.18, 0.78, 0.92, 1.0], metallic=0.2, roughness=0.25, emission=0.38)
    add_mat("mat_accent_violet", [0.56, 0.36, 0.88, 1.0], metallic=0.2, roughness=0.25, emission=0.28)
    add_mat("mat_accent_amber", [0.90, 0.52, 0.16, 1.0], metallic=0.1, roughness=0.35, emission=0.22)


def build_lab_spec(seed: int = 42, position_jitter_m: float = 0.0) -> mujoco.MjSpec:
    """Build the complete photorealistic 3D autonomous chemical laboratory MjSpec."""
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec()
    spec.modelname = "labsentinel_chemical_lab"
    spec.compiler.degree = False

    # Physics & solver options (noslip_iterations eliminates pyramidal contact creep)
    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.noslip_iterations = 4
    spec.option.impratio = 10.0

    # Rendering quality & shadow settings
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.global_.azimuth = 132
    spec.visual.global_.elevation = -24
    spec.visual.quality.shadowsize = 2048
    spec.visual.quality.offsamples = 2
    spec.visual.quality.numslices = 28
    spec.visual.quality.numstacks = 16
    spec.visual.headlight.ambient = [0.28, 0.30, 0.34]
    spec.visual.headlight.diffuse = [0.55, 0.58, 0.64]
    spec.visual.headlight.specular = [0.35, 0.38, 0.42]

    _register_pbr_materials(spec)

    # Default classes
    d_vis = spec.add_default("visual", spec.default)
    d_vis.geom.group = 2
    d_vis.geom.contype = 0
    d_vis.geom.conaffinity = 0
    d_vis.geom.density = 0.0
    d_vis.geom.mass = 0.0

    d_col = spec.add_default("collision", spec.default)
    d_col.geom.group = 3
    d_col.geom.contype = 1
    d_col.geom.conaffinity = 1
    d_col.geom.friction = [1.4, 0.04, 0.01]
    d_col.geom.condim = 6

    wb = spec.worldbody

    # Laboratory illumination (cool white key, soft fill, restrained cyan/violet rim)
    wb.add_light(
        name="overhead_light",
        pos=[0.0, 0.1, 2.55],
        dir=[0.0, 0.0, -1.0],
        diffuse=[0.88, 0.92, 0.97],
        specular=[0.40, 0.42, 0.45],
        castshadow=True,
    )
    wb.add_light(
        name="fill_light",
        pos=[1.1, -1.1, 1.9],
        dir=[-0.5, 0.5, -0.7],
        diffuse=[0.42, 0.46, 0.52],
        specular=[0.20, 0.22, 0.25],
        castshadow=False,
    )
    wb.add_light(
        name="rim_cyan_light",
        pos=[-1.2, 0.9, 1.65],
        dir=[0.65, -0.45, -0.55],
        diffuse=[0.18, 0.34, 0.42],
        specular=[0.25, 0.35, 0.40],
        castshadow=False,
    )

    # Laboratory tiled floor
    wb.add_geom(
        name="lab_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[4.5, 4.5, 0.1],
        material="mat_floor_tile",
        group=2,
        contype=1,
        conaffinity=1,
    )

    # Cameras: preserve cam_overhead & cam_front + add 7 Digital Twin presets
    wb.add_camera(name="cam_overhead", pos=[0.0, 0.05, 1.85], xyaxes=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], fovy=52.0)
    wb.add_camera(name="cam_front", pos=[0.0, -1.15, 1.48], xyaxes=[1.0, 0.0, 0.0, 0.0, 0.52, 0.85], fovy=48.0)
    wb.add_camera(name="cam_lab_overview", pos=[0.88, -1.02, 1.56], xyaxes=[0.76, 0.65, 0.0, -0.34, 0.40, 0.85], fovy=45.0)
    wb.add_camera(name="cam_robot_closeup", pos=[0.46, -0.52, 1.24], xyaxes=[0.75, 0.66, 0.0, -0.26, 0.30, 0.92], fovy=42.0)
    wb.add_camera(name="cam_sample_handling", pos=[-0.18, -0.32, 1.18], xyaxes=[0.95, 0.31, 0.0, -0.18, 0.55, 0.81], fovy=42.0)
    wb.add_camera(name="cam_dispensing", pos=[0.28, -0.16, 1.16], xyaxes=[0.85, 0.52, 0.0, -0.28, 0.46, 0.84], fovy=40.0)
    wb.add_camera(name="cam_mixing", pos=[0.66, -0.26, 1.16], xyaxes=[0.84, 0.54, 0.0, -0.30, 0.46, 0.83], fovy=40.0)
    wb.add_camera(name="cam_inspection", pos=[0.66, -0.64, 1.14], xyaxes=[0.84, 0.54, 0.0, -0.30, 0.46, 0.83], fovy=40.0)
    wb.add_camera(name="cam_quarantine", pos=[-0.64, -0.64, 1.14], xyaxes=[0.84, -0.54, 0.0, 0.30, 0.46, 0.83], fovy=40.0)

    # 1. Detailed Laboratory Workbench (collision preserved, visual upgraded)
    bench = wb.add_body(name="laboratory_workbench", pos=[0.0, 0.0, 0.0])
    bench.add_geom(
        name="bench_top_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.05, WORKBENCH_Z - 0.025],
        size=[0.72, 0.52, 0.025],
        material="mat_phenolic_top",
        default=d_vis,
    )
    bench.add_geom(
        name="bench_top_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.05, WORKBENCH_Z - 0.025],
        size=[0.72, 0.52, 0.025],
        rgba=[0.20, 0.23, 0.28, 0.45],
        mass=40.0,
        default=d_col,
    )
    # Brushed stainless steel perimeter edge rails + rear backsplash
    for name_r, pos_r, sz_r in [
        ("bench_trim_front", [0.0, -0.472, WORKBENCH_Z - 0.025], [0.725, 0.006, 0.027]),
        ("bench_trim_back", [0.0, 0.572, WORKBENCH_Z - 0.025], [0.725, 0.006, 0.027]),
        ("bench_trim_left", [-0.722, 0.05, WORKBENCH_Z - 0.025], [0.006, 0.525, 0.027]),
        ("bench_trim_right", [0.722, 0.05, WORKBENCH_Z - 0.025], [0.006, 0.525, 0.027]),
        ("bench_backsplash", [0.0, 0.56, WORKBENCH_Z + 0.055], [0.72, 0.012, 0.055]),
        ("bench_back_rail", [0.0, 0.545, WORKBENCH_Z + 0.095], [0.70, 0.008, 0.008]),
        ("bench_crossbar_l", [-0.65, 0.05, 0.18], [0.018, 0.45, 0.018]),
        ("bench_crossbar_r", [0.65, 0.05, 0.18], [0.018, 0.45, 0.018]),
        ("bench_crossbar_b", [0.0, 0.50, 0.18], [0.65, 0.018, 0.018]),
    ]:
        bench.add_geom(name=name_r, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos_r, size=sz_r, material="mat_stainless_steel", default=d_vis)

    for idx, (lx, ly) in enumerate([(-0.65, -0.40), (0.65, -0.40), (-0.65, 0.50), (0.65, 0.50)]):
        bench.add_geom(
            name=f"bench_leg_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[lx, ly, (WORKBENCH_Z - 0.05) / 2.0],
            size=[0.03, 0.03, (WORKBENCH_Z - 0.05) / 2.0],
            material="mat_anodized_dark",
            default=d_vis,
        )
        bench.add_geom(
            name=f"bench_foot_{idx}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[lx, ly, 0.012],
            size=[0.042, 0.012, 0.0],
            material="mat_rubber",
            default=d_vis,
        )

    # 2. Five Functional Stations + Pipette Dock (collision preserved, visual upgraded)
    station_colors = {
        "storage": [0.22, 0.45, 0.68, 1.0],
        "dispensing": [0.18, 0.62, 0.58, 1.0],
        "mixing": [0.46, 0.34, 0.72, 1.0],
        "inspection": [0.26, 0.68, 0.42, 1.0],
        "quarantine": [0.48, 0.18, 0.52, 1.0],
        "pipette_dock": [0.55, 0.55, 0.60, 1.0],
    }
    station_mats = {
        "storage": "mat_anodized_dark",
        "dispensing": "mat_ceramic",
        "mixing": "mat_anodized_dark",
        "inspection": "mat_anodized_dark",
        "quarantine": "mat_polymer_dark",
        "pipette_dock": "mat_stainless_steel",
    }
    for sname, (sx, sy, sz) in STATIONS.items():
        st_body = wb.add_body(name=f"station_{sname}", pos=[sx, sy, WORKBENCH_Z])
        col = station_colors[sname]
        half_xy = [0.09, 0.075] if sname != "pipette_dock" else [0.05, 0.05]
        st_body.add_geom(
            name=f"station_{sname}_pad_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.012],
            size=[half_xy[0], half_xy[1], 0.012],
            material=station_mats[sname],
            default=d_vis,
        )
        # Subtle stainless rim & accent LED strip on front edge
        st_body.add_geom(
            name=f"station_{sname}_bezel_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.004],
            size=[half_xy[0] + 0.005, half_xy[1] + 0.005, 0.004],
            material="mat_stainless_steel",
            default=d_vis,
        )
        accent_mat = "mat_accent_amber" if sname == "quarantine" else ("mat_accent_violet" if sname == "mixing" else "mat_accent_cyan")
        st_body.add_geom(
            name=f"station_{sname}_led_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, -half_xy[1] - 0.002, 0.012],
            size=[half_xy[0] * 0.75, 0.002, 0.003],
            material=accent_mat,
            default=d_vis,
        )
        st_body.add_geom(
            name=f"station_{sname}_pad_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.012],
            size=[half_xy[0], half_xy[1], 0.012],
            rgba=[col[0], col[1], col[2], 0.4],
            mass=1.0,
            default=d_col,
        )
        st_body.add_site(
            name=f"site_{sname}",
            pos=[0.0, 0.0, 0.025],
            size=[0.012, 0.012, 0.012],
            rgba=[col[0], col[1], col[2], 0.45],
            group=4,
        )

    # Station-specific scientific equipment props (visual-only)
    stor = spec.body("station_storage")
    for rx, ry in [(-0.04, 0.03), (0.04, 0.03), (0.0, -0.04)]:
        stor.add_geom(name=f"storage_ring_{rx}_{ry}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[rx, ry, 0.026], size=[0.020, 0.002, 0.0], material="mat_stainless_steel", default=d_vis)

    disp = spec.body("station_dispensing")
    disp.add_geom(name="dispense_tower", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.07, 0.11], size=[0.025, 0.015, 0.11], material="mat_stainless_steel", default=d_vis)
    disp.add_geom(name="dispense_head", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.035, 0.21], size=[0.034, 0.042, 0.018], material="mat_anodized_dark", default=d_vis)
    disp.add_geom(name="dispense_nozzle", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.02, 0.18], size=[0.007, 0.025, 0.0], material="mat_stainless_steel", default=d_vis)
    disp.add_geom(name="dispense_drip_tray", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.01, 0.025], size=[0.036, 0.002, 0.0], material="mat_stainless_steel", default=d_vis)

    mix = spec.body("station_mixing")
    mix.add_geom(name="mixer_plate_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.028], size=[0.048, 0.004, 0.0], material="mat_rubber", default=d_vis)
    mix.add_geom(name="mixer_ring_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.026], size=[0.055, 0.003, 0.0], material="mat_stainless_steel", default=d_vis)

    insp = spec.body("station_inspection")
    insp.add_geom(name="spectrometer_housing", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.06, 0.0, 0.065], size=[0.022, 0.052, 0.045], material="mat_anodized_dark", default=d_vis)
    insp.add_geom(name="spectrometer_trim", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.037, 0.0, 0.065], size=[0.002, 0.046, 0.038], material="mat_stainless_steel", default=d_vis)
    insp.add_geom(name="spectrometer_lens", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.035, 0.0, 0.065], size=[0.010, 0.003, 0.0], euler=[0.0, 1.5708, 0.0], material="mat_accent_cyan", default=d_vis)

    quar = spec.body("station_quarantine")
    quar.add_geom(name="quarantine_rail_l", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.085, 0.0, 0.030], size=[0.005, 0.075, 0.006], material="mat_accent_amber", default=d_vis)
    quar.add_geom(name="quarantine_rail_r", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.085, 0.0, 0.030], size=[0.005, 0.075, 0.006], material="mat_accent_amber", default=d_vis)

    # 3. Articulated Robotic Arm + Parallel Gripper
    _add_robot_arm(spec, wb, d_vis, d_col)

    # 4. Interchangeable Simulated Pipette on Pipette Dock
    px, py, pz = STATIONS["pipette_dock"]
    pip = wb.add_body(name="pipette_tool", pos=[px, py, pz + 0.045])
    pip.add_freejoint(name="pipette_freejoint")
    pip.add_geom(name="pipette_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.0], size=[0.010, 0.045, 0.0], material="mat_ceramic", default=d_vis)
    pip.add_geom(name="pipette_collar_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.025], size=[0.013, 0.008, 0.0], material="mat_anodized_cyan", default=d_vis)
    pip.add_geom(name="pipette_tip_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, -0.055], size=[0.003, 0.015, 0.0], material="mat_glass_frosted", default=d_vis)
    pip.add_geom(name="pipette_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.0], size=[0.011, 0.045, 0.0], rgba=[0.88, 0.88, 0.92, 0.45], mass=0.06, default=d_col)

    # 5. Sample Containers (Glass outer shell + colored inner reagent core for OpenCV + metallic cap)
    for cid, cspec in CONTAINER_SPECS.items():
        sx, sy, sz = STATIONS[cspec["station"]]
        ox, oy, oz = cspec["offset"]
        jx = float(rng.uniform(-position_jitter_m, position_jitter_m))
        jy = float(rng.uniform(-position_jitter_m, position_jitter_m))
        cbody = wb.add_body(name=cspec["body"], pos=[sx + ox + jx, sy + oy + jy, sz + oz])
        cbody.add_freejoint(name=f"{cspec['body']}_freejoint")

        if cspec["kind"] == "vial":
            radius, half_h, mass = 0.016, 0.036, 0.055
        elif cspec["kind"] == "test_tube":
            radius, half_h, mass = 0.014, 0.048, 0.045
        else:
            radius, half_h, mass = 0.024, 0.038, 0.095

        # Inner colored reagent/label core (preserves exact OpenCV HSV color detection)
        cbody.add_geom(
            name=f"{cspec['body']}_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[radius * 0.84, half_h * 0.82, 0.0],
            rgba=list(cspec["rgba"]),
            default=d_vis,
        )
        # Outer borosilicate glass wall
        cbody.add_geom(
            name=f"{cspec['body']}_glass_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[radius, half_h, 0.0],
            material="mat_glass_clear",
            default=d_vis,
        )
        # Anodized neck collar (leaves top reagent core visible to overhead camera)
        cbody.add_geom(
            name=f"{cspec['body']}_cap_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, half_h * 0.65],
            size=[radius * 1.02, 0.004, 0.0],
            material="mat_anodized_dark" if cspec["kind"] != "beaker" else "mat_stainless_steel",
            default=d_vis,
        )
        # Collision geom (strictly preserved)
        cbody.add_geom(
            name=f"{cspec['body']}_col",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[radius, half_h, 0.0],
            rgba=[cspec["rgba"][0], cspec["rgba"][1], cspec["rgba"][2], 0.45],
            mass=mass,
            default=d_col,
        )
        cbody.add_site(
            name=f"site_{cspec['body']}",
            pos=[0.0, 0.0, half_h * 0.4],
            size=[0.008, 0.008, 0.008],
            rgba=[1.0, 1.0, 1.0, 0.4],
            group=4,
        )

    return spec


def _add_robot_arm(spec: mujoco.MjSpec, wb: mujoco.MjsBody, d_vis, d_col) -> None:
    """Add the existing 5-DoF articulated lab robot arm with upgraded industrial PBR visual detail."""
    base = wb.add_body(name="robot_base", pos=list(ARM_BASE_POS))
    base.add_geom(name="base_pedestal_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.04], size=[0.065, 0.04, 0.0], material="mat_anodized_dark", default=d_vis)
    base.add_geom(name="base_flange_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.008], size=[0.082, 0.008, 0.0], material="mat_stainless_steel", default=d_vis)
    base.add_geom(name="base_ring_led_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.075], size=[0.066, 0.003, 0.0], material="mat_accent_cyan", default=d_vis)
    base.add_geom(name="base_pedestal_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.04], size=[0.065, 0.04, 0.0], rgba=[0.2, 0.2, 0.2, 0.4], mass=3.0, default=d_col)

    # Joint 1: Shoulder Pan (Z-axis)
    j1_body = base.add_body(name="link_shoulder_pan", pos=[0.0, 0.0, 0.08])
    j1_body.add_joint(name="j1_pan", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0], range=[-3.14159, 3.14159], damping=2.5)
    j1_body.add_geom(name="link1_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.05], size=[0.042, 0.05, 0.0], material="mat_stainless_steel", default=d_vis)
    j1_body.add_geom(name="j2_housing_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.10], size=[0.038, 0.044, 0.0], euler=[1.5708, 0.0, 0.0], material="mat_anodized_dark", default=d_vis)
    j1_body.add_geom(name="link1_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.05], size=[0.042, 0.05, 0.0], rgba=[0.85, 0.87, 0.90, 0.4], mass=1.8, default=d_col)

    # Joint 2: Shoulder Lift (Y-axis)
    j2_body = j1_body.add_body(name="link_upper_arm", pos=[0.0, 0.0, 0.10])
    j2_body.add_joint(name="j2_lift", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0], range=[-2.2, 2.2], damping=2.5)
    j2_body.add_geom(name="link2_vis", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.36], size=[0.032, 0.0, 0.0], material="mat_anodized_cyan", default=d_vis)
    j2_body.add_geom(name="link2_sleeve_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.18], size=[0.035, 0.09, 0.0], material="mat_anodized_dark", default=d_vis)
    j2_body.add_geom(name="link2_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.36], size=[0.032, 0.0, 0.0], rgba=[0.24, 0.56, 0.88, 0.4], mass=1.6, default=d_col)

    # Joint 3: Elbow (Y-axis)
    j3_body = j2_body.add_body(name="link_forearm", pos=[0.0, 0.0, 0.36])
    j3_body.add_joint(name="j3_elbow", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0], range=[-2.5, 2.5], damping=2.0)
    j3_body.add_geom(name="j3_housing_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.0], size=[0.032, 0.036, 0.0], euler=[1.5708, 0.0, 0.0], material="mat_anodized_dark", default=d_vis)
    j3_body.add_geom(name="link3_vis", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.32], size=[0.026, 0.0, 0.0], material="mat_stainless_steel", default=d_vis)
    j3_body.add_geom(name="link3_band_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.16], size=[0.028, 0.035, 0.0], material="mat_anodized_cyan", default=d_vis)
    j3_body.add_geom(name="link3_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.32], size=[0.026, 0.0, 0.0], rgba=[0.85, 0.87, 0.90, 0.4], mass=1.2, default=d_col)

    # Joint 4: Wrist Pitch (Y-axis)
    j4_body = j3_body.add_body(name="link_wrist_pitch", pos=[0.0, 0.0, 0.32])
    j4_body.add_joint(name="j4_wrist_pitch", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0], range=[-2.6, 2.6], damping=1.0)
    j4_body.add_geom(name="j4_housing_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.0], size=[0.025, 0.028, 0.0], euler=[1.5708, 0.0, 0.0], material="mat_anodized_dark", default=d_vis)
    j4_body.add_geom(name="link4_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.03], size=[0.022, 0.03, 0.0], material="mat_anodized_cyan", default=d_vis)
    j4_body.add_geom(name="link4_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.03], size=[0.022, 0.03, 0.0], rgba=[0.24, 0.56, 0.88, 0.4], mass=0.5, default=d_col)

    # Joint 5: Wrist Roll (Z-axis)
    j5_body = j4_body.add_body(name="link_wrist_roll", pos=[0.0, 0.0, 0.06])
    j5_body.add_joint(name="j5_wrist_roll", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0], range=[-3.14159, 3.14159], damping=0.8)
    j5_body.add_geom(name="wrist_collar_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0.0, 0.0, 0.004], size=[0.025, 0.006, 0.0], material="mat_stainless_steel", default=d_vis)
    j5_body.add_geom(name="gripper_palm_vis", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0, 0.018], size=[0.024, 0.038, 0.014], material="mat_anodized_dark", default=d_vis)
    j5_body.add_geom(name="ee_orient_led_vis", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.025, 0.0, 0.018], size=[0.002, 0.016, 0.004], material="mat_accent_cyan", default=d_vis)
    j5_body.add_geom(name="gripper_palm_col", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0, 0.018], size=[0.024, 0.038, 0.014], rgba=[0.18, 0.20, 0.24, 0.4], mass=0.35, default=d_col)

    # Eye-in-hand wrist camera (preserved)
    j5_body.add_camera(name="cam_wrist", pos=[0.035, 0.0, 0.02], xyaxes=[0.0, 1.0, 0.0, -0.35, 0.0, 0.94], fovy=58.0)

    # End-effector grasp center site (preserved)
    j5_body.add_site(name="ee_site", pos=[0.0, 0.0, 0.068], size=[0.010, 0.010, 0.010], rgba=[0.95, 0.85, 0.20, 0.5], group=4)

    # Parallel-jaw fingers (collision preserved, visual upgraded with brushed steel + rubber grip pad)
    lf = j5_body.add_body(name="gripper_left_finger", pos=[0.0, 0.028, 0.055])
    lf.add_joint(name="j_finger_left", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, -1.0, 0.0], range=[0.0, 0.025], damping=0.5)
    lf.add_geom(name="left_finger_vis", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.004, 0.026], material="mat_stainless_steel", default=d_vis)
    lf.add_geom(name="left_finger_pad_vis", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, -0.0035, -0.004], size=[0.011, 0.0012, 0.018], material="mat_rubber", default=d_vis)
    lf.add_geom(name="left_finger_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.004, 0.026], rgba=[0.75, 0.78, 0.82, 0.5], mass=0.05, friction=[1.4, 0.05, 0.01], default=d_col)
    lf.add_site(name="touch_left", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, -0.003, 0.0], size=[0.014, 0.006, 0.026], rgba=[0.2, 0.9, 0.4, 0.3], group=4)

    rf = j5_body.add_body(name="gripper_right_finger", pos=[0.0, -0.028, 0.055])
    rf.add_joint(name="j_finger_right", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, 1.0, 0.0], range=[0.0, 0.025], damping=0.5)
    rf.add_geom(name="right_finger_vis", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.004, 0.026], material="mat_stainless_steel", default=d_vis)
    rf.add_geom(name="right_finger_pad_vis", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0035, -0.004], size=[0.011, 0.0012, 0.018], material="mat_rubber", default=d_vis)
    rf.add_geom(name="right_finger_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.004, 0.026], rgba=[0.75, 0.78, 0.82, 0.5], mass=0.05, friction=[1.4, 0.05, 0.01], default=d_col)
    rf.add_site(name="touch_right", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.003, 0.0], size=[0.014, 0.006, 0.026], rgba=[0.2, 0.9, 0.4, 0.3], group=4)

    # Position actuators (strictly preserved)
    arm_gains = [
        ("act_j1", "j1_pan", 180.0, 22.0, [-3.14159, 3.14159]),
        ("act_j2", "j2_lift", 220.0, 26.0, [-2.2, 2.2]),
        ("act_j3", "j3_elbow", 180.0, 20.0, [-2.5, 2.5]),
        ("act_j4", "j4_wrist_pitch", 100.0, 12.0, [-2.6, 2.6]),
        ("act_j5", "j5_wrist_roll", 60.0, 8.0, [-3.14159, 3.14159]),
    ]
    for aname, jname, kp, kv, crange in arm_gains:
        act = spec.add_actuator(name=aname, target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kv
        act.ctrlrange = crange

    for aname, jname in [("act_finger_left", "j_finger_left"), ("act_finger_right", "j_finger_right")]:
        act = spec.add_actuator(name=aname, target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = 200.0
        act.biasprm[1] = -200.0
        act.biasprm[2] = -22.0
        act.ctrlrange = [0.0, 0.025]

    # Sensors (strictly preserved)
    spec.add_sensor(name="ee_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ee_site")
    spec.add_sensor(name="ee_quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ee_site")
    spec.add_sensor(name="touch_left_force", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="touch_left")
    spec.add_sensor(name="touch_right_force", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="touch_right")


def compile_lab_model(seed: int = 42, position_jitter_m: float = 0.0) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the laboratory MjSpec into (MjModel, MjData) and step once to settle."""
    spec = build_lab_spec(seed=seed, position_jitter_m=position_jitter_m)
    model = spec.compile()
    data = mujoco.MjData(model)
    ready_q = [0.0, 0.45, 0.95, 1.74, 0.0]
    for idx, jname in enumerate(["j1_pan", "j2_lift", "j3_elbow", "j4_wrist_pitch", "j5_wrist_roll"]):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        qadr = model.jnt_qposadr[jid]
        data.qpos[qadr] = ready_q[idx]
        data.ctrl[idx] = ready_q[idx]
    mujoco.mj_forward(model, data)
    return model, data
