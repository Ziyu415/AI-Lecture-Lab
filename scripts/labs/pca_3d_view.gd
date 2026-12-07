class_name PCA3DView
extends Node3D
## Interactive 3D SubViewport visualizer for 3D -> 2D PCA.
## Renders a 3D point cloud, translucent rotatable 2D projection plane (u1, u2),
## perpendicular coral error drop-lines, and cyan projected points on the plane.

var _camera_pivot: Node3D
var _camera: Camera3D

var _plane_mesh_inst: MeshInstance3D
var _lines_mesh_inst: MeshInstance3D
var _axes_mesh_inst: MeshInstance3D
var _raw_spheres: Array[MeshInstance3D] = []
var _proj_spheres: Array[MeshInstance3D] = []

var _yaw: float = 0.65
var _pitch: float = 0.42
var _dist: float = 4.6


func _ready() -> void:
	_setup_env_and_cam()
	_setup_axes()
	_setup_dynamic_meshes()
	_update_camera()


func _setup_env_and_cam() -> void:
	var we := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.028, 0.038, 0.068, 1.0)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.32, 0.40, 0.55, 1.0)
	env.ambient_light_energy = 0.75
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.glow_enabled = true
	env.glow_hdr_threshold = 1.05
	env.glow_intensity = 0.48
	we.environment = env
	add_child(we)

	var light := DirectionalLight3D.new()
	light.light_energy = 1.0
	light.rotation_degrees = Vector3(-40.0, 35.0, 0.0)
	add_child(light)

	_camera_pivot = Node3D.new()
	add_child(_camera_pivot)

	_camera = Camera3D.new()
	_camera.fov = 44.0
	_camera_pivot.add_child(_camera)


func _setup_axes() -> void:
	_axes_mesh_inst = MeshInstance3D.new()
	var im := ImmediateMesh.new()
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.vertex_color_use_as_albedo = true
	_axes_mesh_inst.mesh = im
	_axes_mesh_inst.material_override = mat
	add_child(_axes_mesh_inst)

	im.surface_begin(Mesh.PRIMITIVE_LINES)
	im.surface_set_color(Color(0.35, 0.48, 0.68, 0.55))
	im.surface_add_vertex(Vector3(-1.7, 0, 0))
	im.surface_add_vertex(Vector3(1.7, 0, 0))
	im.surface_add_vertex(Vector3(0, -1.7, 0))
	im.surface_add_vertex(Vector3(0, 1.7, 0))
	im.surface_add_vertex(Vector3(0, 0, -1.7))
	im.surface_add_vertex(Vector3(0, 0, 1.7))
	im.surface_end()


func _setup_dynamic_meshes() -> void:
	_plane_mesh_inst = MeshInstance3D.new()
	_plane_mesh_inst.mesh = ImmediateMesh.new()
	var pmat := StandardMaterial3D.new()
	pmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	pmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	pmat.cull_mode = BaseMaterial3D.CULL_DISABLED
	pmat.albedo_color = Color(0.98, 0.76, 0.22, 0.16)
	_plane_mesh_inst.material_override = pmat
	add_child(_plane_mesh_inst)

	_lines_mesh_inst = MeshInstance3D.new()
	_lines_mesh_inst.mesh = ImmediateMesh.new()
	var lmat := StandardMaterial3D.new()
	lmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	lmat.vertex_color_use_as_albedo = true
	_lines_mesh_inst.material_override = lmat
	add_child(_lines_mesh_inst)


func orbit(dx: float, dy: float) -> void:
	_yaw -= dx * 0.009
	_pitch = clampf(_pitch + dy * 0.009, -1.35, 1.35)
	_update_camera()


func zoom(step: float) -> void:
	_dist = clampf(_dist + step * 0.35, 2.4, 8.5)
	_update_camera()


func reset_camera() -> void:
	_yaw = 0.65
	_pitch = 0.42
	_dist = 4.6
	_update_camera()


func _update_camera() -> void:
	if _camera == null:
		return
	_camera.position = Vector3(
		cos(_pitch) * sin(_yaw) * _dist,
		sin(_pitch) * _dist,
		cos(_pitch) * cos(_yaw) * _dist
	)
	_camera.look_at(Vector3.ZERO, Vector3.UP)


func set_cloud(pts: Array[Vector3], colors: Array[Color]) -> void:
	for s in _raw_spheres:
		s.queue_free()
	for s in _proj_spheres:
		s.queue_free()
	_raw_spheres.clear()
	_proj_spheres.clear()

	var raw_mesh := SphereMesh.new()
	raw_mesh.radius = 0.044
	raw_mesh.height = 0.088
	raw_mesh.radial_segments = 12
	raw_mesh.rings = 8

	var proj_mesh := SphereMesh.new()
	proj_mesh.radius = 0.032
	proj_mesh.height = 0.064
	proj_mesh.radial_segments = 10
	proj_mesh.rings = 6

	var mat_c0 := StandardMaterial3D.new()
	mat_c0.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat_c0.albedo_color = Color("#7DF9FF")
	mat_c0.emission_enabled = true
	mat_c0.emission = Color("#38BDF8")
	mat_c0.emission_energy_multiplier = 1.6

	var mat_c1 := StandardMaterial3D.new()
	mat_c1.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat_c1.albedo_color = Color("#86EFAC")
	mat_c1.emission_enabled = true
	mat_c1.emission = Color("#34D399")
	mat_c1.emission_energy_multiplier = 1.6

	var mat_proj := StandardMaterial3D.new()
	mat_proj.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat_proj.albedo_color = Color("#FDE68A")
	mat_proj.emission_enabled = true
	mat_proj.emission = Color("#FBBF24")
	mat_proj.emission_energy_multiplier = 1.3

	for i in range(pts.size()):
		var rs := MeshInstance3D.new()
		rs.mesh = raw_mesh
		rs.position = pts[i]
		rs.material_override = mat_c0 if colors[i].b > colors[i].g else mat_c1
		add_child(rs)
		_raw_spheres.append(rs)

		var ps := MeshInstance3D.new()
		ps.mesh = proj_mesh
		ps.position = pts[i]
		ps.material_override = mat_proj
		add_child(ps)
		_proj_spheres.append(ps)


func update_projection(pts: Array[Vector3], u1: Vector3, u2: Vector3) -> void:
	# 1. Translucent quad for the 2D projection plane span(u1, u2)
	var pm: ImmediateMesh = _plane_mesh_inst.mesh as ImmediateMesh
	pm.clear_surfaces()
	var s := 1.48
	var c0 := -u1 * s - u2 * s
	var c1 := u1 * s - u2 * s
	var c2 := u1 * s + u2 * s
	var c3 := -u1 * s + u2 * s
	pm.surface_begin(Mesh.PRIMITIVE_TRIANGLES)
	pm.surface_add_vertex(c0)
	pm.surface_add_vertex(c1)
	pm.surface_add_vertex(c2)
	pm.surface_add_vertex(c0)
	pm.surface_add_vertex(c2)
	pm.surface_add_vertex(c3)
	pm.surface_end()

	# 2. Plane border, grid, u1/u2 basis vectors, and coral orthogonal drop-lines
	var lm: ImmediateMesh = _lines_mesh_inst.mesh as ImmediateMesh
	lm.clear_surfaces()
	lm.surface_begin(Mesh.PRIMITIVE_LINES)

	# Plane border & subtle grid
	var gcol := Color(0.98, 0.78, 0.28, 0.50)
	for t_idx in range(-2, 3):
		var off := float(t_idx) * (s * 0.5)
		lm.surface_set_color(gcol)
		lm.surface_add_vertex(u1 * off - u2 * s)
		lm.surface_add_vertex(u1 * off + u2 * s)
		lm.surface_add_vertex(-u1 * s + u2 * off)
		lm.surface_add_vertex(u1 * s + u2 * off)

	# Basis u1 (bright Gold) and u2 (bright Violet)
	lm.surface_set_color(Color("#FFD426"))
	lm.surface_add_vertex(Vector3.ZERO)
	lm.surface_add_vertex(u1 * 1.42)
	lm.surface_set_color(Color("#C4B5FD"))
	lm.surface_add_vertex(Vector3.ZERO)
	lm.surface_add_vertex(u2 * 1.42)

	# Orthogonal drop-lines (Coral) & update projected sphere positions
	var ecol := Color("#FB7185")
	for i in range(pts.size()):
		var p := pts[i]
		var foot := u1 * p.dot(u1) + u2 * p.dot(u2)
		if i < _proj_spheres.size():
			_proj_spheres[i].position = foot
		lm.surface_set_color(ecol)
		lm.surface_add_vertex(p)
		lm.surface_add_vertex(foot)

	lm.surface_end()
