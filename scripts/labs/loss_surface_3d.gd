class_name LossSurface3D
extends Node3D
## Procedural 3D Loss Landscape renderer inside a SubViewport.
## Matte dark terrain with subtle contour rings + vivid glowing neon 3D ribbon trails,
## luminous optimizer spheres, and bold -∇L gradient arrow.

const RANGE := 2.4
const GRID_N := 54
const HEIGHT_SCALE := 0.85
const MAX_CLAMP_H := 2.8

# Ultra-bright neon trail colors to stand out sharply on the dark terrain
const NEON_SGD := Color("#22E8FF")
const NEON_MOM := Color("#FFD426")
const NEON_ADAM := Color("#2BFF9E")
const NEON_GRAD := Color("#FF3D71")

var _surface_mesh_inst: MeshInstance3D
var _surface_mat: ShaderMaterial
var _camera_pivot: Node3D
var _camera: Camera3D

var _orbs: Dictionary = {}
var _trails: Dictionary = {}
var _grad_arrow: MeshInstance3D
var _axes_mesh: MeshInstance3D

var _yaw: float = 0.68
var _pitch: float = 0.62
var _dist: float = 6.6


func _ready() -> void:
	_setup_environment()
	_setup_lights()
	_setup_camera()
	_setup_surface()
	_setup_axes()
	_setup_orbs_and_trails()
	_update_camera_transform()


func _setup_environment() -> void:
	var we := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.025, 0.034, 0.062, 1.0)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.18, 0.24, 0.36, 1.0)
	env.ambient_light_energy = 0.45
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.glow_enabled = true
	env.glow_hdr_threshold = 1.05
	env.glow_intensity = 0.55
	env.glow_strength = 0.90
	env.glow_bloom = 0.14
	env.glow_blend_mode = Environment.GLOW_BLEND_MODE_ADDITIVE
	we.environment = env
	add_child(we)


func _setup_lights() -> void:
	var key := DirectionalLight3D.new()
	key.light_color = Color(0.86, 0.90, 1.0)
	key.light_energy = 0.82
	key.rotation_degrees = Vector3(-48.0, 35.0, 0.0)
	add_child(key)

	var rim := DirectionalLight3D.new()
	rim.light_color = Color(0.35, 0.58, 0.88)
	rim.light_energy = 0.38
	rim.rotation_degrees = Vector3(-25.0, -145.0, 0.0)
	add_child(rim)


func _setup_camera() -> void:
	_camera_pivot = Node3D.new()
	_camera_pivot.position = Vector3(0.0, 0.75, 0.0)
	add_child(_camera_pivot)

	_camera = Camera3D.new()
	_camera.fov = 44.0
	_camera.near = 0.1
	_camera.far = 60.0
	_camera_pivot.add_child(_camera)


func _setup_surface() -> void:
	_surface_mesh_inst = MeshInstance3D.new()
	_surface_mat = ShaderMaterial.new()
	_surface_mat.shader = load("res://shaders/loss_surface_3d.gdshader")
	_surface_mat.set_shader_parameter("max_height", 2.4)
	_surface_mesh_inst.material_override = _surface_mat
	add_child(_surface_mesh_inst)


func _setup_axes() -> void:
	_axes_mesh = MeshInstance3D.new()
	var im := ImmediateMesh.new()
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.vertex_color_use_as_albedo = true
	_axes_mesh.mesh = im
	_axes_mesh.material_override = mat
	add_child(_axes_mesh)

	im.surface_begin(Mesh.PRIMITIVE_LINES)
	im.surface_set_color(Color(0.30, 0.55, 0.72, 0.85))
	im.surface_add_vertex(Vector3(-RANGE, 0.0, -RANGE))
	im.surface_add_vertex(Vector3(RANGE + 0.35, 0.0, -RANGE))
	im.surface_set_color(Color(0.48, 0.38, 0.72, 0.85))
	im.surface_add_vertex(Vector3(-RANGE, 0.0, -RANGE))
	im.surface_add_vertex(Vector3(-RANGE, 0.0, RANGE + 0.35))
	im.surface_set_color(Color(0.68, 0.32, 0.42, 0.85))
	im.surface_add_vertex(Vector3(-RANGE, 0.0, -RANGE))
	im.surface_add_vertex(Vector3(-RANGE, 2.5, -RANGE))
	im.surface_end()


func _setup_orbs_and_trails() -> void:
	var configs := {
		"sgd": NEON_SGD,
		"mom": NEON_MOM,
		"adam": NEON_ADAM
	}
	for k in configs.keys():
		var col: Color = configs[k]
		var orb := MeshInstance3D.new()
		var sph := SphereMesh.new()
		sph.radius = 0.068
		sph.height = 0.136
		sph.radial_segments = 20
		sph.rings = 12
		orb.mesh = sph

		var mat := StandardMaterial3D.new()
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.albedo_color = col.lightened(0.35)
		mat.emission_enabled = true
		mat.emission = col
		mat.emission_energy_multiplier = 3.0
		orb.material_override = mat
		orb.visible = false
		add_child(orb)
		_orbs[k] = orb

		var tr := MeshInstance3D.new()
		tr.mesh = ImmediateMesh.new()
		var tmat := StandardMaterial3D.new()
		tmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		tmat.albedo_color = col.lightened(0.30)
		tmat.emission_enabled = true
		tmat.emission = col
		tmat.emission_energy_multiplier = 3.0
		tr.material_override = tmat
		add_child(tr)
		_trails[k] = tr

	_grad_arrow = MeshInstance3D.new()
	_grad_arrow.mesh = ImmediateMesh.new()
	var amat := StandardMaterial3D.new()
	amat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	amat.cull_mode = BaseMaterial3D.CULL_DISABLED
	amat.albedo_color = NEON_GRAD.lightened(0.2)
	amat.emission_enabled = true
	amat.emission = NEON_GRAD
	amat.emission_energy_multiplier = 2.8
	_grad_arrow.material_override = amat
	add_child(_grad_arrow)


func orbit(dx: float, dy: float) -> void:
	_yaw -= dx * 0.0085
	_pitch = clampf(_pitch + dy * 0.0085, 0.18, 1.45)
	_update_camera_transform()


func zoom(delta_step: float) -> void:
	_dist = clampf(_dist + delta_step * 0.45, 3.4, 11.5)
	_update_camera_transform()


func reset_camera() -> void:
	_yaw = 0.68
	_pitch = 0.62
	_dist = 6.6
	_update_camera_transform()


func _update_camera_transform() -> void:
	if _camera == null:
		return
	var pos := Vector3(
		cos(_pitch) * sin(_yaw) * _dist,
		sin(_pitch) * _dist,
		cos(_pitch) * cos(_yaw) * _dist
	)
	_camera.position = pos
	_camera.look_at(_camera_pivot.position, Vector3.UP)


func rebuild_surface(loss_fn: Callable) -> void:
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var indices := PackedInt32Array()

	var cols := GRID_N + 1
	var step := (RANGE * 2.0) / float(GRID_N)
	var max_h := 0.2

	var heights := PackedFloat32Array()
	heights.resize(cols * cols)
	for iz in range(cols):
		var b := -RANGE + float(iz) * step
		for ix in range(cols):
			var w := -RANGE + float(ix) * step
			var raw_l := float(loss_fn.call(w, b))
			var h := clampf(raw_l * HEIGHT_SCALE, 0.0, MAX_CLAMP_H)
			heights[iz * cols + ix] = h
			if h > max_h:
				max_h = h

	verts.resize(cols * cols)
	norms.resize(cols * cols)
	for iz in range(cols):
		var b := -RANGE + float(iz) * step
		for ix in range(cols):
			var w := -RANGE + float(ix) * step
			var idx := iz * cols + ix
			verts[idx] = Vector3(w, heights[idx], b)
			var hl := heights[iz * cols + maxi(ix - 1, 0)]
			var hr := heights[iz * cols + mini(ix + 1, GRID_N)]
			var hd := heights[maxi(iz - 1, 0) * cols + ix]
			var hu := heights[mini(iz + 1, GRID_N) * cols + ix]
			norms[idx] = Vector3(hl - hr, 2.0 * step, hd - hu).normalized()

	for iz in range(GRID_N):
		for ix in range(GRID_N):
			var i0 := iz * cols + ix
			var i1 := i0 + 1
			var i2 := i0 + cols
			var i3 := i2 + 1
			indices.append(i0)
			indices.append(i1)
			indices.append(i2)
			indices.append(i1)
			indices.append(i3)
			indices.append(i2)

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_INDEX] = indices

	var am := ArrayMesh.new()
	am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	_surface_mesh_inst.mesh = am
	_surface_mat.set_shader_parameter("max_height", maxf(max_h, 0.6))


func param_to_3d(w: float, b: float, loss_val: float, lift: float = 0.08) -> Vector3:
	var cw := clampf(w, -RANGE, RANGE)
	var cb := clampf(b, -RANGE, RANGE)
	var h := clampf(loss_val * HEIGHT_SCALE, 0.0, MAX_CLAMP_H) + lift
	return Vector3(cw, h, cb)


## Renders each optimizer path as a crisp, bright neon line strip with small glowing bead
func update_tracker(key: String, active: bool, trail_pts: Array, loss_fn: Callable) -> void:
	var orb: MeshInstance3D = _orbs[key]
	var tr_inst: MeshInstance3D = _trails[key]
	var im: ImmediateMesh = tr_inst.mesh as ImmediateMesh
	im.clear_surfaces()

	if not active or trail_pts.is_empty():
		orb.visible = false
		return

	orb.visible = true
	var last_p: Vector2 = trail_pts[trail_pts.size() - 1]
	var last_l := float(loss_fn.call(last_p.x, last_p.y))
	orb.position = param_to_3d(last_p.x, last_p.y, last_l, 0.072)

	if trail_pts.size() >= 2:
		im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
		for p in trail_pts:
			var v2: Vector2 = p
			var lv := float(loss_fn.call(v2.x, v2.y))
			im.surface_add_vertex(param_to_3d(v2.x, v2.y, lv, 0.045))
		im.surface_end()


## Renders a crisp fine-line neon vector arrow for -∇L
func update_gradient_arrow(w: float, b: float, grad: Vector2, loss_fn: Callable) -> void:
	var im: ImmediateMesh = _grad_arrow.mesh as ImmediateMesh
	im.clear_surfaces()
	var g_len := grad.length()
	if g_len < 0.01:
		return

	var start_l := float(loss_fn.call(w, b))
	var p0 := param_to_3d(w, b, start_l, 0.095)
	var dir_2d := (-grad / g_len) * clampf(g_len * 0.42, 0.25, 0.88)
	var end_w := clampf(w + dir_2d.x, -RANGE, RANGE)
	var end_b := clampf(b + dir_2d.y, -RANGE, RANGE)
	var end_l := float(loss_fn.call(end_w, end_b))
	var p1 := param_to_3d(end_w, end_b, end_l, 0.10)

	var vdir := p1 - p0
	var vlen := vdir.length()
	if vlen < 0.05:
		return
	var u := vdir / vlen
	var side := u.cross(Vector3.UP)
	if side.length() < 0.01:
		side = Vector3.RIGHT
	side = side.normalized()

	var head := minf(0.14, vlen * 0.36)
	var left_tip := p1 - u * head + side * (head * 0.45)
	var right_tip := p1 - u * head - side * (head * 0.45)

	im.surface_begin(Mesh.PRIMITIVE_LINES)
	im.surface_add_vertex(p0)
	im.surface_add_vertex(p1)
	im.surface_add_vertex(p1)
	im.surface_add_vertex(left_tip)
	im.surface_add_vertex(p1)
	im.surface_add_vertex(right_tip)
	im.surface_end()
